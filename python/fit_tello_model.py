"""Re-identify the Tello model from flight logs (on-site update of `tello_model` in config.yaml).

For each axis the Hammerstein model of python/tello_twin.py is fitted to the logged RC commands and camera positions by
output-error least squares. One short flight contains limited information, so the present config values act as a prior:
every parameter moves only as far as the new data really demand.

Examples (run inside Final/):
  python python/fit_tello_model.py                 # newest live flight, print only
  python python/fit_tello_model.py --last 3 --apply  # three newest live flights, write the result to config.yaml
  python python/fit_tello_model.py logs/20261222_172748_theme1_live
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml
from scipy.linalg import expm
from scipy.optimize import least_squares
from scipy.signal import lfilter, savgol_filter

from config_loader import FINAL_DIR, load_config, update_yaml_nested

H = 1.0 / 60.0       # resampling grid [s]
WIN = 13             # Savitzky-Golay window for the velocity comparison (~0.2 s)
T_SETTLED = 4.3      # the firmware obeys rc for certain after this time [s]
KEYS = ("gain", "deadzone_rc", "wn", "zeta", "delay_s", "height_slope")
PRIOR = {            # allowed 1-sigma change with respect to the present config (relative, except the last two)
    "gain": 0.20, "deadzone_rc": 0.20, "wn": 0.12, "zeta": 0.12, "delay_s": 0.020, "height_slope": 0.10,
}


# Mean of both drones on 2026-12-25 (real centimetres); an update may not leave this neighbourhood
BASE = {
    "x": {"gain": 1.88, "deadzone_rc": 4.7, "wn": 2.97, "zeta": 0.97, "delay_s": 0.140, "height_slope": 0.31},
    "z": {"gain": 0.945, "deadzone_rc": 11.0, "wn": 4.95, "zeta": 0.85, "delay_s": 0.046, "height_slope": 0.0},
}
MAX_FIT_ERROR = {"x": 6.0, "z": 4.5}  # cm/s; a worse fit means that something else happened (collision, fall, lost tracking)


def limit(axis: str, th: Dict[str, float]) -> Dict[str, float]:
    """Keep every parameter within the range that was seen in 13 real flights (roll gain x0.75 ... x1.6)."""
    out = {}
    for k, v in th.items():
        b = BASE[axis][k]
        span = {"delay_s": 0.06, "height_slope": 0.25, "deadzone_rc": 0.6 * b}.get(k, 0.35 * b)
        if k == "gain" and axis == "x":
            span = 0.6 * b
        out[k] = min(b + span, max(max(0.0, b - span), v)) if k != "height_slope" or axis == "x" else 0.0
    return out


def load_flight(run: Path) -> Dict[str, Any]:
    df = pd.read_csv(run / "data.csv")
    own = run / "config.yaml"  # missing in the logs of November
    cfg = yaml.safe_load((own if own.exists() else FINAL_DIR / "config.yaml").read_text(encoding="utf-8"))
    sent = df["time_s"].to_numpy(float)
    board = "x_board_cm" in df and df["x_board_cm"].notna().sum() > 50
    if board:  # real centimetres in the plane of the drone, floor = 0
        x, y, lag = df["x_board_cm"].to_numpy(float), df["y_board_cm"].to_numpy(float), 0.0
    elif "raw_x_cm" in df and df["raw_x_cm"].notna().sum() > 50:
        x, y = df["raw_x_cm"].to_numpy(float), df["raw_y_cm"].to_numpy(float)
        lag = 0.0
    else:  # logs of the first program version: smoothed centroid, polled frames (about 1.4 frames older than the row)
        x, y = df["real_x_cm"].to_numpy(float), df["real_y_cm"].to_numpy(float)
        lag = 0.045
    if "send_ms" in df:
        sent = sent + np.nan_to_num(df["send_ms"].to_numpy(float), nan=8.0) * 1e-3
    phase = df["phase"].astype(str).to_numpy()
    end = float(df["time_s"].iloc[-1])
    landed = np.where(phase == "LANDED")[0]
    if len(landed):
        end = float(df["time_s"].iloc[landed[0]])
    ok = np.isfinite(x) & np.isfinite(y)
    t = df["time_s"].to_numpy(float) - lag
    axis_map = cfg["drone"]["axis_mapping"]
    g = np.arange(max(t[ok][0], 0.0), end - 0.05, H)
    idx = np.clip(np.searchsorted(sent, g, side="right") - 1, 0, len(sent) - 1)
    out = {"name": run.name, "t": g, "x": np.interp(g, t[ok], x[ok]), "y": np.interp(g, t[ok], y[ok]),
           "a": df["rc_a"].to_numpy(float)[idx] * int(axis_map["x_sign"]),
           "c": df["rc_c"].to_numpy(float)[idx] * int(axis_map["z_sign"])}
    out["w"] = (g >= max(T_SETTLED, g[0] + 0.8)).astype(float)
    if board:
        out["y_mid"] = -135.0
        gap = df["gap_cm"].to_numpy(float)
        near = np.interp(g, df["time_s"].to_numpy(float), np.nan_to_num(gap, nan=65.0)) < 25.0  # the board changes the air flow
        out["w"][near] = 0.0
        held = df["gap_i_cm_s"].to_numpy(float)[phase == "TRACKING"]  # integral of the distance controller = drift it had to cancel
        held = held[len(held) // 2 :][np.isfinite(held[len(held) // 2 :])]
        out["drift"] = float(held.mean()) if len(held) > 30 else math.nan
    return out


def respond(w: np.ndarray, wn: float, zeta: float, delay: float) -> np.ndarray:
    """Velocity response of the second-order loop to the velocity command w (fractional delay, exact ZOH)."""
    k = int(delay / H)
    f = delay / H - k
    pad = np.r_[np.full(k + 1, w[0]), w]
    ud = (1.0 - f) * pad[1 : 1 + len(w)] + f * pad[: len(w)]
    m = np.zeros((3, 3))
    m[0, 1], m[1, 0], m[1, 1], m[1, 2] = 1.0, -wn * wn, -2.0 * zeta * wn, wn * wn
    e = expm(m * H)
    a, b = e[:2, :2], e[:2, 2]
    return lfilter([0.0, b[0], a[0, 1] * b[1] - a[1, 1] * b[0]], [1.0, -np.trace(a), np.linalg.det(a)], ud)


def residuals(theta: Dict[str, float], bias: float, fl: Dict[str, Any], axis: str) -> np.ndarray:
    u = fl["a"] if axis == "x" else fl["c"]
    h = np.clip((fl["y_mid"] - fl["y"]) / 75.0, -1.2, 1.2)
    w = theta["gain"] * (1.0 + theta["height_slope"] * h) * np.sign(u) * np.maximum(0.0, np.abs(u) - theta["deadzone_rc"])
    v = respond(w + bias, theta["wn"], theta["zeta"], theta["delay_s"])
    model = savgol_filter(np.cumsum(v) * H, WIN, 2, deriv=1, delta=H)
    meas = savgol_filter(fl["x"] if axis == "x" else fl["y"], WIN, 2, deriv=1, delta=H)
    return (meas - model)[fl["w"] > 0]


def fit_axis(flights: List[Dict[str, Any]], prior: Dict[str, float], axis: str) -> Tuple[Dict[str, float], float, float]:
    """Maximum a-posteriori fit; returns (parameters, velocity error before, velocity error after) in cm/s."""
    keys = [k for k in KEYS if k != "height_slope" or axis == "x"]
    sig = {k: PRIOR[k] * (1.0 if k in ("delay_s", "height_slope") else abs(prior[k])) for k in keys}
    # Velocity errors are strongly correlated in time (~0.3 s): weight each flight by its number of independent samples
    noise = 3.1 if axis == "x" else 2.1

    def unpack(z: np.ndarray) -> Dict[str, float]:
        th = dict(prior)
        for i, k in enumerate(keys):
            th[k] = prior[k] + z[i] * sig[k]
        th["deadzone_rc"], th["delay_s"] = max(0.0, th["deadzone_rc"]), max(0.0, th["delay_s"])
        return th

    def cost(z: np.ndarray) -> np.ndarray:
        th = unpack(z)
        r = [residuals(th, z[nk + j] * 2.0, f, axis) * math.sqrt(H / 0.3) / noise for j, f in enumerate(flights)]
        return np.concatenate(r + [z])

    nk, nf = len(keys), len(flights)
    drift = 6.0  # largest constant drift per flight, in units of 2 cm/s
    base = least_squares(lambda b: cost(np.r_[np.zeros(nk), b]), np.zeros(nf), bounds=(-drift, drift))
    top = np.r_[np.full(nk, 3.0), np.full(nf, drift + 0.1)]
    sol = least_squares(cost, np.r_[np.zeros(nk), base.x], bounds=(-top, top), loss="soft_l1", f_scale=2.0)

    def rms(z: np.ndarray) -> float:
        th = unpack(z)
        e = np.concatenate([residuals(th, z[nk + j] * 2.0, f, axis) for j, f in enumerate(flights)])
        return float(np.sqrt(np.mean(e**2)))

    return unpack(sol.x), rms(np.r_[np.zeros(nk), base.x]), rms(sol.x)


def update_profiles(last: int = 4) -> None:
    """Menu M: fit each drone to its own newest real flights and write profiles/droneN.yaml after a confirmation."""
    import json

    import profiles

    runs = sorted(d for d in (FINAL_DIR / "logs").glob("*_live") if (d / "info.json").exists() and (d / "data.csv").exists())[::-1]
    for file in profiles.drone_files():
        d = profiles.read(file)
        flights: List[Dict[str, Any]] = []
        for run in runs:
            info = json.loads((run / "info.json").read_text(encoding="utf-8"))
            if len(flights) >= last or info.get("drone") != file.stem or not info.get("finished"):
                continue
            fl = load_flight(run)
            if fl["w"].sum() * H >= 5.0:
                flights.append(fl)
        if not flights:
            print(f"[Fit] {d['label']}：還沒有合併版的完整實飛紀錄，維持原模型")
            continue
        print(f"\n[Fit] {d['label']}：使用 {len(flights)} 趟：" + "、".join(f["name"][:15] for f in flights))
        text, good, table = file.read_text(encoding="utf-8"), True, []
        for axis in ("x", "z"):
            prior = {k: float(d["tello_model"][axis].get(k, 0.0)) for k in KEYS}
            th, e0, e1 = fit_axis(flights, prior, axis)
            th = {k: round(v, 3) for k, v in limit(axis, th).items()}
            good = good and e1 <= MAX_FIT_ERROR[axis] + 1.0
            print(f"        {'水平 X' if axis == 'x' else '垂直 Z'}：速度誤差 {e0:.2f} -> {e1:.2f} cm/s｜" + "、".join(f"{k} {prior[k]:.3g}→{th[k]:.3g}" for k in KEYS if prior[k] or th[k]))
            body = "{" + ", ".join(f"{k}: {th[k]}" for k in KEYS) + "}"
            text = re.sub(rf"(?m)^(  {axis}: )\{{[^}}]*\}}", lambda m: m.group(1) + body, text)
            table.append([axis, *(th[k] for k in KEYS), round(e1, 2)])
        drift = [f["drift"] for f in flights if math.isfinite(f.get("drift", math.nan))]
        if drift:
            v = round(max(0.0, min(14.0, float(np.mean(drift)))), 1)
            print(f"        往板子漂移：{d['tello_model']['y']['drift_cm_s']} → {v} cm/s")
            text = re.sub(r"(drift_cm_s: )[0-9.]+", lambda m: m.group(1) + str(v), text)
        if not good:
            print("[Fit] 警告：這些飛行與模型差異過大（可能有碰撞或追蹤遺失），不寫入")
            continue
        if input("      要寫入嗎？（y = 寫入，Enter = 不寫）：").strip().lower() != "y":
            print("      沒有寫入")
            continue
        file.write_text(text, encoding="utf-8", newline="\n")
        hist = profiles.FOLDER / "model_history.csv"
        new = not hist.exists()
        with hist.open("a", encoding="utf-8-sig" if new else "utf-8", newline="") as fh:
            if new:
                fh.write("time,drone,axis," + ",".join(KEYS) + ",velocity_error_cm_s,flights\n")
            for r in table:
                fh.write(f"{time.strftime('%Y-%m-%d %H:%M')},{file.stem}," + ",".join(str(q) for q in r) + "," + " ".join(f["name"][:15] for f in flights) + "\n")
        print(f"      已寫入 {file.name}，下一趟起生效")


def main() -> None:
    if "--profiles" in sys.argv:
        return update_profiles()
    ap = argparse.ArgumentParser(description="Re-identify the Tello model from flight logs")
    ap.add_argument("runs", nargs="*", help="log folders (default: newest live flights)")
    ap.add_argument("--last", type=int, default=1, help="number of newest live flights to use")
    ap.add_argument("--config", default=None)
    ap.add_argument("--apply", action="store_true", help="write the result to config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.runs:
        runs = [Path(r) if Path(r).is_absolute() else FINAL_DIR / r for r in args.runs]
    else:
        runs = sorted(d for d in (FINAL_DIR / "logs").glob("*_live") if (d / "data.csv").exists())[::-1]
    flights: List[Dict[str, Any]] = []
    for run in runs:
        if len(flights) >= (len(runs) if args.runs else args.last):
            break
        fl = load_flight(run)
        if fl["w"].sum() * H < 5.0:
            print(f"[Fit] 略過 {run.name}：有效飛行時間不足 5 秒")
            continue
        track = fl["y"][fl["w"] > 0]
        fl["y_mid"] = float(np.percentile(track, 98)) - 75.0
        flights.append(fl)
    if not flights:
        raise SystemExit("[Fit] 找不到可用的實飛紀錄")
    print("[Fit] 使用紀錄：" + ", ".join(f["name"] for f in flights))

    result: Dict[str, Dict[str, float]] = {}
    good = True
    for axis in ("x", "z"):
        prior = {k: float(cfg["tello_model"][axis].get(k, 0.0)) for k in KEYS}
        th, e0, e1 = fit_axis(flights, prior, axis)
        th = limit(axis, th)
        result[axis] = th
        good = good and e1 <= MAX_FIT_ERROR[axis]
        print(f"[Fit] {'水平 X' if axis == 'x' else '垂直 Z'}：速度誤差 {e0:.2f} -> {e1:.2f} cm/s")
        for k in KEYS:
            if k == "height_slope" and axis == "z":
                continue
            change = "" if prior[k] == 0 else f" ({100 * (th[k] / prior[k] - 1):+.0f}%)"
            print(f"        {k:13s} {prior[k]:7.3f} -> {th[k]:7.3f}{change}")
    if not good:
        print("[Fit] 警告：這些飛行與模型差異過大 (可能有碰撞、下墜或追蹤遺失)，不寫入 config.yaml")
    elif args.apply:
        for axis in ("x", "z"):
            for k in KEYS:
                if k == "height_slope" and axis == "z":
                    continue
                update_yaml_nested(cfg["_meta"]["config_path"], ["tello_model", axis, k], round(result[axis][k], 3))
        print(f"[Fit] 已寫入 {cfg['_meta']['config_path']} 的 tello_model")
    else:
        print("[Fit] 僅顯示結果；加上 --apply 才會寫入 config.yaml")


if __name__ == "__main__":
    main()
