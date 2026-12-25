"""Which model describes the drone? Six structures, fitted to some flights and tested on others.

    python report_mode/identify.py

Input = rc that was really sent, output = velocity from the camera. Fitted on the step and sine flights and two laps (A1, A5, A6,
B0), tested on flights that were not used for the fit (A2, A3, A4, A7, B1-B6, C1). Writes report_mode/output/identification.json and the plain text
files data/sysid_<axis>_<fit|test>.txt for the System Identification Toolbox (matlab/report_check.m).
"""
from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "python"), str(HERE)]

from scipy.optimize import least_squares  # noqa: E402
from scipy.signal import savgol_filter  # noqa: E402

from fit_tello_model import H, WIN, load_flight, respond  # noqa: E402

LOGS, OUT = HERE / "logs", HERE / "output"
FIT = {"x": ("A1", "A5", "B0"), "z": ("A1", "A6", "B0")}
TEST = ("A2", "A3", "A4", "A7", "B1", "B2", "B3", "B4", "B5", "B6", "C1")
#             name, free parameters, start, lower and upper bound
MODELS: List[Tuple[str, Dict[str, Tuple[float, float, float]]]] = [
    ("只有增益", {"gain": (1.5, 0.2, 5.0)}),
    ("一階", {"gain": (1.5, 0.2, 5.0), "tau": (0.4, 0.02, 2.0)}),
    ("一階＋延遲", {"gain": (1.5, 0.2, 5.0), "tau": (0.3, 0.02, 2.0), "delay_s": (0.1, 0.0, 0.5)}),
    ("二階＋延遲", {"gain": (1.5, 0.2, 5.0), "wn": (3.0, 1.0, 12.0), "zeta": (0.9, 0.2, 3.0), "delay_s": (0.08, 0.0, 0.5)}),
    ("二階＋延遲＋死區", {"gain": (1.8, 0.2, 5.0), "wn": (3.0, 1.0, 12.0), "zeta": (0.9, 0.2, 3.0), "delay_s": (0.08, 0.0, 0.5), "deadzone_rc": (5.0, 0.0, 25.0)}),
    ("再加高度修正", {"gain": (1.8, 0.2, 5.0), "wn": (3.0, 1.0, 12.0), "zeta": (0.9, 0.2, 3.0), "delay_s": (0.08, 0.0, 0.5), "deadzone_rc": (5.0, 0.0, 25.0),
                "height_slope": (0.1, -0.8, 0.8)}),
]


def first_order(w: np.ndarray, tau: float, delay: float) -> np.ndarray:
    k = delay / H
    n = np.arange(len(w)) - k
    u = np.interp(n, np.arange(len(w)), w, left=w[0])
    a = math.exp(-H / tau)
    from scipy.signal import lfilter

    return lfilter([1.0 - a], [1.0, -a], u, zi=[a * u[0]])[0]


def velocity(p: Dict[str, float], fl: Dict[str, Any], axis: str) -> np.ndarray:
    u = fl["a"] if axis == "x" else fl["c"]
    h = np.clip((fl["y_mid"] - fl["y"]) / 75.0, -1.2, 1.2)          # -1, 0, 1 = 60, 135, 210 cm above the floor
    w = p["gain"] * (1.0 + p.get("height_slope", 0.0) * h) * np.sign(u) * np.maximum(0.0, np.abs(u) - p.get("deadzone_rc", 0.0))
    if "wn" in p:
        return respond(w, p["wn"], p["zeta"], p["delay_s"])
    return first_order(w, p["tau"], p.get("delay_s", 0.0)) if "tau" in p else w


def compare(p: Dict[str, float], fl: Dict[str, Any], axis: str) -> Tuple[np.ndarray, np.ndarray]:
    """Measured and modelled velocity [cm/s], same smoothing, one constant drift per flight."""
    use = fl["w"] > 0
    meas = savgol_filter(fl["x"] if axis == "x" else fl["y"], WIN, 2, deriv=1, delta=H)
    model = savgol_filter(velocity(p, fl, axis), WIN, 2)
    return meas[use], model[use] + float(np.mean((meas - model)[use]))


def score(p: Dict[str, float], flights: List[Dict[str, Any]], axis: str) -> Dict[str, float]:
    m, y = (np.concatenate(v) for v in zip(*(compare(p, f, axis) for f in flights)))
    return {"rms": float(np.sqrt(np.mean((m - y) ** 2))), "fit": 100.0 * float(1.0 - np.linalg.norm(m - y) / np.linalg.norm(m - m.mean()))}


def fit(job: Tuple[int, str, List[Dict[str, Any]], List[Dict[str, Any]]]) -> Dict[str, Any]:
    n, axis, a, b = job
    name, free = MODELS[n]
    keys, x0, lo, hi = list(free), *(np.array([v[i] for v in free.values()]) for i in range(3))
    f = lambda x: np.concatenate([np.subtract(*compare(dict(zip(keys, x)), q, axis)) for q in a])
    best = min((least_squares(f, np.clip(x0 * s, lo, hi), bounds=(lo, hi), x_scale=np.maximum(1e-2, np.abs(x0)), diff_step=1e-3) for s in (1.0, 0.6)), key=lambda r: r.cost)
    p = dict(zip(keys, map(float, best.x)))
    return {"axis": axis, "model": name, **p, "fit_set": score(p, a, axis), "test_set": score(p, b, axis)}


def _load(run: Path) -> Any:
    try:
        f = load_flight(run)
        low = np.flatnonzero((f["w"] > 0) & (-f["y"] < 40.0))
        if len(low):                                       # the drone lost its lift: only the part before that can be used
            f["w"][f["t"] > f["t"][low[0]] - 3.0] = 0.0
        return f if f["w"].sum() > 120 else None
    except Exception as exc:  # noqa: BLE001
        print(f"  {run.name}: {exc}")
        return None


def export(axis: str, part: str, flights: List[Dict[str, Any]]) -> None:
    """time, flight number, command [rc], velocity [cm/s] at 60 Hz."""
    rows = []
    for n, f in enumerate(flights):
        v = savgol_filter(f["x"] if axis == "x" else f["y"], WIN, 2, deriv=1, delta=H)
        use = f["w"] > 0
        rows.append(np.column_stack([f["t"][use], np.full(use.sum(), n + 1), (f["a"] if axis == "x" else f["c"])[use], v[use]]))
    np.savetxt(OUT / "data" / f"sysid_{axis}_{part}.txt", np.vstack(rows), fmt=("%.4f", "%d", "%d", "%.3f"), delimiter="\t",
               header="time_s\tflight\tcommand_rc\tvelocity_cm_s", comments="")


def main() -> None:
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    runs = {e: sorted((LOGS / e).glob("*_live")) for e in sorted({*FIT["x"], *FIT["z"], *TEST})}
    if not all(any(runs[e] for e in (*FIT[k],)) and any(runs[e] for e in TEST) for k in "xz"):
        sys.exit("  系統識別需要 A 組的飛行紀錄（report_mode/logs）。紀錄不在 git 裡：先用 run_report.bat 飛，或從飛過的電腦複製。")
    runs["A1"] = [r for r in runs["A1"] if "183448" not in r.name]          # flown on battery at 20 Hz
    with ProcessPoolExecutor(10) as ex:
        flat = [r for v in runs.values() for r in v]
        data = dict(zip(flat, ex.map(_load, flat)))
        sets = {k: ([data[r] for e in FIT[k] for r in runs[e] if data[r]], [data[r] for e in TEST for r in runs[e] if data[r]]) for k in "xz"}
        table = list(ex.map(fit, [(n, k, *sets[k]) for k in "xz" for n in range(len(MODELS))]))
    for k in "xz":
        for part, q in zip(("fit", "test"), sets[k]):
            export(k, part, q)
    (OUT / "identification.json").write_text(json.dumps({"models": table, "flights": {k: [len(q) for q in sets[k]] for k in "xz"}}, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in table:
        p = "  ".join(f"{k} {r[k]:.3g}" for k in ("gain", "tau", "wn", "zeta", "delay_s", "deadzone_rc", "height_slope") if k in r)
        print(f"  {r['axis']}  {r['model']:<12s} 訓練 {r['fit_set']['rms']:5.2f} cm/s ({r['fit_set']['fit']:3.0f} %)　驗證 {r['test_set']['rms']:5.2f} cm/s ({r['test_set']['fit']:3.0f} %)　{p}")


if __name__ == "__main__":
    main()
