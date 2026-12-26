"""Forward / backward axis: how long a pitch command needs, and what a wrong guess of that delay does to the loop.

    python report_mode/distance.py           about 20 s, needs the flights of P2 and P3 of 2026-12-26 in logs/

1. Identification: gap(t) = gap0 + drift t + push x(t) + integral of the lagged, delayed command - integral of the pull of the board,
   fitted to the distance that the video shows, for every assumed delay; checked on the flights of P3, which were not used.
2. Loop: observer (steady Kalman gain), prediction and state feedback of P2 and P3 around the identified drone -> closed-loop
   poles, and the recovery of the real program from an error of 40 cm without noise.

Writes report_mode/output/distance.json (read by figures.py).
"""
from __future__ import annotations

import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "python"), str(HERE)]

from flight_report import Flight  # noqa: E402

DAY, OUT = "20261226", HERE / "output"
DELAYS, LAGS = np.round(np.arange(0.20, 1.21, 0.04), 2), (0.1, 0.2, 0.3, 0.5, 0.7)
DEAD = 3.5


def load(version: str) -> List[Dict[str, Any]]:
    out = []
    for run in sorted((ROOT / "logs").glob(f"{DAY}_*_{version}_live")):
        f = Flight(run, real=True)
        if f.gap is None or not f.info.get("finished"):
            continue
        use = np.isin(f.phase, ("TRACKING", "GO_TO_START")) & np.isfinite(f.gap)
        x = f.p["board"][:, 0]
        ok = np.isfinite(x)
        out.append({"run": run.name[:15], "t": f.t, "g": f.gap, "use": use, "u": f["rc_b"], "x": np.interp(f.t, f.t[ok], x[ok])})
    return out


def lagged(w: np.ndarray, t: np.ndarray, lag: float, delay: float) -> np.ndarray:
    o, y = np.interp(t - delay, t, w), np.empty_like(w)
    y[0] = o[0]
    for i in range(1, len(o)):
        y[i] = y[i - 1] + (o[i] - y[i - 1]) * min(1.0, (t[i] - t[i - 1]) / lag)
    return y


def fit(flights: Sequence[Dict[str, Any]], lag: float, delay: float, shared: Any = None) -> Tuple[float, np.ndarray]:
    """RMS error [cm] and parameters (gain, push, pull, then offset and drift of every flight). shared: gain, push, pull are given."""
    a, b, n = [], [], len(flights)
    for j, q in enumerate(flights):
        dt = np.gradient(q["t"])
        w = np.sign(q["u"]) * np.maximum(np.abs(q["u"]) - DEAD, 0.0)
        g = np.nan_to_num(q["g"], nan=65.0)
        m = np.zeros((int(q["use"].sum()), 3 + 2 * n))
        for c, v in enumerate((np.cumsum(lagged(w, q["t"], lag, delay) * dt), q["x"], np.cumsum((65.0 / np.clip(g, 12, None) - 1.0) * dt))):
            m[:, c] = v[q["use"]]
        m[:, 3 + 2 * j], m[:, 4 + 2 * j] = 1.0, q["t"][q["use"]] - q["t"][q["use"]][0]
        a.append(m)
        b.append(q["g"][q["use"]])
    A, y = np.vstack(a), np.concatenate(b)
    if shared is None:
        k = np.linalg.lstsq(A, y, rcond=None)[0]
    else:
        k = np.r_[shared, np.linalg.lstsq(A[:, 3:], y - A[:, :3] @ shared, rcond=None)[0]]
    return float(np.sqrt(np.mean((y - A @ k) ** 2))), k


def _job(a: Tuple[List[Dict[str, Any]], float, float]) -> float:
    return fit(*a)[0]


# ---------------------------------------------------------------- loop
def closed_loop(q: Dict[str, Any], delay: float, lag: float, gain: float, h: float = 1.0 / 30.0) -> Dict[str, float]:
    """Poles of the distance loop (observer with its steady Kalman gain, prediction, state feedback) around a drone with this
    delay, lag and gain. Returns frequency and damping of the slowest oscillation."""
    from scipy.linalg import expm, solve_discrete_are

    def model(k: float, tau: float) -> Tuple[np.ndarray, np.ndarray]:           # state: gap, speed, drift
        m = np.zeros((4, 4))
        m[0, 1], m[1, 1], m[1, 2], m[1, 3] = 1.0, -1.0 / tau, 1.0 / tau, -k / tau
        e = expm(m * h)
        return e[:3, :3], e[:3, 3:]

    F, B = model(q["gain"], q["lag_s"])
    C = np.array([[1.0, 0.0, 0.0]])
    noise = np.diag([1.0, 81.0, q["drift_noise"] ** 2]) * h
    P = solve_discrete_are(F.T, C.T, noise, np.array([[q["span_noise_cm"] ** 2]]))
    L = P @ C.T / float((C @ P @ C.T).item() + q["span_noise_cm"] ** 2)
    k1, k2 = (q["kp"], 0.0) if q.get("kp", 0.0) > 0 else (q["wn"] ** 2 * q["lag_s"], 2.0 * q["zeta"] * q["wn"] * q["lag_s"] - 1.0)
    K = np.array([[k1, k2, 1.0]]) / q["gain"]                                 # u = K x_predicted
    n, n0 = max(1, round(q["delay_s"] / h)), max(1, round(delay / h))
    Fp, Bp = model(gain, lag)
    N = max(n, n0) + 1
    # z = [plant gap, speed | observer gap, speed, drift | the last N commands, newest first]
    A = np.zeros((5 + N, 5 + N))
    A[:2, :2], A[:2, 5 + n0 - 1:5 + n0] = Fp[:2, :2], Bp[:2]
    ahead = np.zeros((3, 5 + N))
    ahead[:, 2:5], ahead[:, 5 + n - 1:5 + n] = F, B                         # observer: what it expects
    A[2:5] = (np.eye(3) - L @ C) @ ahead + L @ A[:1]
    # u now = K (F^n x + the commands that are still on their way)
    u = K @ np.linalg.matrix_power(F, n) @ A[2:5]
    way = np.zeros((1, 5 + N))
    for j in range(1, n + 1):                                               # u(k-j) acts for n - j more steps after it arrived
        way[0, 5 + j - 1] += (K @ np.linalg.matrix_power(F, j - 1) @ B).item()
    A[5] = u + way
    A[6:, 5:5 + N - 1] = np.eye(N - 1)
    s = np.log(np.linalg.eigvals(A).astype(complex) + 1e-300) / h
    s = s[(s.imag > 0.3) & (s.imag < 12.0)]
    d = s[np.argmax(s.real)]
    return {"w": float(abs(d)), "zeta": float(-d.real / abs(d)), "period_s": float(2 * math.pi / d.imag)}


def recovery(version: str, delay: float, lag: float, seconds: float = 12.0) -> Dict[str, Any]:
    """The controller of this version (the real program) brings a drone back that starts 40 cm too far away; no noise, no wind."""
    from collections import deque

    import profiles
    from board_geometry import BoardCamera
    from config_loader import load_config
    from depth_loop import SPAN_CM, GapLoop

    cfg, h = load_config(None), 1.0 / 30.0
    profiles.apply_lap(cfg, version)
    cam = BoardCamera(968.0, 640.0, 360.0)
    loop = GapLoop(cam, 65.0, cfg)
    loop.x[0], loop.x[2] = 105.0, 0.0
    g, v, way, out = 105.0, 0.0, deque([0.0] * max(1, round(delay / h))), []
    for i in range(int(seconds / h)):
        loop.update(h, cam.focal_px * SPAN_CM / (cam.distance - g), (0.0, -cam.height), None)
        u = loop.control(h, 0.0, 0.0)
        loop.mark_sent(u)
        way.append(u)
        w = way.popleft()
        w = -1.7 * math.copysign(max(0.0, abs(w) - DEAD), w)
        for _ in range(4):
            v += h / 4 * (w - v) / lag
            g += h / 4 * v
        out.append(g)
    return {"t": (np.arange(len(out)) * h).round(3).tolist(), "gap": np.round(out, 2).tolist()}


def main() -> None:
    p2, p3 = load("P2"), load("P3")
    if len(p2) < 2 or len(p3) < 2:
        sys.exit("  沒有 12/26 的 P2、P3 飛行紀錄（logs/）")
    with ProcessPoolExecutor(min(12, os.cpu_count() or 4)) as ex:
        e = np.array(list(ex.map(_job, [(p2, lag, d) for lag in LAGS for d in DELAYS], chunksize=4))).reshape(len(LAGS), -1)
    i, j = np.unravel_index(e.argmin(), e.shape)
    lag, delay = LAGS[i], float(DELAYS[j])
    best, k = fit(p2, lag, delay)
    guess, kg = fit(p2, 0.7, 0.45)
    out: Dict[str, Any] = {"flights": [q["run"] for q in p2], "check": [q["run"] for q in p3], "delay": DELAYS.tolist(), "lags": LAGS, "error": e.tolist(),
                           "best": {"delay_s": delay, "lag_s": lag, "gain": float(k[0]), "rms": best}, "guess": {"delay_s": 0.45, "lag_s": 0.7, "gain": float(kg[0]), "rms": guess},
                           "check_best": fit(p3, lag, delay, k[:3])[0], "check_guess": fit(p3, 0.7, 0.45, kg[:3])[0],
                           "spread": float(np.sqrt(np.mean(np.concatenate([(q["g"] - np.nanmean(q["g"][q["use"]]))[q["use"]] for q in p2]) ** 2)))}
    v = yaml.safe_load((ROOT / "profiles" / "lap_versions.yaml").read_text(encoding="utf-8"))
    base = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["controller"].get("gap_loop", {})
    drone, wish = (0.68, 0.2), (0.45, 0.7)                       # as identified (used by P3) and as P2 assumed
    out["loop"] = {name: {**closed_loop({**base, **v[n]["controller"]["gap_loop"]}, *d, 1.7), "recovery": recovery(n, *d)}
                   for name, n, d in (("P2, as assumed", "P2", wish), ("P2", "P2", drone), ("P3", "P3", drone))}
    q = p2[2]                       # one flight: command and measured speed
    a = (q["t"] > q["t"][q["use"]][0]) & q["use"]
    speed = np.gradient(np.convolve(np.interp(q["t"], q["t"][q["use"]], q["g"][q["use"]]), np.ones(7) / 7, "same"), q["t"])
    out["example"] = {"run": q["run"], "t": q["t"][a].round(3).tolist(), "u": q["u"][a].tolist(), "v": speed[a].round(2).tolist()}
    (OUT / "distance.json").write_text(json.dumps(out), encoding="utf-8")
    print(f"  P2, {len(p2)} flights: best delay {delay:.2f} s, lag {lag:.1f} s, gain {k[0]:.2f} (cm/s)/RC, error {best:.1f} cm; as assumed by P2 {guess:.1f} cm; without model {out['spread']:.1f} cm")
    print(f"  check on {len(p3)} flights of P3: {out['check_best']:.1f} cm, with the numbers of P2 {out['check_guess']:.1f} cm")
    for n, m in out["loop"].items():
        print(f"  {n:14s} slowest oscillation: damping {m['zeta']:.2f}, {m['w']:.2f} rad/s, period {m['period_s']:.1f} s")


if __name__ == "__main__":
    main()
