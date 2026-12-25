"""Score of a flight by the teaching assistants' rules (December 2026, summary in docs/SCORING.md).

Circle and square, each for itself:   grade = 75 + 25 * raw / 100,  raw = accuracy (70) + time (30)
  accuracy  RMSE of the distance to the white line over the whole lap: 2 cm or less = 70, 15 cm or more = 0, linear between
  time      from the first touch of the red track to passing the finish line there: 15 s or less = 30, 60 s or more = 0
  not finished: no time points, accuracy points times the finished part of the lap
Third course (race):  seconds from GO to the lower blue square + 1 for each time outside the red + 3 for each touch of the
  black bar - 3 for standing on the platform within 20 s after the clock stopped.

The assistants use their own camera. Here the drone is projected at right angles onto the board ("board", the assumption of
this team) or along the line of sight of our camera ("camera").
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

RED_HALF = 10.0            # the red track is 20 cm wide
LANDING_S = 20.0


def lap_grade(rmse_cm: float, time_s: float, finished: bool = True, part: float = 1.0) -> Dict[str, float]:
    accuracy = 70.0 * min(1.0, max(0.0, (15.0 - rmse_cm) / 13.0))
    time = 30.0 * min(1.0, max(0.0, (60.0 - time_s) / 45.0))
    if not finished:
        accuracy, time = accuracy * min(1.0, max(0.0, part)), 0.0
    return {"accuracy": accuracy, "time": time, "grade": 75.0 + 0.25 * (accuracy + time)}


def race_seconds(time_to_c_s: float, left_red: int, black: int, on_platform: bool) -> float:
    return time_to_c_s + 1.0 * left_red + 3.0 * black - (3.0 if on_platform else 0.0)


def _nearest(line: np.ndarray, p: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Signed distance [cm] of every point to the closed line (+ = outside) and its place along the line [cm]."""
    a, b = line, np.roll(line, -1, axis=0)
    d = b - a
    seg = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)
    start = np.r_[0.0, np.cumsum(seg)[:-1]]
    q = p[:, None, :] - a[None]
    u = np.clip((q * d[None]).sum(2) / seg[None] ** 2, 0.0, 1.0)
    foot = a[None] + u[..., None] * d[None]
    dist = np.hypot(*(p[:, None, :] - foot).transpose(2, 0, 1))
    k = dist.argmin(1)
    i = np.arange(len(p))
    # Inside or outside by the winding of the figure
    area = 0.5 * float(np.sum(a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]))
    cross = d[k, 0] * q[i, k, 1] - d[k, 1] * q[i, k, 0]
    side = np.where(cross * area < 0, 1.0, -1.0)
    return side * dist[i, k], start[k] + u[i, k] * seg[k], float(seg.sum())


def score_lap(t: np.ndarray, x: np.ndarray, y: np.ndarray, line: np.ndarray, *, red_half: float = RED_HALF,
              after: float = -math.inf) -> Optional[Dict[str, Any]]:
    """Clock, RMSE and grade of one lap. t [s], path x, y [cm] and closed white line [cm] in board coordinates."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(t) & (t >= after)
    t, p = np.asarray(t, float)[ok], np.column_stack([x[ok], y[ok]]).astype(float)
    if len(t) < 10:
        return None
    e, s, total = _nearest(np.asarray(line, float), p)
    on = np.flatnonzero(np.abs(e) <= red_half)
    if not len(on):
        return None
    i0 = int(on[0])
    ds = np.diff(s[i0:])
    ds = (ds + 0.5 * total) % total - 0.5 * total
    way = np.r_[0.0, np.cumsum(ds)]
    way = way * (1.0 if way[np.argmax(np.abs(way))] >= 0 else -1.0)
    done = np.flatnonzero(way >= total)
    finished = bool(len(done))
    i1 = i0 + int(done[0]) if finished else i0 + int(np.argmax(way))
    if i1 <= i0 + 2:
        return None
    tt, ee = t[i0:i1 + 1], e[i0:i1 + 1]
    dt = np.clip(np.gradient(tt), 0.0, 0.2)
    rmse = float(np.sqrt(np.sum(dt * ee**2) / max(1e-9, np.sum(dt))))
    part = float(min(1.0, way.max() / total))
    g = lap_grade(rmse, float(tt[-1] - tt[0]), finished, part)
    return {"rmse_cm": rmse, "time_s": float(tt[-1] - tt[0]), "finished": finished, "part": part, "start_s": float(tt[0]),
            "stop_s": float(tt[-1]), "max_cm": float(np.abs(ee).max()), "mean_cm": float(np.sum(dt * ee) / np.sum(dt)),
            "i0": i0, "i1": i1, **g}
