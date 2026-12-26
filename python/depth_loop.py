"""Lap version P2: distance between drone and board, measured by the full width of the drone and held with a model of the pitch axis.

Identified from the recorded video of 55 laps (2026-12-25 and 26):

    gap' = v,   lag * v' = -K * deadzone(u(t - delay)) + drift + push * v_right - suction * (65 / gap - 1) - v

A command needs about 1.1 s to show, the board pulls a near drone towards itself, and the drift is between 15 cm/s towards the
board and 20 cm/s towards the camera (first flight after a battery change). The observer runs this model with the commands
that were really sent; the controller works on the state at the time when a new command arrives.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from board_geometry import BoardCamera

Vec2 = Tuple[float, float]
SPAN_CM = 18.86      # width of the silhouette as `SpanWidth` measures it, guards included (55 laps, both drones)


class SpanWidth:
    """Full width of the dark silhouette [px]. The older `SilhouetteWidth` looks at 53 columns only: a drone that comes
    nearer to the camera than 65 cm from the board is cut off there and seems to stay where it is."""

    HALF_W, HALF_H, UP, LEVEL = 75, 20, 4, 0.16
    LIGHT, STEADY = 0.984, (0.955, 1.02)     # brightness against the learned background: usual value and range (57 of 58 flights)

    def __init__(self) -> None:
        self.relight = ""     # "" as flown on 2026-12-26, "auto": corrected when the light has changed, "always": for the score
        self._lights: Deque[float] = deque(maxlen=30)
        self.scale = 1.0      # the drone that the simulator draws is a little narrower than the real one
        self.bg: Optional[np.ndarray] = None
        self._acc: List[np.ndarray] = []

    @staticmethod
    def _red(img: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(img[:, :, 2], (3, 3), 0.7)

    def learn(self, frame: np.ndarray) -> None:
        self._acc = (self._acc + [self._red(frame)])[-9:]
        self.bg = np.median(np.stack(self._acc), axis=0).astype(np.float32)

    def measure(self, frame: np.ndarray, center_px: Optional[Vec2]) -> Optional[float]:
        if self.bg is None or center_px is None or self.bg.shape != frame.shape[:2]:
            return None
        h, w = self.bg.shape
        x, y = int(center_px[0]), int(center_px[1])
        ya, yb, xa, xb = y - self.HALF_H, y + self.HALF_H + 1, max(0, x - self.HALF_W), min(w, x + self.HALF_W + 1)
        if ya < 1 or yb > h - 1 or not 0 <= x < w or xb - xa < 30:
            return None
        ea, eb = max(0, xa - 2), min(w, xb + 2)   # two more columns for the blur
        now = self._red(frame[ya - 1:yb + 1, ea:eb])[1:-1, xa - ea:xa - ea + xb - xa].astype(np.float32)
        b = self.bg[ya:yb, xa:xb]
        if self.relight:
            light = self._light(now, b, x - xa)
            if self.relight == "auto":          # median of the last second: as long as the light is steady nothing is touched
                self._lights.append(light)
                light = float(np.median(self._lights))
            if self.relight == "always" or not self.STEADY[0] <= light <= self.STEADY[1]:
                now = now * (self.LIGHT / light)
        return self._extent(now, b, x - xa)

    def _light(self, now: np.ndarray, b: np.ndarray, at: int) -> float:
        """How bright the camera shows the surroundings of the drone, 1 = as when the background was learned. When the automatic
        exposure or the daylight makes the red track 13 % darker, all of it counts as drone (flight 174904: one second lost)."""
        away = np.ones(b.shape, bool)
        away[self.HALF_H - 14:self.HALF_H + 15, max(0, at - 40):at + 41] = False
        away &= b > 25.0
        return float(np.clip(np.median(now[away] / b[away]), 0.6, 1.6)) if away.sum() > 200 else 1.0

    def _extent(self, now: np.ndarray, b: np.ndarray, at: int) -> Optional[float]:
        """Width of the dark run through column `at` of the cut-out."""
        d = np.clip((b - now) / np.maximum(b, 60.0), 0.0, 1.0)
        d = cv2.resize(d, None, fx=self.UP, fy=1, interpolation=cv2.INTER_LINEAR)
        on = (np.partition(d, -2, axis=0)[-2:].mean(axis=0) > self.LEVEL).astype(np.uint8)[None]
        on = cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((1, 11), np.uint8))[0] > 0
        c = at * self.UP
        core = on[max(0, c - 12):c + 13]
        if not core.any():
            return None
        k = max(0, c - 12) + int(np.argmax(core))
        off = np.flatnonzero(~on)
        left, right = off[off < k], off[off > k]
        if not len(left) or not len(right):       # reaches the edge of the search window
            return None
        px = float(right[0] - left[-1] - 1) / self.UP * self.scale
        return px if px >= 20.0 else None


def gap_from_span(cam: BoardCamera, span_px: float, p_camera: Vec2) -> float:
    """Distance from the board [cm] of a drone that is `span_px` wide and appears at `p_camera` on the board."""
    ray = np.array([p_camera[0] - cam.offset_x, p_camera[1] + cam.height, cam.distance])
    along = float(cam.R[2] @ ray)                 # depth along the optical axis of the board point behind the drone
    return cam.distance * (1.0 - cam.focal_px * SPAN_CM / span_px / along)


class GapLoop:
    """Observer [gap, speed, drift, height error of the range finder] and state feedback for the pitch axis."""

    H = 1.0 / 60.0

    def __init__(self, cam: BoardCamera, ref_cm: float, cfg: Dict[str, Any]):
        q = cfg["controller"]["gap_loop"]
        self.cam, self.ref = cam, float(ref_cm)
        self.k, self.dz = float(q["gain"]), float(q["deadzone_rc"])
        self.lag, self.delay = float(q["lag_s"]), float(q["delay_s"])
        self.push, self.suction = float(q["push_right"]), float(q["suction_cm_s"])
        self.corner = float(q.get("corner_cm_s", 0.0))   # known push to the board when the way to the right along the floor begins
        self.wn, self.zeta = float(q["wn"]), float(q["zeta"])
        self.kp = float(q.get("kp", 0.0))          # P3: speed demanded per cm of error, no speed feedback (the lag is short, the delay long)
        self.v_max, self.v_near, self.near = float(q["max_speed_cm_s"]), float(q["max_speed_near_cm_s"]), float(q["near_cm"])
        self.u_max, self.slew = float(q["max_rc"]), float(q["slew_rc_s"])
        self.u_away = float(q.get("max_rc_away", self.u_max))
        self.pull_max = float(q.get("pull_max_cm_s", 999.0))
        self.r_span, self.q_drift = float(q["span_noise_cm"]), float(q["drift_noise"])
        self.drift0 = float(q["drift_cm_s"])
        self.reset()

    def reset(self) -> None:
        self.x = np.array([self.ref, 0.0, self.drift0, 0.0])
        self.P = np.diag([8.0**2, 8.0**2, 7.0**2, 2.0**2])
        self.t, self.u, self.vx = 0.0, 0.0, 0.0
        self.sent: Deque[Tuple[float, float]] = deque([(-9.0, 0.0)], maxlen=200)
        self._tof_off: List[float] = []
        self.gap_span = self.gap_tof = math.nan
        self._bad = 0
        self.active = False

    @property
    def gap(self) -> float:
        return float(max(5.0, min(260.0, self.x[0])))

    @property
    def rate(self) -> float:
        return float(self.x[1])

    # -- model -------------------------------------------------------------------------------------------------------
    def _command(self, t: float) -> float:
        for ts, u in reversed(self.sent):
            if ts <= t:
                return -self.k * math.copysign(max(0.0, abs(u) - self.dz), u)
        return 0.0

    def _pull(self, gap: float) -> float:
        return -min(self.pull_max, self.suction * (65.0 / max(12.0, gap) - 1.0))

    def _run(self, x: np.ndarray, t0: float, t1: float, vx: float) -> np.ndarray:
        g, v, d = float(x[0]), float(x[1]), float(x[2])
        n = max(1, int(math.ceil((t1 - t0) / self.H)))
        h = (t1 - t0) / n
        for i in range(n):
            goal = (self._command(t0 + (i + 0.5) * h - self.delay) if self.active else 0.0) + d + self.push * vx + self._pull(g)
            v += h * (goal - v) / self.lag
            g += h * v
        return np.array([g, v, d, float(x[3])])

    def mark_sent(self, u: float) -> None:
        """The pitch command that was really sent with this frame."""
        self.active = True
        self.sent.append((self.t, float(u)))

    # -- measurements --------------------------------------------------------------------------------------------------
    def collect_reference(self, p_camera: Vec2, tof_cm: Optional[float]) -> None:
        """Offset of the range finder while the drone still hovers above its mark."""
        if tof_cm is not None and 25.0 < tof_cm < 250.0:
            c = self.cam
            true_h = c.height + (-p_camera[1] - c.height) * (c.distance - self.gap) / c.distance
            if -8.0 < true_h - tof_cm < 14.0:
                self._tof_off.append(true_h - float(tof_cm))

    def _update(self, h: np.ndarray, z: float, r: float, gate: float) -> bool:
        y = z - float(h @ self.x)
        s = float(h @ self.P @ h) + r * r
        if abs(y) > gate * math.sqrt(s):
            return False
        k = self.P @ h / s
        self.x = self.x + k * y
        self.P = self.P - np.outer(k, h @ self.P)
        self.P = 0.5 * (self.P + self.P.T)
        return True

    def update(self, dt: float, span_px: Optional[float], p_camera: Optional[Vec2], tof_cm: Optional[float]) -> float:
        dt = max(1e-3, min(0.2, dt))
        a = 1.0 / self.lag
        F = np.array([[1.0, dt, 0.0, 0.0], [a * dt * self.suction * 65.0 / max(20.0, self.gap) ** 2, 1.0 - a * dt, a * dt, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        self.x = self._run(self.x, self.t, self.t + dt, self.vx)
        self.t += dt
        self.P = F @ self.P @ F.T + np.diag([1.0 * dt, 9.0**2 * dt, self.q_drift**2 * dt, 0.3**2 * dt])
        if span_px is not None and p_camera is not None:
            self.gap_span = gap_from_span(self.cam, span_px, p_camera)
            ok = self._update(np.array([1.0, 0.0, 0.0, 0.0]), self.gap_span, self.r_span, 3.5)
            self._bad = 0 if ok else self._bad + 1
            if self._bad > 8:  # it stays different: believe the picture
                self.P[0, 0] += 200.0
                self._bad = 0
        c = self.cam
        if tof_cm is not None and p_camera is not None and 25.0 < tof_cm < 280.0:
            over = -p_camera[1] - c.height
            if abs(over) > 35.0:
                off = float(np.median(self._tof_off)) if len(self._tof_off) >= 5 else 0.0
                self.gap_tof = c.distance - c.distance * (tof_cm + off - c.height) / over
                if -40.0 < self.gap_tof < 220.0:
                    self._update(np.array([1.0, 0.0, 0.0, -c.distance / over]), self.gap_tof, 6.0 * c.distance / abs(over), 3.0)
        self.x[0], self.x[1] = max(5.0, min(260.0, self.x[0])), max(-70.0, min(70.0, self.x[1]))
        self.x[2], self.x[3] = max(-30.0, min(30.0, self.x[2])), max(-6.0, min(6.0, self.x[3]))
        return self.gap

    # -- control ---------------------------------------------------------------------------------------------------------
    def control(self, dt: float, vx_now: float, vx_ahead: float, corner_ahead: bool = False) -> float:
        """Pitch command, + = towards the board. vx_ahead: planned speed to the right when this command takes effect."""
        self.vx = vx_now
        g, v, d, _ = self._run(self.x, self.t, self.t + self.delay, 0.5 * (vx_now + vx_ahead))
        k1, k2 = (self.kp, 0.0) if self.kp > 0.0 else (self.wn**2 * self.lag, 2.0 * self.zeta * self.wn * self.lag - 1.0)
        away = self.v_near if g < self.near else self.v_max
        want = max(-self.v_max, min(away, k1 / (1.0 + k2) * (self.ref - g)))      # + = away from the board
        w = (1.0 + k2) * want - k2 * v - d - self.push * vx_ahead - self._pull(g) + (self.corner if corner_ahead else 0.0)
        u = -(w / self.k + self.dz * math.tanh(w / 3.0))
        u = max(-self.u_away, min(self.u_max, u))
        self.u += max(-self.slew * dt, min(self.slew * dt, u - self.u))
        return self.u
