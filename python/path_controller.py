"""Model-based 2-DOF path controller for the real Tello (delay-compensated PID + inverse-model feedforward).

Signal flow (one instance per image axis, X = roll, Z = throttle):

  red line + speed profile --> r(th), r', r'', r''' --> inverse plant model --> w_ff --+
                                                                                       v
  camera p(t) --> Kalman observer --> predictor p(t+tau) --> PID on e(t+tau) --> w_fb-(+)--> 1/K(y) + dead-zone inverse --> RC

Each axis was identified from the 2026-12-22 R422 flights as a Hammerstein model (see python/tello_twin.py):

  v'' + 2*zeta*wn*v' + wn^2*v = wn^2 * K(y) * deadzone(u(t - tau)),     p' = v + d

`w` always denotes the velocity command K(y)*deadzone(u) in cm/s, so feedforward and feedback share one unit and only
the last step converts them to RC. Coordinates are image cm: +x right, +z down.
"""

from __future__ import annotations

import copy
import math
from collections import deque
from dataclasses import dataclass, replace
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

_H = 1.0 / 120.0  # observer / predictor integration step (s)
Vec2 = Tuple[float, float]


# ----------------------------------------------------------------------------------------------------------------------
# Plant model and state estimation
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class AxisModel:
    """Identified Hammerstein model of one Tello axis."""

    gain: float                # K at mid height [cm/s per RC]
    deadzone_rc: float         # RC magnitude that produces no motion
    wn: float                  # velocity-loop natural frequency [rad/s]
    zeta: float                # velocity-loop damping ratio
    delay_s: float             # total delay: camera frame -> rc packet -> airframe reaction [s]
    height_slope: float = 0.0  # K(y) = gain * (1 + slope*h), h = -1 / 0 / +1 at 60 / 135 / 210 cm above the floor
    dist_std: float = 3.0      # std of the slow velocity disturbance [cm/s] (drafts, model error)
    dist_tau_s: float = 0.6    # its correlation time [s]

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AxisModel":
        return cls(
            gain=float(d["gain"]),
            deadzone_rc=float(d.get("deadzone_rc", 0.0)),
            wn=float(d["wn"]),
            zeta=float(d["zeta"]),
            delay_s=float(d.get("delay_s", 0.0)),
            height_slope=float(d.get("height_slope", 0.0)),
            dist_std=float(d.get("dist_std", 3.0)),
            dist_tau_s=float(d.get("dist_tau_s", 0.6)),
        )

    def k(self, h: float) -> float:
        return self.gain * max(0.35, 1.0 + self.height_slope * max(-1.2, min(1.2, h)))

    def to_w(self, u: float, h: float) -> float:
        """RC -> velocity command (forward static nonlinearity)."""
        m = abs(u) - self.deadzone_rc
        return math.copysign(self.k(h) * m, u) if m > 0.0 else 0.0

    def to_rc(self, w: float, h: float, blend: float) -> float:
        """Velocity command -> RC. The dead-zone inverse is smoothed over `blend` cm/s to avoid chattering at w = 0."""
        return w / self.k(h) + self.deadzone_rc * math.tanh(w / max(0.5, blend))


class AxisObserver:
    """Steady-state Kalman observer on [position, velocity, acceleration, disturbance], driven by the RC in flight."""

    def __init__(self, model: AxisModel, meas_std_cm: float, accel_noise: float, dt_nominal: float = 1.0 / 30.0):
        self.m = model
        self.gain = self._steady_gain(meas_std_cm, accel_noise, dt_nominal)
        self._phi = self._discretise(model, _H)
        self.cmds: Deque[Tuple[float, float]] = deque(maxlen=64)
        self.reset(0.0, 0.0)

    def _steady_gain(self, r_std: float, q_acc: float, dt: float) -> List[float]:
        m = self.m
        f = np.array(
            [[0, 1, 0, 1], [0, 0, 1, 0], [0, -m.wn**2, -2 * m.zeta * m.wn, 0], [0, 0, 0, -1.0 / m.dist_tau_s]], float
        )
        qc = np.diag([0.2, 0.0, q_acc**2, 2.0 * m.dist_std**2 / m.dist_tau_s])
        a = np.eye(4)
        term = np.eye(4)
        for k in range(1, 12):
            term = term @ f * dt / k
            a = a + term
        q = 0.5 * dt * (a @ qc @ a.T + qc)
        h = np.array([[1.0, 0, 0, 0]])
        p = np.eye(4) * 50.0
        g = np.zeros((4, 1))
        for _ in range(600):
            p = a @ p @ a.T + q
            g_new = p @ h.T / (float((h @ p @ h.T)[0, 0]) + r_std**2)
            p = (np.eye(4) - g_new @ h) @ p
            done = float(np.abs(g_new - g).max()) < 1e-6 * (1.0 + float(np.abs(g_new).max()))
            g = g_new
            if done:
                break
        return [float(v) for v in g[:, 0]]

    @staticmethod
    def _discretise(m: AxisModel, h: float) -> Tuple[float, ...]:
        """Exact zero-order-hold step of [p, v - w, a] for a constant velocity command w."""
        f = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, -m.wn**2, -2.0 * m.zeta * m.wn]]) * h
        e, term = np.eye(3), np.eye(3)
        for k in range(1, 14):
            term = term @ f / k
            e = e + term
        return tuple(float(x) for x in (e[0, 1], e[0, 2], e[1, 1], e[1, 2], e[2, 1], e[2, 2]))

    def reset(self, t: float, p: float, v: float = 0.0, a: float = 0.0, d: float = 0.0) -> None:
        self.t, self.p, self.v, self.a, self.d = float(t), float(p), float(v), float(a), float(d)

    @property
    def vel(self) -> float:
        """Estimated true velocity (model velocity + disturbance)."""
        return self.v + self.d

    def push_command(self, t: float, w: float) -> None:
        self.cmds.append((float(t), float(w)))

    def _run(self, t0: float, t1: float) -> Tuple[float, float, float, float]:
        """Propagate the state from t0 to t1 with the RC commands sent `delay_s` earlier."""
        p, v, a, d = self.p, self.v, self.a, self.d
        n = max(0, int(round((t1 - t0) / _H)))
        if n == 0:
            return p, v, a, d
        e01, e02, e11, e12, e21, e22 = self._phi
        dk = 1.0 - _H / self.m.dist_tau_s
        cmds = self.cmds
        t = t0 - self.m.delay_s
        i = len(cmds) - 1
        while i >= 0 and cmds[i][0] > t:
            i -= 1
        w = cmds[i][1] if i >= 0 else 0.0
        t_next = cmds[i + 1][0] if i + 1 < len(cmds) else 1e18
        for _ in range(n):
            while t >= t_next:
                i += 1
                w = cmds[i][1]
                t_next = cmds[i + 1][0] if i + 1 < len(cmds) else 1e18
            x = v - w
            p += w * _H + e01 * x + e02 * a + d * _H
            v = w + e11 * x + e12 * a
            a = e21 * x + e22 * a
            d *= dk
            t += _H
        return p, v, a, d

    def predict_to(self, t: float) -> None:
        if t - self.t > 2.0:  # never integrate over a long gap (or from an unset clock): it would block the control loop
            self.t = t
        elif t > self.t:
            self.p, self.v, self.a, self.d = self._run(self.t, t)
            self.t = t

    def correct(self, z: float) -> float:
        r = z - self.p
        g = self.gain
        self.p += g[0] * r
        self.v += g[1] * r
        self.a += g[2] * r
        self.d += g[3] * r
        return r

    def lookahead(self, horizon_s: float) -> Tuple[float, float, float, float]:
        """State `horizon_s` ahead, using the RC commands that are already on their way (Smith-type prediction)."""
        return self._run(self.t, self.t + horizon_s)


class ResponseEstimator:
    """Recursive in-flight estimate of (gain factor, constant drift) of one axis.

    Regression of the displacement over a short window on the displacement predicted by the open-loop model, starting
    from the identified model as prior. Used to correct the gain and to report the health of the drone.
    """

    def __init__(self, model: AxisModel, gain_std: float, drift_std: float, noise: float = 4.0, corr_s: float = 0.6, window_s: float = 0.4):
        self.free = AxisObserver(model, 0.3, 40.0)   # never corrected: pure model response to the rc history
        self.gain_std, self.drift_std, self.window_s = gain_std, drift_std, window_s
        self.r = noise**2 * corr_s                    # disturbances are correlated over corr_s
        self.reset(0.0)

    def reset(self, t: float) -> None:
        self.free.cmds.clear()
        self.free.reset(t, 0.0)
        self.k, self.b = 1.0, 0.0
        self.pkk, self.pkb, self.pbb = self.gain_std**2, 0.0, self.drift_std**2
        self.hist: Deque[Tuple[float, float, float]] = deque()

    def restart_window(self) -> None:
        self.hist.clear()

    def update(self, t: float, p: float) -> None:
        self.free.predict_to(t)
        self.hist.append((t, p, self.free.p))
        while len(self.hist) > 2 and t - self.hist[1][0] >= self.window_s:
            self.hist.popleft()
        t0, p0, m0 = self.hist[0]
        w = t - t0
        if w < 0.9 * self.window_s or w > 1.6 * self.window_s:
            return
        y, m = (p - p0) / w, (self.free.p - m0) / w
        e = max(-20.0, min(20.0, y - self.k * m - self.b))
        dt = t - self.hist[-2][0]
        ck, cb = self.pkk * m + self.pkb, self.pkb * m + self.pbb
        s = ck * m + cb + self.r / max(0.01, dt)
        self.k += ck / s * e
        self.b += cb / s * e
        self.pkk -= ck * ck / s
        self.pkb -= ck * cb / s
        self.pbb -= cb * cb / s


# ----------------------------------------------------------------------------------------------------------------------
# Reference trajectory
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class SpeedLimits:
    vx: float             # horizontal cruise limit [cm/s]
    vz_up: float          # climb limit [cm/s]
    vz_down: float        # descent limit [cm/s]
    acc_t: float = 40.0   # tangential acceleration limit [cm/s^2]
    acc_n: float = 45.0   # centripetal acceleration limit [cm/s^2] (sets the corner speed)
    v_start: float = 6.0
    v_end: float = 14.0

    def scaled(self, k: float) -> "SpeedLimits":
        return replace(self, vx=self.vx * k, vz_up=self.vz_up * k, vz_down=self.vz_down * k,
                       acc_t=self.acc_t * k, acc_n=self.acc_n * k * k)


def _gauss(x: np.ndarray, sigma: float) -> np.ndarray:
    if sigma < 0.3:
        return x
    r = int(math.ceil(3.5 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    return np.column_stack(
        [np.convolve(np.pad(x[:, j], r, mode="edge"), k, mode="valid") for j in range(x.shape[1])]
    )


def _smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    """Fourth-order Gaussian smoothing 2G - G*G: rounds corners but does not shrink circles towards their centre."""
    g = _gauss(x, sigma)
    return 2.0 * g - _gauss(g, sigma)


class PathGeometry:
    """Arc-length parametrised centre line (cm) shared by all references of one track."""

    def __init__(self, wps_cm: np.ndarray, closed: bool, ds: float = 0.5):
        w = np.asarray(wps_cm, float)
        self.closed = bool(closed)
        poly = np.vstack([w, w[:1]]) if closed else w
        seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
        s_w = np.r_[0.0, np.cumsum(seg)]
        self.length = float(s_w[-1])
        n = max(16, int(round(self.length / ds)))
        self.ds = self.length / n
        s = np.linspace(0.0, self.length, n + 1)
        self.pts = np.column_stack([np.interp(s, s_w, poly[:, 0]), np.interp(s, s_w, poly[:, 1])])
        self.n_loop = n                  # points of one lap of a closed line
        # Height scale of the gain schedule: the lowest point of every course track is ~60 cm above the floor, and the
        # model was identified around 135 cm (circle centre) with +-75 cm of travel
        self.y_mid = float(w[:, 1].max()) - 75.0
        self.y_half = 75.0

    def rolled(self, s0: float) -> "PathGeometry":
        """The same closed line, starting (and ending) s0 cm further along: every lap is a complete lap."""
        g = copy.copy(self)
        body = np.roll(self.pts[:-1], -(int(round(s0 / self.ds)) % (len(self.pts) - 1)), axis=0)
        g.pts = np.vstack([body, body[:1]])
        return g

    def extended(self, extra_cm: float) -> "PathGeometry":
        """The same closed line flown extra_cm further than one lap: the second time over its beginning."""
        g = copy.copy(self)
        g.pts = np.vstack([self.pts, self.beyond(int(round(extra_cm / self.ds)))])
        return g

    def beyond(self, k: int) -> np.ndarray:
        """The k points that follow the end of a closed line."""
        return self.pts[(len(self.pts) - 1 + np.arange(1, k + 1)) % self.n_loop]

    def distance(self, p: Vec2) -> float:
        return float(np.hypot(self.pts[:, 0] - p[0], self.pts[:, 1] - p[1]).min())

    def nearest_around(self, p: Vec2, back: float, ahead: float) -> Tuple[float, float]:
        """Nearest point of a closed line within [-back, +ahead] cm around its start: (s, distance)."""
        n = len(self.pts) - 1
        k = np.arange(-min(n // 2 - 1, int(back / self.ds)), min(n // 2 - 1, int(ahead / self.ds)) + 1)
        q = self.pts[k % n]
        d = np.hypot(q[:, 0] - p[0], q[:, 1] - p[1])
        i = int(np.argmin(d))
        return float(k[i]) * self.ds, float(d[i])

    def nearest_s(self, p: Vec2, s_max: float) -> Tuple[float, float]:
        n = min(len(self.pts), max(2, int(s_max / self.ds) + 1))
        d = np.hypot(self.pts[:n, 0] - p[0], self.pts[:n, 1] - p[1])
        i = int(np.argmin(d))
        return i * self.ds, float(d[i])


class PathReference:
    """Time-parametrised nominal trajectory r(th), starting at rest, with smooth derivatives up to jerk."""

    DT = 1.0 / 100.0

    def __init__(self, geo: PathGeometry, lim: SpeedLimits, smooth_cm: float, smooth_s: float,
                 start_s: float = 0.0, approach_from: Optional[Vec2] = None, extend_cm: float = 60.0):
        ds = geo.ds
        i_cut = max(0, min(len(geo.pts) - 8, int(round(start_s / ds))))
        body = geo.pts[i_cut:]
        self.s_offset = i_cut * ds       # path length already behind the entry point
        self.approach_len = 0.0
        if approach_from is not None:
            a = np.asarray(approach_from, float)
            gap = float(np.linalg.norm(body[0] - a))
            k = max(2, int(round(gap / ds)))
            f = np.linspace(0.0, 1.0, k, endpoint=False)[:, None]
            body = np.vstack([a + f * (body[0] - a), body])
            self.approach_len = gap
        n = len(body) - 1
        ne = int(round(extend_cm / ds))
        t0 = body[min(4, n)] - body[0]
        t0 = t0 / max(1e-9, float(np.linalg.norm(t0)))
        k = np.arange(1, ne + 1)[:, None] * ds
        head = body[0] - k[::-1] * t0
        if geo.closed:
            tail = geo.beyond(ne)
        else:
            t1 = body[-1] - body[max(0, n - 8)]
            tail = body[-1] + k * t1 / max(1e-9, float(np.linalg.norm(t1)))
        ext = _smooth(np.vstack([head, body, tail]), smooth_cm / ds)
        d1 = np.gradient(ext, ds, axis=0)
        tan = d1 / np.maximum(1e-9, np.linalg.norm(d1, axis=1))[:, None]
        kap = _gauss(np.linalg.norm(np.gradient(tan, ds, axis=0), axis=1)[:, None], 2.0 / ds)[:, 0]

        # Speed profile: axis limits, corner limit, then forward / backward acceleration passes
        v = np.minimum(lim.vx / np.maximum(1e-3, np.abs(tan[:, 0])),
                       np.where(tan[:, 1] < 0, lim.vz_up, lim.vz_down) / np.maximum(1e-3, np.abs(tan[:, 1])))
        v = np.minimum(v, np.sqrt(lim.acc_n / np.maximum(1e-4, kap)))
        i0, i1 = ne, ne + n
        v[: i0 + 1] = np.minimum(v[: i0 + 1], lim.v_start)
        v[i1:] = np.minimum(v[i1:], lim.v_end)
        q = v * v
        two_a = 2.0 * lim.acc_t * ds
        ql = q.tolist()
        for i in range(i0 + 1, len(ql)):
            m = ql[i - 1] + two_a
            if ql[i] > m:
                ql[i] = m
        for i in range(len(ql) - 2, i0 - 1, -1):
            m = ql[i + 1] + two_a
            if ql[i] > m:
                ql[i] = m
        v = np.sqrt(np.maximum(1.0, np.asarray(ql)))

        # Time parametrisation, then smoothing in time so that velocity / acceleration / jerk are feasible
        seg_t = ds / (0.5 * (v[i0:-1] + v[i0 + 1 :]))
        t = np.r_[0.0, np.cumsum(seg_t)]
        self.length = n * ds
        self.t_end = float(t[n])
        tg = np.arange(0.0, t[-1], self.DT)
        s_axis = np.arange(len(t)) * ds
        self.s = np.interp(tg, t, s_axis)
        path = np.column_stack([np.interp(self.s, s_axis, ext[i0:, j]) for j in range(2)])
        path = _smooth(path, smooth_s / self.DT)
        self.r = path
        self.dr = np.gradient(path, self.DT, axis=0)
        self.ddr = np.gradient(self.dr, self.DT, axis=0)
        self.dddr = _gauss(np.gradient(self.ddr, self.DT, axis=0), 0.03 / self.DT)
        self.n = len(tg)

    def at(self, th: float, arr: np.ndarray, axis: int) -> float:
        q = max(0.0, min(self.n - 1.001, th / self.DT))
        i = int(q)
        f = q - i
        return float(arr[i, axis] * (1.0 - f) + arr[i + 1, axis] * f)

    def s_at(self, th: float) -> float:
        q = max(0.0, min(self.n - 1.001, th / self.DT))
        i = int(q)
        return float(self.s[i] + (q - i) * (self.s[i + 1] - self.s[i]))

    def project(self, p: Vec2, th: float, back_s: float = 0.7, fwd_s: float = 0.7) -> float:
        """Clock value of the trajectory point nearest to p inside a local window (no jumps across the loop)."""
        i0 = max(0, int((th - back_s) / self.DT))
        i1 = min(self.n, int((th + fwd_s) / self.DT) + 1)
        if i1 - i0 < 2:
            return th
        d = (self.r[i0:i1, 0] - p[0]) ** 2 + (self.r[i0:i1, 1] - p[1]) ** 2
        return (i0 + int(np.argmin(d))) * self.DT


# ----------------------------------------------------------------------------------------------------------------------
# Controller
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class LoopGains:
    """PID gains in RC units (RC per cm, per cm*s, per cm/s), evaluated at mid height."""

    kp: float
    ki: float
    kd: float
    ka: float = 0.0  # RC per cm/s^2 (only needed for the lightly damped Lab 1 plant)
    kw: float = 0.0  # share of the estimated drift that is cancelled directly (0..1)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LoopGains":
        return cls(float(d["kp"]), float(d.get("ki", 0.0)), float(d.get("kd", 0.0)), float(d.get("ka", 0.0)),
                   float(d.get("kw", 0.0)))


def design_gains(m: AxisModel, bw: float, ki: float = 0.0) -> LoopGains:
    """Pole placement (s + bw)(s^2 + 1.6*bw*s + 1.3*bw^2) for the delay-free model; used for the Lab 1 simulator plant."""
    c2, c1, c0 = 2.6 * bw, 2.9 * bw * bw, 1.3 * bw**3
    w2 = m.wn**2
    return LoopGains(c0 / w2 / m.gain, ki / m.gain, max(0.0, c1 / w2 - 1.0) / m.gain,
                     max(0.0, c2 - 2 * m.zeta * m.wn) / w2 / m.gain)


@dataclass
class TrackCommand:
    u_x: float
    u_z: float
    stage: str                 # "launch", "merge" or "track"
    target_cm: Vec2
    finished: bool = False


class PredictivePathController:
    """Launch -> merge -> track along the red line with two delay-compensated PID loops and an adaptive clock."""

    # The drone answers to the launch command: speed [cm/s] or displacement [cm]. The hover itself drifts up to 9 cm/s.
    WAKE_SPEED, WAKE_MOVE = 10.0, 8.0
    RUN_UP = 80.0  # [cm] of the plan in which the drone may start with the speed that it has when it begins to obey
    # When the model has moved this far [cm] the drone must have made at least this share of it (correct starts: > 0.45)
    START_CHECKS, START_SHARE = (8.0, 16.0), 0.40

    def __init__(self, wps_cm: np.ndarray, closed: bool, model_x: AxisModel, model_z: AxisModel, p: Dict[str, Any]):
        self.mx, self.mz = replace(model_x), replace(model_z)
        self.g0 = (model_x.gain, model_z.gain)  # identified gains: the feedback stays tied to them
        self.geo = self.geo0 = PathGeometry(wps_cm, closed)
        # Complete lap: start and finish at the place where the drone joins the line, looked for around the launch point
        self.full_lap = bool(p.get("full_lap", False)) and self.geo.closed
        self.join_range = (float(p.get("join_back_cm", 80.0)), float(p.get("join_ahead_cm", 80.0)))
        # One lap is counted from the place where the drone first comes within cover_tol_cm of the line, and it then flies
        # overshoot_cm further. Small errors afterwards (corners) do not make the flight longer.
        self.cover_tol_cm = float(p.get("cover_tol_cm", 8.0))
        self.overshoot_cm = float(p.get("overshoot_cm", 15.0))
        self.cover_max_cm = float(p.get("cover_max_cm", 120.0)) if self.full_lap else 0.0   # 0 = stop after one lap
        self.feedforward = float(p.get("feedforward", 1.0))          # experiments: 0 = feedback only
        self.predictor = bool(p.get("delay_compensation", True))    # experiments: False = plain PID on the present state
        self.base_lim = SpeedLimits(
            vx=float(p.get("cruise_vx_cm_s", 40.0)), vz_up=float(p.get("climb_cm_s", 42.0)),
            vz_down=float(p.get("descent_cm_s", 26.0)), acc_t=float(p.get("accel_tangent_cm_s2", 40.0)),
            acc_n=float(p.get("accel_corner_cm_s2", 45.0)), v_end=float(p.get("finish_speed_cm_s", 14.0)),
        )
        self.lim = self.base_lim
        self.gx = LoopGains.from_dict(p["x"])
        self.gz = LoopGains.from_dict(p["z"])
        self.clock_gain = float(p.get("clock_gain", 1.5))
        self.smooth_cm = float(p.get("path_smooth_cm", 4.0))
        self.smooth_s = float(p.get("time_smooth_s", 0.12))
        self.blend = (float(p.get("deadzone_blend_x", 3.0)), float(p.get("deadzone_blend_z", 4.0)))
        self.int_limit = float(p.get("integral_limit_cm_s", 6.0))
        self.fb_limit = float(p.get("feedback_limit_cm_s", 45.0))
        self.launch_speed = float(p.get("launch_speed_cm_s", 38.0))
        self.launch_timeout_s = float(p.get("launch_timeout_s", 4.5))
        self.direct_entry_cm = float(p.get("direct_entry_cm", 34.0))
        self.entry_skip_cm = float(p.get("entry_skip_cm", 35.0))
        self.merge_speed = float(p.get("merge_speed_cm_s", 20.0))
        self.finish_margin_cm = float(p.get("finish_margin_cm", 8.0))
        self.finish_tol_cm = float(p.get("finish_tol_cm", 14.0))
        self.soft_error_cm = float(p.get("soft_error_cm", 25.0))    # far off the line for soft_after_s -> careful mode
        self.soft_after_s = float(p.get("soft_after_s", 0.35))
        self.soft_gain = float(p.get("soft_gain", 0.5))
        self.soft_clock = float(p.get("soft_clock", 0.65))
        self.fall_slip = float(p.get("guard_slip_cm_s", 14.0))      # unexplained sink that counts as a fall
        self.fall_clock = float(p.get("fall_clock", 0.3))
        self.lag_comp = bool(p.get("lag_compensation", True))
        pt = p.get("point", {})  # laser guidance and landing alignment: own gains, softer than on the line
        self.point_x = {"k": 1.4, "damping": 0.8, "ka": 0.15, "kw": 0.65, **pt.get("x", {})}
        self.point_z = {"k": 1.5, "damping": 0.55, "ka": 0.0, "kw": 0.45, **pt.get("z", {})}
        self.point_descent = float(pt.get("descent_scale", 1.0))
        meas = (float(p.get("meas_std_x_cm", 0.35)), float(p.get("meas_std_z_cm", 0.25)))
        acc = (float(p.get("accel_noise_x", 25.0)), float(p.get("accel_noise_z", 25.0)))
        self.ox = AxisObserver(self.mx, meas[0], acc[0])
        self.oz = AxisObserver(self.mz, meas[1], acc[1])
        ad = p.get("adapt", {})
        self.adapt = (float(ad.get("x", 0.0)), float(ad.get("z", 0.0)))  # prior std of the gain factor, 0 = fixed gain
        self.adapt_range = (float(ad.get("min", 0.6)), float(ad.get("max", 2.2)))
        self.ex = ResponseEstimator(model_x, self.adapt[0] or 0.15, 3.0, float(ad.get("noise_x", 4.0)))
        self.ez = ResponseEstimator(model_z, self.adapt[1] or 0.10, 2.0, float(ad.get("noise_z", 3.0)))
        self.ref = self._build_ref(0.0, None)
        self.reset()

    # -- set-up ------------------------------------------------------------------------------------------------------
    def _build_ref(self, start_s: float, approach_from: Optional[Vec2]) -> PathReference:
        return PathReference(self.geo, self.lim, self.smooth_cm, self.smooth_s, start_s, approach_from)

    def set_speed_scale(self, scale: float) -> None:
        self.lim = self.base_lim.scaled(float(scale))
        self.ref = self._build_ref(0.0, None)

    def reset(self) -> None:
        self.t: Optional[float] = None
        self.stage = "idle"
        self.awake = False
        self.th = 0.0
        self.ix = self.iz = 0.0
        self.offset: Vec2 = (0.0, 0.0)
        self.offset_T = 1.0
        self.offset_t0 = 0.0
        self.launch_t0 = 0.0
        self.launch_p: Vec2 = (0.0, 0.0)
        self.t_awake: Optional[float] = None
        self.moved = False      # the tracked object has answered to rc at least once
        self._start: Optional[Tuple[int, float, float, int]] = None  # axis, direction, position when it answered, check no.
        self.false_starts = 0
        self.extra_cm: Optional[float] = None     # way flown a second time [cm]; None = the drone has not joined the line yet
        self._entry_from: Optional[Vec2] = None
        self.lost_s = 0.0
        self._lag, self._period = 0.02, 1.0 / 30.0  # capture -> packet sent, time between frames (running averages)
        self.soft = False       # careful mode: reduced gains and speed after a large deviation
        self._far_s = 0.0
        self._reject: List[Tuple[float, float, float]] = []  # measurements that do not fit the prediction, in a row
        self._fast: Deque[Tuple[float, float, float, float]] = deque(maxlen=5)
        self._slips: Deque[Tuple[float, float]] = deque(maxlen=7)
        self.dbg: Dict[str, float] = {}
        self.ox.cmds.clear()
        self.oz.cmds.clear()
        self.mx.gain, self.mz.gain = self.g0
        self.ex.reset(0.0)
        self.ez.reset(0.0)

    def h(self, y_cm: float) -> float:
        return (self.geo.y_mid - y_cm) / self.geo.y_half

    # -- estimator -----------------------------------------------------------------------------------------------------
    @property
    def pos(self) -> Vec2:
        return self.ox.p, self.oz.p

    @property
    def vel(self) -> Vec2:
        return self.ox.vel, self.oz.vel

    def observe(self, t: float, p_cm: Optional[Vec2]) -> None:
        """Feed one camera frame (t = capture time in s, p_cm = raw centroid or None when the drone was not found)."""
        if self.t is None:
            if p_cm is None:
                return
            self.ox.reset(t, p_cm[0])
            self.oz.reset(t, p_cm[1])
            self.t = t
            return
        dt = t - self.t
        if dt <= 0.0:
            return
        if dt > 2.0:  # very long gap: the prediction is worthless, restart from the measurement
            self.ox.reset(t, self.ox.p)
            self.oz.reset(t, self.oz.p)
        self.ox.predict_to(t)
        self.oz.predict_to(t)
        self.t = t
        self._period += 0.1 * (min(dt, 0.2) - self._period)
        if p_cm is None:
            self.lost_s += dt
            return
        # Outlier gate: ignore isolated jumps (false blobs), accept them when they persist
        jump = math.hypot(p_cm[0] - self.ox.p, p_cm[1] - self.oz.p)
        if jump > 14.0 + 60.0 * self.lost_s:
            self._reject.append((t, float(p_cm[0]), float(p_cm[1])))
            if len(self._reject) <= 3:
                self.lost_s += dt
                return
            # They persist, so the prediction was wrong: start again from these frames, with the speed that they show
            t0, x0, z0 = self._reject[0]
            speed = [max(-90.0, min(90.0, (b - a) / max(0.05, t - t0))) for a, b in ((x0, p_cm[0]), (z0, p_cm[1]))]
            self.ox.reset(t, p_cm[0], speed[0])
            self.oz.reset(t, p_cm[1], speed[1])
            self._fast.clear()
            self._slips.clear()
            self.ex.restart_window()
            self.ez.restart_window()
        self._reject = []
        self.lost_s = 0.0
        self.ox.correct(p_cm[0])
        self.oz.correct(p_cm[1])
        v_rc = self.oz.v
        if self.awake:
            self.moved = self.moved or math.hypot(self.ox.p - self.launch_p[0], self.oz.p - self.launch_p[1]) > 6.0
            self._estimate_response(t, p_cm)
            if self._start is not None and self._false_start(t, p_cm):
                self._launch_again(t, p_cm)
            # Vertical speed that the RC alone would give: from the model run that never sees the camera. The corrected
            # observer follows a fall and hides about half of it.
            v_rc = self.mz.gain / self.g0[1] * self.ez.free.v + self.ez.b
        self._fast.append((t, float(p_cm[1]), v_rc, self.oz.v))
        if self.awake:
            self._slips.append((t, self.sink_rate()[1]))

    def _estimate_response(self, t: float, p_cm: Vec2) -> None:
        """Update the gain estimates; frames of a fall say nothing about the response to rc and are left out."""
        if self.sink_rate(corrected=True)[1] > self.fall_slip:
            self.ex.restart_window()
            self.ez.restart_window()
        self.ex.update(t, float(p_cm[0]))
        self.ez.update(t, float(p_cm[1]))
        lo, hi = self.adapt_range
        if self.adapt[0] > 0.0:
            self.mx.gain = self.g0[0] * max(lo, min(hi, self.ex.k))
        if self.adapt[1] > 0.0:
            self.mz.gain = self.g0[1] * max(lo, min(hi, self.ez.k))
        self.dbg.update(x_gain=self.ex.k, z_gain=self.ez.k, x_drift=self.ex.b, z_drift=self.ez.b)

    def record_command(self, t: float, a_rc: float, c_rc: float) -> None:
        """Log the RC actually sent (after limits and safety guard) so that the observer knows what is in flight."""
        h = self.h(self.oz.p)
        on = 1.0 if self.awake else 0.0
        wx, wz = on * self.mx.to_w(a_rc, h), on * self.mz.to_w(-c_rc, h)
        self.ox.push_command(t, wx)
        self.oz.push_command(t, wz)
        self.ex.free.push_command(t, wx * self.g0[0] / self.mx.gain)
        self.ez.free.push_command(t, wz * self.g0[1] / self.mz.gain)

    def mark_sent(self, t_sent: float) -> None:
        """Correct the time stamp of the newest command to the moment its packet was really sent."""
        for obs in (self.ox, self.oz, self.ex.free, self.ez.free):
            if obs.cmds and abs(t_sent - obs.cmds[-1][0]) < 0.25:
                obs.cmds[-1] = (float(t_sent), obs.cmds[-1][1])
        if self.t is not None:
            self._lag += 0.15 * (max(0.0, min(0.25, t_sent - self.t)) - self._lag)

    @property
    def extra_delay(self) -> float:
        """Delay beyond the identified one when the computer is slow: late packets and long gaps between frames [s]."""
        return max(0.0, min(0.12, self._lag - 0.02 + 0.5 * (self._period - 1.0 / 30.0))) if self.lag_comp else 0.0

    def sink_rate(self, corrected: bool = False) -> Tuple[float, float]:
        """(measured descent speed, descent speed that the RC commands do not explain) over the last ~0.13 s [cm/s].

        corrected=True compares with the camera-corrected observer instead of the free-running model. The gain estimator
        needs that: with a wrong gain the free model would call every descent a fall and the gain could never be learned.
        """
        f = self._fast
        if len(f) < 4 or f[-1][0] - f[0][0] > 0.35:
            return self.oz.vel, self.oz.d
        t0 = f[0][0]
        n = float(len(f))
        st = sum(q[0] - t0 for q in f)
        sy = sum(q[1] for q in f)
        stt = sum((q[0] - t0) ** 2 for q in f)
        sty = sum((q[0] - t0) * q[1] for q in f)
        den = n * stt - st * st
        slope = (n * sty - st * sy) / den if den > 1e-9 else self.oz.vel
        model = sum(q[3 if corrected else 2] for q in f) / n
        return slope, slope - model

    @property
    def fall_limit(self) -> float:
        """Unexplained sink that counts as a fall [cm/s]; the errors of the model grow with the strength of the motors."""
        return self.fall_slip * max(1.0, self.mz.gain / self.g0[1])

    def slip_lead(self) -> float:
        """How much the unexplained sink will have grown 0.25 s from now: a real fall gains 90-160 cm/s every second."""
        q = self._slips
        if len(q) < 7 or q[-1][0] - q[0][0] > 0.6:
            return 0.0
        return 0.25 * max(0.0, min(150.0, (q[-1][1] - q[0][1]) / (q[-1][0] - q[0][0])))

    # -- entry -----------------------------------------------------------------------------------------------------------
    def begin(self, t: float) -> None:
        """Called once the drone hovers after take-off (or when RC control is handed over)."""
        self.stage = "launch"
        self.launch_t0 = t
        self.launch_p = self.pos
        self._plan_entry()

    def _plan_entry(self) -> None:
        """Choose where to join the red line from the present position and build a reference that starts at rest."""
        p = self.pos
        if self.full_lap:
            s0, gap = self.geo0.nearest_around(p, *self.join_range)
            self.geo = self.geo0.rolled(s0)
            self._entry_from = None if gap <= self.direct_entry_cm else p
            self.ref = self._build_ref(0.0, self._entry_from)
            self.th = 0.0
            self.extra_cm = None
            return
        s0, gap = self.geo.nearest_s(p, min(self.entry_skip_cm, 0.12 * self.geo.length))
        if gap <= self.direct_entry_cm:
            self.ref = self._build_ref(s0, None)
        else:
            self.ref = self._build_ref(0.0, p)
        self.th = 0.0

    def _launch_dir(self) -> Vec2:
        i = int(np.searchsorted(self.ref.s, 10.0))
        i = min(self.ref.n - 1, max(1, i))
        d = self.ref.r[i] - self.ref.r[0]
        n = max(1e-6, math.hypot(d[0], d[1]))
        return float(d[0] / n), float(d[1] / n)

    def _launch(self, t: float) -> TrackCommand:
        """Constant launch command until real motion is seen: the firmware ignores rc for a random time after take-off."""
        dx, dz = self._launch_dir()
        gap_z = float(self.ref.r[0, 1]) - self.oz.p if self.ref.approach_len == 0.0 else 0.0
        wx = self.launch_speed * dx
        wz = (self.launch_speed if dz < 0 else min(self.launch_speed, self.lim.vz_down)) * dz
        if abs(dz) < 0.6:
            wz += max(-14.0, min(14.0, 0.7 * gap_z))
        moved_x, moved_z = self.ox.p - self.launch_p[0], self.oz.p - self.launch_p[1]
        el = t - self.launch_t0
        # The drone may still sink after its take-off: count the way from the farthest point, not from the first one
        self.launch_p = (min(self.launch_p[0], self.ox.p) if dx > 0 else max(self.launch_p[0], self.ox.p),
                         max(self.launch_p[1], self.oz.p) if dz < 0 else min(self.launch_p[1], self.oz.p))
        if abs(dx) >= 0.5:
            v, moved = self.ox.vel * math.copysign(1.0, dx), moved_x * math.copysign(1.0, dx)
        else:
            v, moved = self.oz.vel * math.copysign(1.0, dz), moved_z * math.copysign(1.0, dz)
            if el < 0.6:  # residual climb of the take-off itself must not count as a reaction to rc
                self.launch_p = (self.launch_p[0], self.oz.p)
                moved = 0.0
        self.moved = (v > self.WAKE_SPEED and moved > 0.8 and el > 0.12) or moved > self.WAKE_MOVE
        if self.moved or el > self.launch_timeout_s:
            axis = 0 if abs(dx) >= 0.5 else 1
            check = self.moved and self.false_starts < 3
            self._start = (axis, math.copysign(1.0, (dx, dz)[axis]), self.pos[axis], 0) if check else None
            self._wake_up(t, wx, wz, v, axis == 0)
            return self._track(1.0 / 30.0)
        h = self.h(self.oz.p)
        return TrackCommand(self.mx.to_rc(wx, h, self.blend[0]), self.mz.to_rc(wz, h, self.blend[1]), "launch",
                            (float(self.ref.r[0, 0]), float(self.ref.r[0, 1])))

    def _false_start(self, t: float, p_cm: Vec2) -> bool:
        """The "answer" was only a drift of the hover, the firmware did not listen yet: since then just the model has moved."""
        axis, sign, p0, n = self._start
        model = sign * (self.ex, self.ez)[axis].free.p
        if model < self.START_CHECKS[n]:
            if t - self.t_awake > 1.5:
                self._start = None
            return False
        self._start = (axis, sign, p0, n + 1) if n + 1 < len(self.START_CHECKS) else None
        return sign * (float(p_cm[axis]) - p0) < self.START_SHARE * model

    def _launch_again(self, t: float, p_cm: Vec2) -> None:
        """Back to the launch command, and forget what the estimators learned from a drone that did not listen."""
        self.false_starts += 1
        self.awake = self.moved = False
        self.t_awake = None
        self.stage = "launch"
        self.mx.gain, self.mz.gain = self.g0
        self.ix = self.iz = 0.0
        self.offset = (0.0, 0.0)
        for obs, p in ((self.ox, p_cm[0]), (self.oz, p_cm[1])):
            obs.cmds.clear()
            obs.reset(t, p)
        self._fast.clear()
        self._slips.clear()
        self.launch_p = self.pos
        self._plan_entry()

    def _wake_up(self, t: float, wx: float, wz: float, v_now: float, x_dominant: bool) -> None:
        """Motion detected: initialise the observer with the step response of the launch command and start the clock."""
        m, w = (self.mx, wx) if x_dominant else (self.mz, wz)
        v = a = 0.0
        elapsed = 0.0
        while abs(v) < max(1.0, abs(v_now)) and elapsed < 1.2:
            a += _H * (m.wn**2 * (w - v) - 2 * m.zeta * m.wn * a)
            v += _H * a
            elapsed += _H
        for obs, wq in ((self.ox, wx), (self.oz, wz)):
            mm = obs.m
            v = a = 0.0
            for _ in range(int(elapsed / _H)):
                a += _H * (mm.wn**2 * (wq - v) - 2 * mm.zeta * mm.wn * a)
                v += _H * a
            d = max(-6.0, min(6.0, obs.vel - v))
            obs.reset(obs.t, obs.p, v, a, d)
            times = [c[0] for c in obs.cmds]
            obs.cmds.clear()
            for tc in times:
                obs.push_command(tc, wq)
        self.awake = True
        self.t_awake = t
        for est, obs in ((self.ex, self.ox), (self.ez, self.oz)):  # the model run starts from the same state
            est.reset(t)
            est.free.reset(t, 0.0, obs.v, obs.a)
            est.free.cmds.extend(obs.cmds)
        self._plan_entry()
        # Start the clock where the plan is as fast as the drone is now. Look at the first piece only: a drone that still climbs
        # faster than the whole plan was put where the plan is fastest, near the end of the lap (flight 215330 landed after 1/4 lap)
        speed = np.hypot(self.ref.dr[:, 0], self.ref.dr[:, 1])[self.ref.s <= self.RUN_UP]
        top = float(speed.max())
        i = int(np.argmax(speed >= (abs(v_now) if abs(v_now) < top else 0.97 * top)))
        self.th = i * self.ref.DT
        off = (self.ox.p - float(self.ref.r[i, 0]), self.oz.p - float(self.ref.r[i, 1]))
        self.offset = off
        self.offset_t0 = self.th
        self.offset_T = max(0.9, 1.875 * max(abs(off[1]), 0.6 * abs(off[0])) / max(5.0, self.merge_speed))
        self.stage = "merge"
        self.ix = self.iz = 0.0

    def _blend(self, th: float) -> Tuple[float, float, float, float]:
        """Quintic 1 -> 0 (and its derivatives) that fades out the entry offset."""
        T = self.offset_T
        x = (th - self.offset_t0) / T
        if x >= 1.0 or (self.offset[0] == 0.0 and self.offset[1] == 0.0):
            return 0.0, 0.0, 0.0, 0.0
        x = max(0.0, x)
        x2, x3 = x * x, x * x * x
        return (
            1.0 - x3 * (10.0 - 15.0 * x + 6.0 * x2),
            -30.0 * x2 * (1.0 - 2.0 * x + x2) / T,
            -60.0 * x * (1.0 - 3.0 * x + 2.0 * x2) / T**2,
            -60.0 * (1.0 - 6.0 * x + 6.0 * x2) / T**3,
        )

    # -- control laws ----------------------------------------------------------------------------------------------------
    def _axis(self, m: AxisModel, g: LoopGains, obs: AxisObserver, axis: int, integ: float, dt: float,
              ref: Tuple[float, float, float, float]) -> Tuple[float, float]:
        """2-DOF law for one axis: inverse-model feedforward + PID on the error predicted `delay_s` ahead."""
        r, dr, ddr, dddr = ref
        p, v, a, d = obs.lookahead(m.delay_s + self.extra_delay) if self.predictor else (obs.p, obs.v, obs.a, obs.d)
        e = r - p
        w_ff = self.feedforward * (dr + 2.0 * m.zeta / m.wn * ddr + dddr / (m.wn * m.wn))
        q = self.soft_gain if self.soft else 1.0
        integ = max(-self.int_limit, min(self.int_limit, integ + q * g.ki * self.g0[axis] * e * dt))
        w_p, w_d, w_w = q * self.g0[axis] * g.kp * e, q * self.g0[axis] * (g.kd * (dr - v - d) + g.ka * (ddr - a)), -g.kw * d
        w_fb = max(-self.fb_limit, min(self.fb_limit, w_p + w_d + integ + w_w))
        key = "xz"[axis]
        self.dbg.update({key + "_e": e, key + "_ff": w_ff, key + "_fb": w_fb, key + "_p": w_p, key + "_i": integ, key + "_d": w_d,
                         key + "_dist": w_w, key + "_pred": p, key + "_ref": r, key + "_vref": dr, key + "_est": obs.p, key + "_vest": v + d})
        return w_ff + w_fb, integ

    def _reference(self, th: float, axis: int) -> Tuple[float, float, float, float]:
        r = self.ref
        b = self._blend(th)
        o = self.offset[axis]
        return (r.at(th, r.r, axis) + o * b[0], r.at(th, r.dr, axis) + o * b[1],
                r.at(th, r.ddr, axis) + o * b[2], r.at(th, r.dddr, axis) + o * b[3])

    def _cover_start(self, u: float) -> None:
        """The drone joins the line u cm after the start of the lap: finish one lap after that place, plus the overshoot."""
        latest = min(self.cover_max_cm, 0.5 * self.geo.length)
        if self.geo0.distance(self.pos) > self.cover_tol_cm and u < latest:
            return
        self.extra_cm = min(max(u, 0.0), latest) + self.overshoot_cm
        if self.extra_cm > 0.0:  # only the end changes; up to there the new reference is the same function of the clock
            self.geo = self.geo.extended(self.extra_cm)
            self.ref = self._build_ref(0.0, self._entry_from)

    def _track(self, dt: float) -> TrackCommand:
        ref = self.ref
        b = self._blend(self.th)[0]
        th_p = ref.project((self.ox.p - self.offset[0] * b, self.oz.p - self.offset[1] * b), self.th)
        fastest = self.soft_clock if self.soft else 1.6
        if self.sink_rate()[1] > self.fall_limit:  # falling: the reference must not run down the line together with the drone
            fastest = min(fastest, self.fall_clock)
        rate = max(0.0, min(fastest, 1.0 + self.clock_gain * (th_p - self.th)))
        self.th = min(self.th + rate * dt, (ref.n - 2) * ref.DT)
        late = self.extra_delay
        ahead = (self.mx.delay_s + late, self.mz.delay_s + late) if self.predictor else (0.0, 0.0)
        wx, self.ix = self._axis(self.mx, self.gx, self.ox, 0, self.ix, dt, self._reference(self.th + ahead[0], 0))
        wz, self.iz = self._axis(self.mz, self.gz, self.oz, 1, self.iz, dt, self._reference(self.th + ahead[1], 1))
        h = self.h(self.oz.p)
        th_n = ref.project(self.pos, self.th)
        s = ref.s_at(th_n)
        if self.stage == "track" and not self.soft:
            far = math.hypot(self.ox.p - ref.at(th_n, ref.r, 0), self.oz.p - ref.at(th_n, ref.r, 1)) > self.soft_error_cm
            self._far_s = self._far_s + dt if far else 0.0
            self.soft = self._far_s >= self.soft_after_s
        if self.stage == "merge" and b < 0.06 and s >= ref.approach_len:
            self.stage = "track"
        end = self.geo.pts[-1]
        finished = s >= ref.length - self.finish_margin_cm and (
            math.hypot(self.ox.p - end[0], self.oz.p - end[1]) <= self.finish_tol_cm or self.th >= ref.t_end + 0.8
        )
        self.dbg["lap"] = max(0.0, (s - ref.approach_len) / self.geo.length)   # above 1: flying the beginning again
        if self.extra_cm is None and self.cover_max_cm > 0.0 and s >= ref.approach_len:
            self._cover_start(s - ref.approach_len)
        tgt = (ref.at(self.th, ref.r, 0) + self.offset[0] * b, ref.at(self.th, ref.r, 1) + self.offset[1] * b)
        return TrackCommand(self.mx.to_rc(wx, h, self.blend[0]), self.mz.to_rc(wz, h, self.blend[1]), self.stage, tgt, finished)

    def unresponsive_s(self, t: float) -> float:
        """Seconds since the launch time-out during which the tracked object has not moved: wrong object or no radio link."""
        return 0.0 if self.moved or self.t_awake is None else t - self.t_awake

    def step(self, t: float, dt: float) -> TrackCommand:
        if self.stage == "idle":
            self.begin(t)
        return self._launch(t) if self.stage == "launch" else self._track(dt)

    def wake_here(self) -> None:
        """The drone obeys rc from now on (used when no line is followed): start the response estimators at this state."""
        self.awake, self.t_awake = True, self.t
        self.launch_p = self.pos
        for est, obs in ((self.ex, self.ox), (self.ez, self.oz)):
            est.reset(self.t)
            est.free.reset(self.t, 0.0, obs.v, obs.a)
            est.free.cmds.extend(obs.cmds)

    def goto_point(self, target_cm: Vec2, wake: bool = True) -> Vec2:
        """Delay-compensated point tracking within the speed limits (laser guidance, landing alignment, step test)."""
        if wake and not self.awake:
            self.wake_here()
        out = []
        q = self.soft_gain if self.soft else 1.0
        for axis, (m, g, obs) in enumerate(((self.mx, self.point_x, self.ox), (self.mz, self.point_z, self.oz))):
            p, v, a, d = obs.lookahead(m.delay_s + self.extra_delay)
            e = target_cm[axis] - p
            v_max = self.lim.vx if axis == 0 else (self.lim.vz_down * self.point_descent if e > 0.0 else self.lim.vz_up)
            v_des = max(-v_max, min(v_max, q * g["k"] * e))
            w = v_des + q * g["damping"] * (v_des - v - d) - q * g["ka"] * a - g["kw"] * d
            self.dbg["xz"[axis] + "_e"] = e
            out.append(m.to_rc(w, self.h(self.oz.p), self.blend[axis]))
        return out[0], out[1]
