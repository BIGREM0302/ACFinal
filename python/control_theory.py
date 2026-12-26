"""Control theory for the report: transfer functions, stability margins, closed-loop poles and time-domain specifications.

Identified plant of one axis (command w = wanted velocity [cm/s], output = position [cm]):

    G(s) = 1/s * wn^2 / (s^2 + 2 zeta wn s + wn^2) * exp(-T s) * (sample and hold of the 30 Hz camera)

The program inverts the static gain K and the dead zone, so the loop gain of a classical PID is
    L(s) = Kp' (1 + Ki/(Kp s) + Kd/Kp s) G(s),   Kp' = K Kp   (Kp in RC/cm)
The controller of the program works on a predicted error; its loop transfer function is measured on the running control law.
"""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import replace
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from path_controller import AxisModel, AxisObserver, PredictivePathController

DT = 1.0 / 30.0  # control period = camera period [s]
SPEC_NAMES = ("t_d_s", "t_r_s", "t_p_s", "t_s_s", "M_p_pct", "e_ss_cm")


# -- frequency domain ----------------------------------------------------------------------------------------------------
def plant(m: AxisModel, w: np.ndarray) -> np.ndarray:
    s = 1j * np.asarray(w, float)
    hold = (1.0 - np.exp(-s * DT)) / (s * DT)
    return m.wn**2 / (s**2 + 2.0 * m.zeta * m.wn * s + m.wn**2) / s * np.exp(-s * m.delay_s) * hold


def pid_loop(m: AxisModel, kp: float, ki: float, kd: float, w: np.ndarray) -> np.ndarray:
    """Classical PID, gains in RC units (RC/cm, RC/(cm s), RC/(cm/s))."""
    s = 1j * np.asarray(w, float)
    return m.gain * (kp + ki / s + kd * s) * plant(m, w)


def controller(cfg: Dict[str, Any], models: Dict[str, AxisModel], gains: Dict[str, Dict[str, float]], linear: bool) -> PredictivePathController:
    """The controller of the program for these models and gains; linear=True leaves out dead zone, height effect and limits."""
    p = copy.deepcopy(cfg["controller"]["predictive"])
    p["x"], p["z"] = dict(gains["x"]), dict(gains["z"])
    m = [replace(models[a], deadzone_rc=0.0, height_slope=0.0) if linear else replace(models[a]) for a in ("x", "z")]
    pc = PredictivePathController(np.array([[0.0, -135.0], [50.0, -135.0], [100.0, -135.0]]), False, *m, p)
    if linear:
        pc.int_limit = pc.fb_limit = 1e9
    return pc


def program_loop(cfg: Dict[str, Any], models: Dict[str, AxisModel], gains: Dict[str, Dict[str, float]], axis: str,
                 n: int = 900, periods: int = 2, flown: Optional[Dict[str, AxisModel]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """L(jw) of the control law of the program: a multi-sine is added to the plant input of the simulated closed loop.

    flown: models of the drone that is really in the air, when it is not the one the controller was set up for."""
    pc = controller(cfg, models, gains, True)
    m, obs, g, i = (pc.mx, pc.ox, pc.gx, 0) if axis == "x" else (pc.mz, pc.oz, pc.gz, 1)
    obs.cmds.clear()
    obs.reset(0.0, 0.0)
    real = AxisObserver(replace(flown[axis], deadzone_rc=0.0, height_slope=0.0) if flown else m, 1.0, 1.0)
    bins = np.unique(np.round(np.geomspace(1, 0.4 * n, 50)).astype(int))
    phase = np.random.default_rng(0).uniform(0.0, 2.0 * np.pi, len(bins))
    probe = np.cos(2.0 * np.pi * np.outer(np.arange(n), bins) / n + phase).sum(1)
    ctrl, inp, integ = [], [], 0.0
    for k in range(n * periods):
        t = k * DT
        if k:
            obs.predict_to(t)
            real.predict_to(t)
            obs.correct(real.p)
        w, integ = pc._axis(m, g, obs, i, integ, DT, (0.0, 0.0, 0.0, 0.0))
        obs.push_command(t, w)
        real.push_command(t, w + probe[k % n])
        ctrl.append(w)
        inp.append(w + probe[k % n])
    f = lambda q: np.fft.rfft(q[-n:])[bins]
    return 2.0 * np.pi * bins / (n * DT), -f(ctrl) / f(inp)


def margins(w: np.ndarray, l: np.ndarray) -> Dict[str, Any]:
    """Crossover, phase / gain / delay margin and peak sensitivity Ms; f, mag [dB], ph [deg] are for plotting."""
    f = np.geomspace(w[0], w[-1], 3000)
    mag = np.interp(np.log(f), np.log(w), 20.0 * np.log10(np.abs(l)))
    ph = np.degrees(np.interp(np.log(f), np.log(w), np.unwrap(np.angle(l))))
    ph -= 360.0 * np.ceil((ph[np.argmin(np.abs(f - 1.0))] - 90.0) / 360.0)
    nan = float("nan")
    out = dict(f=f, mag=mag, ph=ph, wc=nan, pm=nan, wp=nan, gm=nan, delay=nan, ms=float(1.0 / np.abs(1.0 + l).min()))
    c = np.where((mag[:-1] > 0.0) & (mag[1:] <= 0.0))[0]
    p = np.where((ph[:-1] > -180.0) & (ph[1:] <= -180.0))[0]
    if len(c):
        c = c[-1]
        out.update(wc=float(f[c]), pm=float(180.0 + ph[c]), delay=float(1e3 * np.radians(180.0 + ph[c]) / f[c]))
        if len(p):
            p = p[np.argmin(np.abs(np.log(f[p] / f[c])))]
            out.update(wp=float(f[p]), gm=float(-mag[p]))
    return out


# -- poles ---------------------------------------------------------------------------------------------------------------
def closed_loop_poles(m: AxisModel, kp: float, ki: float, kd: float, delay: Optional[float] = None) -> np.ndarray:
    """Poles of the closed loop; the delay (default: total delay + half a sample) enters as a 2nd-order Pade approximation."""
    d = m.delay_s + 0.5 * DT if delay is None else delay
    g = m.gain * m.wn**2
    den = np.array([1.0, 2.0 * m.zeta * m.wn, m.wn**2, 0.0])
    num = g * np.array([kd, kp])
    if ki:
        den, num = np.r_[den, 0.0], g * np.array([kd, kp, ki])
    if d > 0:
        num, den = np.polymul(num, [d * d / 12.0, -d / 2.0, 1.0]), np.polymul(den, [d * d / 12.0, d / 2.0, 1.0])
    return np.roots(np.polyadd(den, num))


def critical_gain(m: AxisModel, ki_ratio: float = 0.0, kd_ratio: float = 0.0) -> float:
    """Largest Kp [RC/cm] of a stable classical loop (Ki/Kp and Kd/Kp kept)."""
    lo, hi = 0.0, 40.0
    for _ in range(40):
        k = 0.5 * (lo + hi)
        lo, hi = (k, hi) if closed_loop_poles(m, k, k * ki_ratio, k * kd_ratio).real.max() < 0 else (lo, k)
    return lo


def program_matrix(cfg: Dict[str, Any], models: Dict[str, AxisModel], gains: Dict[str, Dict[str, float]], axis: str,
                   k: float = 1.0, past: int = 8) -> np.ndarray:
    """One control period of the running program as a matrix: drone (position, speed, acceleration), observer (4), integral, the
    last commands. Every column is one step of the program's own code. k = thrust of the drone / thrust of the model."""
    pc = controller(cfg, models, gains, True)
    m, obs, g, i = (pc.mx, pc.ox, pc.gx, 0) if axis == "x" else (pc.mz, pc.oz, pc.gz, 1)
    real = AxisObserver(m, 1.0, 1.0)
    out = np.zeros((8 + past, 8 + past))
    for c, x in enumerate(np.eye(8 + past)):
        real.reset(-DT, *x[:3])
        obs.reset(-DT, *x[3:7])
        real.cmds, obs.cmds = (deque((-(j + 1) * DT, f * x[8 + j]) for j in reversed(range(past))) for f in (k, 1.0))
        real.predict_to(0.0)
        obs.predict_to(0.0)
        obs.correct(real.p)
        w, integ = pc._axis(m, g, obs, i, float(x[7]), DT, (0.0, 0.0, 0.0, 0.0))
        out[:, c] = np.r_[real.p, real.v, real.a, obs.p, obs.v, obs.a, obs.d, integ, w, x[8:-1]]
    return out


def program_poles(cfg: Dict[str, Any], models: Dict[str, AxisModel], gains: Dict[str, Dict[str, float]], axis: str, ks: Any) -> List[np.ndarray]:
    """Closed-loop poles [1/s] of the running program (observer and prediction included) for every thrust factor in ks."""
    a0 = program_matrix(cfg, models, gains, axis, 0.0)
    a1 = program_matrix(cfg, models, gains, axis, 1.0) - a0          # the loop gain enters linearly
    out = []
    for k in np.atleast_1d(ks):
        z = np.linalg.eigvals(a0 + k * a1).astype(complex)
        out.append(np.log(z[np.abs(z) > 1e-4]) / DT)
    return out


def program_response(cfg: Dict[str, Any], models: Dict[str, AxisModel], gains: Dict[str, Dict[str, float]], axis: str, w: np.ndarray) -> np.ndarray:
    """L(jw) of the running program from its state matrix: 1 + L(z) = det(zI - A closed) / det(zI - A open). Same as program_loop, for any w."""
    a0, a1 = (program_matrix(cfg, models, gains, axis, k) for k in (0.0, 1.0))
    z = np.exp(1j * np.asarray(w, float) * DT)[:, None, None] * np.eye(len(a0))
    return np.linalg.det(z - a1) / np.linalg.det(z - a0) - 1.0


def turns(l: np.ndarray, integrators: int) -> float:
    """Nyquist: clockwise turns of L(jw) around -1 for the whole contour, w from almost 0 to very large values. The poles in the
    origin are passed on the right side, which closes the curve with `integrators` half circles at infinity."""
    a = np.unwrap(np.angle(1.0 + l))
    end = 2.0 * np.pi * np.round(a[-1] / (2.0 * np.pi))
    return float(integrators / 2.0 - (end - a[0]) / np.pi)


# -- time domain ---------------------------------------------------------------------------------------------------------
def simulate_step(cfg: Dict[str, Any], models: Dict[str, AxisModel], gains: Dict[str, Dict[str, float]], axis: str, step: float, t_end: float,
                  test: Optional[Dict[str, Any]] = None, drift: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Step on the identified model with dead zone, limits and integer rc: the program's controller or a classical test PID."""
    pc = controller(cfg, models, gains, False)
    m, obs, g, i = (pc.mx, pc.ox, pc.gx, 0) if axis == "x" else (pc.mz, pc.oz, pc.gz, 1)
    obs.cmds.clear()
    obs.reset(0.0, 0.0)
    real, lim = AxisObserver(m, 1.0, 1.0), cfg["controller"]["predictive"]["rc_limits"]
    hi, lo = (lim["max_x"], lim["max_x"]) if axis == "x" else (lim["max_z_down"], lim["max_z_up"])
    integ, pos, ts, xs, loop = 0.0, 0.0, [], [], TestLoop()
    for k in range(int(round(t_end / DT)) + 1):
        t = k * DT
        if k:
            obs.predict_to(t)
            real.predict_to(t)
            pos = real.p + drift * t
            obs.correct(pos)
        ts.append(t)
        xs.append(pos)
        if test is None:
            w, integ = pc._axis(m, g, obs, i, integ, DT, (step, 0.0, 0.0, 0.0))
            blend = pc.blend[i]
        else:
            u, w, integ = loop(pc, m, obs, i, test, step, integ, step, DT, t, 0.0)
        rc = max(-lo, min(hi, round(u if test is not None else m.to_rc(w, 0.0, blend))))
        for o in (obs, real):
            o.push_command(t, m.to_w(rc, 0.0))
    return np.array(ts), np.array(xs)


def test_law(pc: PredictivePathController, m: AxisModel, obs: AxisObserver, i: int, test: Dict[str, Any], goal: float, integ: float,
             step: float, dt: float = DT) -> Tuple[float, float]:
    """Classical P / PD / PID of the step-response flight (also used by experiments.py): returns (velocity command, integral)."""
    p, v, _, d = obs.lookahead(m.delay_s + pc.extra_delay) if test.get("pred") else (obs.p, obs.v, obs.a, obs.d)
    e, g = goal - p, pc.g0[i]
    if abs(e) < 0.6 * abs(step):  # no wind-up during the jump itself
        integ = max(-12.0, min(12.0, integ + g * float(test["ki"]) * e * dt))
    w_p, w_d, lim = g * float(test["kp"]) * e, -g * float(test["kd"]) * (v + d), 65.0 if i == 0 else 45.0
    a = "xz"[i]
    pc.dbg.update({f"{a}_e": e, f"{a}_ref": goal, f"{a}_p": w_p, f"{a}_i": integ, f"{a}_d": w_d, f"{a}_ff": 0.0, f"{a}_fb": w_p + w_d + integ,
                   f"{a}_est": obs.p, f"{a}_vest": v + d, f"{a}_pred": p, f"{a}_dist": 0.0})
    return max(-lim, min(lim, w_p + w_d + integ)), integ


class _Ahead:
    """The observer for a loop with an added delay: it also looks through the commands that have not left yet."""

    def __init__(self, obs: AxisObserver, wait: Deque[Tuple[float, float]], lag: float):
        self.obs, self.wait, self.lag = obs, wait, lag
        self.p, self.v, self.a, self.d = obs.p, obs.v, obs.a, obs.d

    def lookahead(self, tau: float) -> Tuple[float, float, float, float]:
        sent = self.obs.cmds
        self.obs.cmds = deque([*sent, *self.wait])
        try:
            return self.obs.lookahead(tau + self.lag)
        finally:
            self.obs.cmds = sent


class TestLoop:
    """test_law and the way to the stick. Two report experiments change something here, without them it is the plain step test:
    `lag_ms` holds the velocity command back (A8), `dz: false` leaves out the inverse of the dead zone (A9)."""

    def __init__(self) -> None:
        self.wait: Deque[Tuple[float, float]] = deque()      # (time at which it leaves, velocity command)
        self.now = 0.0

    def __call__(self, pc: PredictivePathController, m: AxisModel, obs: AxisObserver, i: int, test: Dict[str, Any], goal: float, integ: float,
                 step: float, dt: float, t: float, h: float) -> Tuple[float, float, float]:
        """-> (stick, velocity command that leaves now, integral)"""
        lag = 0.001 * float(test.get("lag_ms", 0.0))
        w, integ = test_law(pc, m, _Ahead(obs, self.wait, lag) if lag else obs, i, test, goal, integ, step, dt)
        if lag:
            self.wait.append((t + lag, w))
            while self.wait and self.wait[0][0] <= t + 1e-6:
                self.now = self.wait.popleft()[1]
            w = self.now
        return m.to_rc(w, h, 2.0) if test.get("dz", True) else w / m.k(h), w, integ


def step_specs(t: np.ndarray, y: np.ndarray, step: float, band: float = 0.05, tail_s: float = 0.8) -> Dict[str, float]:
    """Time-domain specifications relative to the wanted value: y starts near 0 and should end at `step`.

    t_d 50 %, t_r 10-90 %, t_p / M_p highest point above the target, t_s last time outside +-band, e_ss mean error at the end.
    A specification that is not reached within the record is NaN.
    """
    nan = float("nan")
    q = dict.fromkeys(SPEC_NAMES, nan)
    c = np.asarray(y, float) / step
    ok = np.isfinite(c)
    t, c = np.asarray(t, float)[ok], c[ok]
    if len(c) < 5:
        return q

    def cross(f: float) -> float:
        k = np.where(c >= f)[0]
        if not len(k):
            return nan
        k = k[0]
        return float(t[0]) if k == 0 else float(np.interp(f, [c[k - 1], c[k]], [t[k - 1], t[k]]))

    q["t_d_s"], q["t_r_s"] = cross(0.5) - t[0], cross(0.9) - cross(0.1)
    top = int(np.argmax(c))
    q["M_p_pct"] = 100.0 * max(0.0, float(c[top]) - 1.0)
    if q["M_p_pct"] > 1.0:
        q["t_p_s"] = float(t[top] - t[0])
    out = np.where(np.abs(c - 1.0) > band)[0]
    if not len(out):
        q["t_s_s"] = 0.0
    elif out[-1] < len(c) - 3:
        q["t_s_s"] = float(t[out[-1] + 1] - t[0])
    q["e_ss_cm"] = float(np.mean((1.0 - c[t >= t[-1] - tail_s]) * step))
    return q
