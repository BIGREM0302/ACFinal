"""Digital twin of the real Tello, identified from the 2026-12-22 R422 flights.

Used by  - main.py --dry-run (real-time simulator driver `TwinTelloDriver`)
         - twin_benchmark.py (faster-than-real-time Monte-Carlo evaluation of the complete MissionManager)

Identified structure (image cm, +x right, +z down; 7 complete flights, velocity residual 3.1 cm/s in X, 2.1 cm/s in Z):
  X: v'' + 2*0.89*2.54*v' + 2.54^2*v = 2.54^2 * LPF(49 ms){ K(y)*dz(a(t-83 ms), 3.7 RC) },  K = 1.85*(1 + 0.41*h)
  Z: v'' + 2*0.67*4.03*v' + 4.03^2*v = 4.03^2 * 0.98*dz(c(t-52 ms), 8.9 RC)
where dz() is a dead zone and h = -1/0/+1 at 60/135/210 cm above the floor. The remaining velocity error behaves like a
slow random draft (correlation time ~0.5 s) and is injected as such.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class TwinParams:
    # Roll axis (X)
    kx: float = 1.85
    kx_slope: float = 0.41
    dbx: float = 3.7
    wx: float = 2.54
    zx: float = 0.89
    taux: float = 0.083
    t1x: float = 0.049
    bx: float = 1.4
    # Throttle axis (Z, + = down)
    kz: float = 0.98
    dbz: float = 8.9
    wz: float = 4.03
    zz: float = 0.67
    tauz: float = 0.052
    bz: float = -0.6
    # Pitch axis (+ = toward the wall)
    ky: float = 1.6
    dby: float = 3.7
    by: float = 0.0
    shadow_range: float = 34.0  # the shadow on the wall is visible up to this offset below the drone [cm]
    yaw: float = 0.0      # heading error [rad]: sideways motion then also changes the distance from the wall
    # Slow velocity disturbance: std [cm/s] and correlation time [s]
    dvx: float = 3.1
    tcx: float = 0.55
    dvz: float = 2.0
    tcz: float = 0.45
    dvy: float = 3.0
    tcy: float = 0.8
    # Vision: white noise and slow centroid wander [cm]
    nx: float = 0.20
    nz: float = 0.13
    ox: float = 0.5
    oz: float = 0.35
    ow: float = 0.05      # slow relative error of the apparent width (yaw, blur, tape overlap)
    # Take-off: hover point relative to START, and the random time at which the firmware starts to obey rc
    lift_s: float = 0.85
    t_wake: float = 2.9
    hover_dx: float = 3.0
    hover_dy: float = -18.0
    z_soft_s: float = 1.2
    hover_top: float = 0.0       # > 0: take-off as measured on 2026-12-25: up to this height [cm], then slowly down ...
    hover_end: float = 78.0      # ... to this one
    hover_tau: float = 1.6
    # Geometry
    roll_wait_s: float = 0.0     # after the take-off the drone answers to the left / right command later than to up / down
    push_x: float = 0.0          # speed toward the board per cm/s to the right and upward (2026-12-25)
    push_up: float = 0.0
    depth_lag_s: float = 0.0     # > 0: pitch axis as measured in the videos of 55 laps (first-order lag, delay, pull of the board)
    depth_delay_s: float = 0.45
    corner_kick: float = 0.0     # push to the board in the first second of the way to the right along the floor [cm/s]
    suction: float = 0.0         # pull of the board [cm/s] x (65 / gap - 1)
    wall_gap: float = 50.0
    cam_dist: float = 450.0
    body_w: float = 17.0
    # Link imperfections and gain nonlinearity
    pkt_loss: float = 0.0
    net_jitter: float = 0.0
    k_curve: float = 0.0
    # Injected fall: false vertical-speed bias like the ones seen in 161000 / 164456 / 164612 (~90 cm/s)
    slip_t: float = -1.0
    slip_dv: float = 90.0
    slip_ramp: float = 0.8
    slip_hold: float = 0.8
    slip_decay: float = 0.5


def random_params(rng: np.random.Generator, level: float = 1.0, base: TwinParams = TwinParams()) -> TwinParams:
    """Flight-to-flight spread seen in the logs (level = 1); larger levels are used as a robustness stress test.

    The roll gain varies most: x0.75 ... x1.6 over 13 real flights (partly because a drone closer to the camera seems to
    move faster), the throttle gain only x0.8 ... x1.14.
    """

    def n(s: float) -> float:
        return float(np.clip(rng.normal(0.0, 1.0), -2.0, 2.0)) * s * level

    return replace(
        base,
        kx=base.kx * math.exp(n(0.19) + 0.05 * level), kx_slope=base.kx_slope + n(0.08), dbx=max(0.5, base.dbx + n(1.0)),
        wx=base.wx * (1 + n(0.10)), zx=base.zx * (1 + n(0.07)), taux=max(0.02, base.taux + n(0.018)), bx=base.bx + n(0.8),
        kz=base.kz * (1 + n(0.07)), dbz=base.dbz + n(1.0), wz=base.wz * (1 + n(0.10)), zz=base.zz * (1 + n(0.10)),
        tauz=max(0.01, base.tauz + n(0.015)), bz=base.bz + n(0.6), ky=base.ky * (1 + n(0.15)), by=n(2.0),
        t_wake=float(np.clip(rng.normal(2.9, 0.5), 2.25, 4.1)), hover_dx=float(rng.uniform(-3, 11)),
        hover_dy=float(rng.uniform(-28, -8)), wall_gap=float(rng.uniform(35, 90)), pkt_loss=0.03 * level,
        net_jitter=0.012 * level, k_curve=float(rng.uniform(-0.25, 0.25)) * level,
        yaw=math.radians(n(5.0)), shadow_range=float(rng.uniform(26.0, 40.0)),
    )


def board_params(rng: np.random.Generator, drone: int = 1, level: float = 1.0) -> TwinParams:
    """Both drones as flown on 2026-12-25 in real centimetres, with the spread between the flights (level = 1)."""

    def n(s: float) -> float:
        return float(np.clip(rng.normal(0.0, 1.0), -2.0, 2.0)) * s * level

    d1 = drone == 1
    weak = rng.random() < 0.15 * min(1.0, level)  # weak take-off: 2 of 12 flights only got 50 cm high and sank again
    return TwinParams(
        kx=(1.86 if d1 else 1.90) * math.exp(n(0.09)), kx_slope=(0.29 if d1 else 0.34) + n(0.06), dbx=max(1.0, (4.5 if d1 else 5.0) + n(0.9)),
        wx=(2.90 if d1 else 3.05) * (1 + n(0.08)), zx=(0.91 if d1 else 1.04) * (1 + n(0.08)), taux=max(0.03, 0.091 + n(0.018)),
        bx=(1.3 if d1 else -0.8) + n(2.2), kz=0.945 * (1 + n(0.06)), dbz=11.0 + n(1.3), wz=(5.2 if d1 else 4.7) * (1 + n(0.10)),
        zz=(0.98 if d1 else 0.71) * (1 + n(0.10)), tauz=max(0.01, (0.040 if d1 else 0.052) + n(0.012)), bz=-0.3 + n(0.8),
        ky=(1.27 if d1 else 1.15) * (1 + n(0.15)), by=6.5 + n(2.0), yaw=math.radians(n(4.0)), dvy=4.0, tcy=1.0,
        t_wake=float(np.clip(rng.normal(3.3, 0.45), 2.6, 4.4)), hover_dx=float(rng.uniform(-6, 6)) * level,
        hover_top=float(rng.uniform(48, 58)) if weak else float(rng.uniform(90, 108)), hover_end=float(rng.uniform(18, 30)) if weak else float(rng.uniform(72, 84)),
        hover_tau=0.7 if weak else 1.6, push_x=0.11 + n(0.05), push_up=0.09 + n(0.04), wall_gap=65.0 + n(4.0), cam_dist=430.0, body_w=17.5,
        pkt_loss=0.02 * level, net_jitter=0.008 * level, k_curve=float(rng.uniform(-0.2, 0.2)) * level, shadow_range=float(rng.uniform(26.0, 40.0)),
    )


def _dead_zone(u: float, width: float) -> float:
    return math.copysign(max(0.0, abs(u) - width), u)


def _curved(w: float, k: float) -> float:
    """Gain that varies with speed: w*(1 + k*(|w|/40 - 0.6)), continued with a slope of 0.35 so that it always rises."""
    a = abs(w)
    if k < 0.0:
        a0 = 20.0 * (0.6 + 0.65 / -k)
        if a > a0:
            return math.copysign(a0 * (1.0 + k * (a0 / 40.0 - 0.6)) + 0.35 * (a - a0), w)
    return w * (1.0 + k * (a / 40.0 - 0.6))


def video_depth(p: TwinParams, rng: np.random.Generator, level: float = 1.0) -> TwinParams:
    """Forward / backward motion as in the videos of 2026-12-25 and 26. One flight in seven (just after a battery change)
    drifts to the camera instead of to the board. Delay from the flights of P2 at 17:08-17:17: they moved the pitch stick far enough."""

    def n(s: float) -> float:
        return float(np.clip(rng.normal(0.0, 1.0), -2.0, 2.0)) * s * level

    cold = rng.random() < 0.14 * min(1.0, level)
    top = float(np.clip(80.0 + n(13.0), 57.0, 110.0))                    # height at the hand-over, 35 flights
    wake = 2.40 + n(0.04) if rng.random() < 0.65 else float(rng.uniform(2.9, 3.9))    # obeys rc from here on, late when not warmed up
    return replace(p, t_wake=wake, roll_wait_s=0.25, z_soft_s=0.05, hover_top=max(60.5, top), hover_end=top, hover_tau=1.6, hover_dx=n(3.3), depth_lag_s=max(0.08, 0.18 + n(0.05)), depth_delay_s=0.68 + n(0.07), ky=1.7 * (1 + n(0.12)), dby=3.5 + n(0.8), suction=11.0 + n(3.0),
                   by=float(rng.uniform(-20.0, -5.0)) if cold else 5.0 + n(4.0), push_x=0.13 + n(0.06), push_up=-0.02 + n(0.05),
                   corner_kick=max(0.0, 10.0 + n(6.0)), dvy=6.0, tcy=1.2, yaw=math.radians(n(2.0)), wall_gap=66.0 + n(7.0))


class _VelocityLoop:
    """Second-order velocity response with an optional first-order input lag."""

    def __init__(self, wn: float, zeta: float, t1: float, h: float):
        self.w2, self.c1, self.h = wn * wn, 2.0 * zeta * wn, h
        self.k1 = 1.0 - math.exp(-h / t1) if t1 > 1e-3 else 1.0
        self.u = self.v = self.a = 0.0

    def step(self, u: float) -> float:
        self.u += (u - self.u) * self.k1
        self.a += self.h * (self.w2 * (self.u - self.v) - self.c1 * self.a)
        self.v += self.h * self.a
        return self.v


class TelloTwin:
    """Continuous plant with a time-stamped command queue. Time 0 = take-off command sent (SPACE pressed)."""

    H = 1.0 / 120.0
    TOUCH = 9.0  # wall distance of the drone centre when its guards touch the wall [cm]

    def __init__(self, p: TwinParams, start_xy_cm: Tuple[float, float], floor_y_cm: float, path_low_y_cm: float,
                 rng: np.random.Generator):
        self.p, self.rng, self.floor = p, rng, float(floor_y_cm)
        self.y_mid = float(path_low_y_cm) - 75.0
        self.t = 0.0
        self.x, self.y = start_xy_cm[0] + p.hover_dx, self.floor
        self.y_hover = min(self.floor - 20.0, start_xy_cm[1] + p.hover_dy)
        self.gap = p.wall_gap
        h = self.H
        self.lx, self.lz = _VelocityLoop(p.wx, p.zx, p.t1x, h), _VelocityLoop(p.wz, p.zz, 0.0, h)
        self.ly = _VelocityLoop(p.wx, p.zx, 0.0, h)
        self.cmds: List[Tuple[float, Tuple[int, int, int, int]]] = [(-10.0, (0, 0, 0, 0))]
        self._amp = [p.dvx * math.sqrt(2 * h / p.tcx), p.dvz * math.sqrt(2 * h / p.tcz), p.dvy * math.sqrt(2 * h / p.tcy),
                     p.ox * math.sqrt(4 * h), p.oz * math.sqrt(4 * h)]
        self._noise: List[List[float]] = []
        self.vy = 0.0
        self._t_low: Optional[float] = None
        self.dx, self.dz, self.dy = float(rng.normal(0, 0.5 * p.dvx)), 0.0, 0.0
        self.wx = self.wz = 0.0
        self.ww, self._t_meas = float(rng.normal(0.0, p.ow)), 0.0
        self.vx = self.vz = 0.0
        self.crashed = self.wall_hit = False
        self._shadow: Optional[float] = None
        self._t_shadow = 0.0

    def command(self, t: float, rc: Tuple[int, int, int, int]) -> None:
        p = self.p
        if p.pkt_loss and self.rng.random() < p.pkt_loss:
            return
        if p.net_jitter:
            t = max(self.cmds[-1][0] + 1e-4, t + abs(float(self.rng.normal(0.0, p.net_jitter))))
        self.cmds.append((t, tuple(rc)))

    def _active(self, t: float) -> Tuple[int, int, int, int]:
        i = len(self.cmds) - 1
        while self.cmds[i][0] > t:
            i -= 1
        return self.cmds[i][1]

    def _slip(self, t: float) -> float:
        p = self.p
        q = t - p.slip_t
        if p.slip_t < 0 or q < 0:
            return 0.0
        if q < p.slip_ramp:
            return p.slip_dv * q / p.slip_ramp
        q -= p.slip_ramp
        if q < p.slip_hold:
            return p.slip_dv
        q -= p.slip_hold
        return p.slip_dv * (1.0 - q / p.slip_decay) if q < p.slip_decay else 0.0

    def advance(self, t_end: float) -> None:
        p, h = self.p, self.H
        while self.t < t_end - 1e-9:
            t = self.t
            self.t += h
            if not self._noise:
                self._noise = self.rng.standard_normal((256, 5)).tolist()
            n, q = self._noise.pop(), self._amp
            self.dx += -self.dx * h / p.tcx + q[0] * n[0]
            self.dz += -self.dz * h / p.tcz + q[1] * n[1]
            self.dy += -self.dy * h / p.tcy + q[2] * n[2]
            self.wx += -self.wx * h * 2.0 + q[3] * n[3]
            self.wz += -self.wz * h * 2.0 + q[4] * n[4]
            if self.crashed or t < p.lift_s:
                continue
            if t < p.t_wake:  # take-off routine: climbs to its own hover height and ignores rc
                k = min(1.0, (t - p.lift_s) / 0.25)
                goal = self.y_hover
                if p.hover_top > 0.0:
                    top = p.lift_s + 1.35
                    goal = self.floor - (p.hover_end + (p.hover_top - p.hover_end) * math.exp(-max(0.0, t - top) / p.hover_tau))
                self.vz = -k * (self.y - goal) / 0.42
                self.vx = 0.5 * self.dx
                if p.depth_lag_s > 0.0:      # drifts forward or backward from the first moment
                    self.vy += h * (p.by - self.vy) / p.depth_lag_s
                    self.gap -= 0.6 * self.vy * h
                self.x += self.vx * h
                self.y += self.vz * h
                continue
            a = self._active(t - p.taux)[0] if t - p.taux >= p.t_wake + p.roll_wait_s else 0
            c = self._active(t - p.tauz)[2] if t - p.tauz >= p.t_wake else 0
            back = p.depth_delay_s if p.depth_lag_s > 0.0 else 0.12
            b = self._active(t - back)[1] if t - back >= p.t_wake else 0
            slip = self._slip(t)
            hgt = max(-1.6, min(1.6, (self.y_mid - self.y) / 75.0))
            w = p.kx * (1.0 + p.kx_slope * hgt) * _dead_zone(a, p.dbx) * (0.4 if slip > 0 else 1.0)
            if p.k_curve:
                w = _curved(w, p.k_curve)
            soft = min(1.0, 0.35 + 0.65 * (t - p.t_wake) / max(1e-3, p.z_soft_s))
            if p.hover_top > 0.0 and p.hover_top < 60.0 and t < p.t_wake + 1.2:  # weak take-off: the firmware still climbs by itself
                soft *= 0.7
            self.vx = self.lx.step(w + p.bx) + self.dx
            self.vz = self.lz.step(soft * p.kz * _dead_zone(-c, p.dbz) + p.bz + slip) + self.dz
            if p.depth_lag_s > 0.0:
                pull = min(38.0, p.suction * (65.0 / max(12.0, self.gap) - 1.0))
                if self.vx > 15.0 and self.floor - self.y < 85.0:
                    self._t_low = t if self._t_low is None else self._t_low
                    pull += p.corner_kick * math.exp(-max(0.0, t - self._t_low - 0.6) / 0.5)
                self.vy += h * (p.ky * _dead_zone(b, p.dby) + p.by + pull - self.vy) / p.depth_lag_s
                vy = self.vy + self.dy
            else:
                vy = self.ly.step(p.ky * _dead_zone(b, p.dby) + p.by) + self.dy
            self.x += (self.vx - p.yaw * vy) * h
            self.y += self.vz * h
            self.gap -= (vy + p.yaw * self.vx + p.push_x * self.vx - p.push_up * self.vz) * h
            if self.gap < self.TOUCH:
                self.gap, self.wall_hit = self.TOUCH, True
            if self.y >= self.floor - 4.0:
                self.crashed = True

    def apparent_width_cm(self) -> float:
        return self.p.body_w * self.p.cam_dist / (self.p.cam_dist - self.gap)

    def shadow_offset_cm(self) -> float:
        """How far the shadow on the wall lies below the drone (lamps on the ceiling; 0 = the drone touches the wall)."""
        return (self.gap - self.TOUCH) * (1.1 + 0.3 * max(-1.0, min(1.0, (self.y - self.y_mid) / 75.0)))

    def shadow_gap_cm(self) -> Optional[float]:
        """Same distance as the vision sensor reports it: averaged over 0.25 s, None once the shadow has faded (~35 cm)."""
        k = math.exp(-max(0.0, self.t - self._t_shadow) / 0.25)
        self._t_shadow = self.t
        s = self.shadow_offset_cm()
        self._shadow = s if self._shadow is None else self._shadow * k + s * (1.0 - k)
        out = self._shadow + float(self.rng.normal(0.0, 0.5))
        return max(0.0, out) if out < self.p.shadow_range else None

    def measure(self) -> Tuple[float, float, float]:
        """Noisy (x, y, apparent width) in wall cm at the current instant."""
        r, p = self.rng, self.p
        k = math.exp(-max(0.0, self.t - self._t_meas) / 1.5)
        self._t_meas = self.t
        self.ww = self.ww * k + p.ow * math.sqrt(1.0 - k * k) * float(r.normal())
        return (self.x + self.wx + float(r.normal(0, p.nx)), self.y + self.wz + float(r.normal(0, p.nz)),
                self.apparent_width_cm() * (1.0 + self.ww) + float(r.normal(0, 0.45)))


class LaserOperator:
    """Person with a laser pointer for Theme 2 simulations: leads the drone from B around the obstacle to C.

    Modelled on the real flight of 2026-11-29, where the spot was 29 cm away from the drone (10-90 %: 16-39 cm): the person
    aims `lead_cm` ahead but reacts 0.25 s late, trembles by 1.5 cm, and the spot is missing in about 4 % of the frames.
    """

    def __init__(self, b_cm: Tuple[float, float], c_cm: Tuple[float, float], obstacle_cm, rng: np.random.Generator,
                 lead_cm: float = 40.0):
        pts = [b_cm, c_cm, (c_cm[0], c_cm[1] + 25.0)]
        if obstacle_cm is not None:  # pass the obstacle on the left with half a drone width + 7 cm of clearance
            ox, oy, _, oh = obstacle_cm
            left = ox - 16.0
            low = oy + oh + 22.0
            pts[1:1] = [(left + 14.0, b_cm[1] + 3.0), (left + 2.0, oy - 3.0), (left, oy + 0.5 * oh), (left + 1.0, low),
                        (0.5 * (left + c_cm[0]), 0.5 * (low + c_cm[1]))]
        p = np.array(pts, dtype=np.float64)
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        g = np.arange(0.0, s[-1], 2.0)
        ker = np.exp(-0.5 * (np.arange(-8, 9) / 3.0) ** 2)
        ker /= ker.sum()
        self.route = np.column_stack([np.convolve(np.pad(np.interp(g, s, p[:, i]), 8, mode="edge"), ker, "valid") for i in (0, 1)])
        self.s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(self.route, axis=0).T))]
        self.lead, self.rng = float(lead_cm), rng
        self.pos, self.tremor, self.missing = 0.0, np.zeros(2), 0
        self.seen: List[Tuple[float, float, float]] = []

    def spot(self, t: float, drone_cm: Tuple[float, float]) -> Optional[Tuple[float, float]]:
        """Laser spot on the wall [cm] at time t, or None while the camera does not see it."""
        dt = min(0.1, t - self.seen[-1][0]) if self.seen else 1.0 / 30.0
        self.seen.append((t, float(drone_cm[0]), float(drone_cm[1])))
        old = next((q for q in reversed(self.seen) if q[0] <= t - 0.25), self.seen[0])
        near = int(np.argmin(np.hypot(self.route[:, 0] - old[1], self.route[:, 1] - old[2])))
        goal = min(float(self.s[near]) + self.lead, float(self.s[-1]))
        self.pos = max(0.0, self.pos + max(-60.0, min(120.0, 4.0 * (goal - self.pos))) * dt)
        a = math.exp(-dt / 0.4)
        self.tremor = a * self.tremor + math.sqrt(1.0 - a * a) * 1.5 * self.rng.standard_normal(2)
        if self.missing > 0:
            self.missing -= 1
            return None
        if self.rng.random() < 0.011:
            self.missing = int(self.rng.integers(1, 6))
            return None
        return (float(np.interp(self.pos, self.s, self.route[:, 0]) + self.tremor[0]),
                float(np.interp(self.pos, self.s, self.route[:, 1]) + self.tremor[1]))
