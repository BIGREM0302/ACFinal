"""Hover experiments for the report: constant disturbance, ramp and sine references with a classical PID on the real drone.

Only report_mode/lab.py uses this file. The flight program, its limits, the distance control and the fall guard are used
unchanged; this class only decides the wanted position and the control law, like experiments.StepTestMission.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

from control_theory import TestLoop
from experiments import StepTestMission
from mission_manager import MissionManager, MissionPhase

W_MAX = {"x": 60.0, "z": 40.0}   # largest velocity command [cm/s]


def duration(q: Dict[str, Any]) -> float:
    if q["type"] == "dist":
        return 1.0 + q["on_s"] + q["off_s"]
    if q["type"] == "ramp":
        return 2.0 * (2.0 * q["half"] / q["v"] + q["dwell_s"])
    return 2.0 * math.pi * q["cycles"] / q["w"]


def signal(q: Dict[str, Any], t: float) -> Tuple[float, float, float, int]:
    """(reference [cm] from the centre, its speed [cm/s], added disturbance [cm/s], part 0 / 1) of test q at time t."""
    if q["type"] == "dist":
        on = 1.0 <= t < 1.0 + q["on_s"]
        return 0.0, 0.0, q["d"] if on else 0.0, 0 if t < 1.0 + q["on_s"] else 1
    if q["type"] == "ramp":
        run, half = 2.0 * q["half"] / q["v"], q["half"]
        part = 0 if t < run + q["dwell_s"] else 1
        u, s = t - part * (run + q["dwell_s"]), 1.0 - 2.0 * part
        return (s * (q["v"] * u - half), s * q["v"], 0.0, part) if u < run else (s * half, 0.0, 0.0, part)
    return q["amp"] * math.sin(q["w"] * t), q["amp"] * q["w"] * math.cos(q["w"] * t), 0.0, 0 if q["w"] * t < 2.0 * math.pi else 1


class LoopMission(StepTestMission):
    """Step test with an added delay (A8) or without the inverse of the dead zone (A9)."""

    def _restart(self) -> None:
        super()._restart()
        self._loop: Tuple[int, TestLoop] = (-2, TestLoop())

    def _stick(self, pc: Any, m: Any, obs: Any, i: int, test: Dict[str, Any], goal: float, dt: float) -> Tuple[float, float]:
        if self._loop[0] != self.no:
            self._loop = (self.no, TestLoop())
        u, w, self.integ = self._loop[1](pc, m, obs, i, test, goal, self.integ, self.size["xz"[i]], dt, pc.t, pc.h(pc.oz.p))
        return u, w


def step_mission(tests: List[Dict[str, Any]]) -> Any:
    return LoopMission if any("lag_ms" in q or "dz" in q for q in tests) else StepTestMission


class SignalMission(StepTestMission):
    """Every test: go to its starting point, wait until quiet, then run the signal. Part 0 / 1 = test_no even / odd."""

    def __init__(self, cfg: Dict[str, Any], ref: Any, px2cm: float, spec: Dict[str, Any]):
        MissionManager.__init__(self, cfg, ref, px2cm)
        cfg["step_test"] = spec
        self.tests = spec["tests"]
        w = self.waypoints_px * self.px2cm
        lo, hi = w.min(axis=0), w.max(axis=0)
        self.center = (0.5 * float(lo[0] + hi[0]), 0.5 * float(lo[1] + hi[1]) - 25.0)
        self._restart()

    def _at(self, axis: str, r: float) -> Tuple[float, float]:
        """Point r cm from the centre: x to the right, z upward."""
        return (self.center[0] + r, self.center[1]) if axis == "x" else (self.center[0], self.center[1] - r)

    def _plan(self, dt: float, drone_px: Any) -> Tuple[Any, ...]:
        pc = self.pc
        active = pc.t is not None and pc.lost_s <= 0.40
        if self.phase == MissionPhase.TAKEOFF_HOVER:
            self.phase, self.phase_elapsed_s = MissionPhase.GO_TO_START, 0.0
        if not active:
            return 0.0, 0.0, None, 0.0, None, 0.0, False, False
        q = self.tests[max(0, self.no)]

        if self.phase == MissionPhase.GO_TO_START:
            goal = self._at(q["axis"], signal(q, 0.0)[0])
            if not pc.awake:
                self._from = self._from or pc.pos
                if math.hypot(pc.ox.p - self._from[0], pc.oz.p - self._from[1]) > 9.0 or self.phase_elapsed_s > 3.5:
                    pc.wake_here()
            u_x, u_z = pc.goto_point(goal, wake=False)
            far = math.hypot(goal[0] - pc.ox.p, goal[1] - pc.oz.p)
            self.still = self.still + dt if far < 7.0 and math.hypot(pc.ox.vel, pc.oz.vel) < 8.0 else 0.0
            pc.stage = "track" if pc.awake else "launch"
            if self.still > 0.7 or self.phase_elapsed_s > 9.0:
                self.no, self.t_step, self.integ = max(0, self.no), 0.0, 0.0
                self.phase, self.phase_elapsed_s = MissionPhase.TRACKING, 0.0
            return u_x, u_z, goal, 0.0, goal, far, False, True

        self.t_step += dt
        if self.t_step >= duration(q):
            self.no += 1
            if self.no >= len(self.tests):
                self.phase = MissionPhase.LANDED
                return 0.0, 0.0, self.center, 0.0, None, 0.0, True, True
            before, q = q, self.tests[self.no]
            if q["type"] == "sine" and before["type"] == "sine" and before["axis"] == q["axis"]:
                self.t_step = 0.0                      # a sine ends where the next one begins
            else:
                self.phase, self.phase_elapsed_s, self.still = MissionPhase.GO_TO_START, 0.0, 0.0
                return self._plan(dt, drone_px)

        axis = q["axis"]
        i, up = (0, 1.0) if axis == "x" else (1, -1.0)   # the program counts z downward
        r, rv, d, part = signal(q, self.t_step)
        self.side = 1 if part == 0 else -1
        goal = self._at(axis, r)
        u_x, u_z = pc.goto_point(goal)                   # the other axis holds its place
        m, obs = (pc.mx, pc.ox) if i == 0 else (pc.mz, pc.oz)
        g, e, v_ref = pc.g0[i], goal[i] - obs.p, up * rv
        self.integ = max(-25.0, min(25.0, self.integ + g * q["ki"] * e * dt))
        w_p, w_d, w_f = g * q["kp"] * e, g * q["kd"] * (v_ref - obs.v - obs.d), float(q.get("ff", 0.0)) * v_ref
        w = max(-W_MAX[axis], min(W_MAX[axis], w_p + w_d + w_f + self.integ + up * d))
        pc.dbg.update({f"{axis}_e": e, f"{axis}_ref": goal[i], f"{axis}_vref": v_ref, f"{axis}_p": w_p, f"{axis}_i": self.integ, f"{axis}_d": w_d,
                       f"{axis}_ff": w_f, f"{axis}_fb": w_p + w_d + self.integ, f"{axis}_est": obs.p, f"{axis}_vest": obs.v + obs.d,
                       f"{axis}_pred": obs.p, f"{axis}_dist": up * d})   # here x_dist / z_dist = the disturbance that was added on purpose
        u = m.to_rc(w, pc.h(pc.oz.p), 2.0)
        return (u if i == 0 else u_x), (u if i == 1 else u_z), goal, max(0.0, w) if i == 1 else 0.0, goal, abs(e), False, True
