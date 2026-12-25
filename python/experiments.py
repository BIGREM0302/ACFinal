"""Automatic step-response flight: classical P / PD / PID loops on the real drone, one after the other, in one flight.

The drone hovers in the middle of the figure and jumps sideways and up / down between two points. Every gain set of
profiles/step_test.yaml flies one step forth and one back; the report compares the measured rise time, overshoot, settling
time and steady-state error with the values that the identified model predicts for the same gains.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import profiles
from control_theory import test_law
from mission_manager import MissionManager, MissionPhase


class StepTestMission(MissionManager):
    def __init__(self, cfg: Dict[str, Any], ref: Any, px2cm: float):
        super().__init__(cfg, ref, px2cm)
        s = profiles.read(profiles.FOLDER / "step_test.yaml")
        cfg["step_test"] = s   # stored with the flight
        self.tests: List[Dict[str, Any]] = s["tests"]
        self.size = {"x": float(s["x_step_cm"]), "z": float(s["z_step_cm"])}
        self.hold = {"x": float(s["x_hold_s"]), "z": float(s["z_hold_s"])}
        w = self.waypoints_px * self.px2cm
        lo, hi = w.min(axis=0), w.max(axis=0)
        # A little above the middle: the black cross on the board would disturb the distance measurement
        self.center = (0.5 * float(lo[0] + hi[0]), 0.5 * float(lo[1] + hi[1]) - 25.0)
        self._restart()

    def _restart(self) -> None:
        self.no, self.side, self.t_step, self.still, self.integ = -1, 1, 0.0, 0.0, 0.0
        self._from: Optional[Tuple[float, float]] = None

    def start_mission(self) -> None:
        super().start_mission()
        self._restart()

    def _point(self, axis: str, side: int) -> Tuple[float, float]:
        d = 0.5 * side * self.size[axis]
        return (self.center[0] + d, self.center[1]) if axis == "x" else (self.center[0], self.center[1] - d)

    def _stick(self, pc: Any, m: Any, obs: Any, i: int, test: Dict[str, Any], goal: float, dt: float) -> Tuple[float, float]:
        """-> (stick, velocity command). Report mode replaces this for the experiments A8 and A9."""
        w, self.integ = test_law(pc, m, obs, i, test, goal, self.integ, self.size["xz"[i]], dt)
        return m.to_rc(w, pc.h(pc.oz.p), 2.0), w

    def _plan(self, dt: float, drone_px: Optional[Tuple[float, float]]) -> Tuple[Any, ...]:
        pc = self.pc
        active = pc.t is not None and pc.lost_s <= 0.40
        if self.phase == MissionPhase.TAKEOFF_HOVER:
            self.phase, self.phase_elapsed_s = MissionPhase.GO_TO_START, 0.0
        if not active:
            return 0.0, 0.0, None, 0.0, None, 0.0, False, False
        pc.dbg["test"] = float(self.no)

        if self.phase == MissionPhase.GO_TO_START:  # to the first starting point, then wait until the drone is quiet
            axis = self.tests[max(0, self.no)]["axis"] if self.no >= 0 else self.tests[0]["axis"]
            goal = self._point(axis, -1)
            if not pc.awake:  # after take-off: the firmware ignores rc for a while, wait for a real movement
                self._from = self._from or pc.pos
                moved = math.hypot(pc.ox.p - self._from[0], pc.oz.p - self._from[1]) > 9.0
                if moved or self.phase_elapsed_s > 3.5:
                    pc.wake_here()
            u_x, u_z = pc.goto_point(goal, wake=False)
            far = math.hypot(goal[0] - pc.ox.p, goal[1] - pc.oz.p)
            quiet = far < 7.0 and math.hypot(pc.ox.vel, pc.oz.vel) < 8.0
            self.still = self.still + dt if quiet else 0.0
            pc.stage = "track" if pc.awake else "launch"
            if self.still > 0.7 or self.phase_elapsed_s > 9.0:
                self.no = max(0, self.no)
                self.phase, self.phase_elapsed_s = MissionPhase.TRACKING, 0.0
                self.side, self.t_step, self.integ = 1, 0.0, 0.0
            return u_x, u_z, goal, 0.0, goal, far, False, True

        test = self.tests[self.no]
        axis = test["axis"]
        self.t_step += dt
        if self.t_step >= self.hold[axis]:
            self.t_step, self.integ = 0.0, 0.0 if self.side < 0 else self.integ
            if self.side > 0:
                self.side = -1
            else:
                self.no += 1
                self.side = 1
                if self.no >= len(self.tests):
                    self.phase = MissionPhase.LANDED
                    return 0.0, 0.0, self.center, 0.0, None, 0.0, True, True
                if self.tests[self.no]["axis"] != axis:  # other axis: settle at its starting point first
                    self.phase, self.phase_elapsed_s, self.still = MissionPhase.GO_TO_START, 0.0, 0.0
                    return self._plan(dt, drone_px)
                test = self.tests[self.no]
        goal = self._point(axis, self.side)
        u_x, u_z = pc.goto_point(goal)      # the other axis just holds its place
        i = 0 if axis == "x" else 1
        m, obs = (pc.mx, pc.ox) if i == 0 else (pc.mz, pc.oz)
        u, w = self._stick(pc, m, obs, i, test, goal[i], dt)
        if i == 0:
            u_x = u
        else:
            u_z = u
        return u_x, u_z, goal, max(0.0, w) if i == 1 else 0.0, goal, abs(goal[i] - obs.p), False, True

    def step(self, *args: Any, **kw: Any) -> Dict[str, Any]:
        out = super().step(*args, **kw)
        out["test_no"] = self.no * 2 + (0 if self.side > 0 else 1) if self.phase == MissionPhase.TRACKING and self.no >= 0 else -1
        return out
