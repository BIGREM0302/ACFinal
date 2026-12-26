"""L69: the red line from the first corner to B, flown by the path controller of the circle and the square.

Until L68 the red section was a chain of target points: aim at the next corner, turn when it is near. That is quick on the
bars, but on the arc the drone runs wide or cuts inside as soon as it goes faster than about 40 cm/s. The controller of the
laps (python/path_controller.py, flown more than 40 times on 2026-12-25) plans the speed along the whole line, slows down
before each corner and sends the command for the next curve before the drone is there.
Coordinates are the same: cm, x to the right, z down.
"""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
LEGS = ("LEFT", "UP2", "RIGHT", "ARC")
CROWN_CM = 4.       # near B, half for a drone that answers as measured, half reserve for a slower one
# Response of drone 1 and 2 in this program, identified from the 46 flights of 2026-12-25: gain [cm/s per RC], dead zone [RC],
# natural frequency, damping, delay [s]. The roll answers about 0.1 s later than in the lap program.
MODEL = ({"x": (2.19, 5.7, 3.0, 1.28, .20), "z": (1.14, 18., 4.5, .74, .10)},
         {"x": (1.98, 5.7, 3.0, 1.28, .20), "z": (1.19, 18., 4.5, .74, .10)})


def lap_controller():
    """The module of the lap program. Loaded by path: its folder has files with the same names as python/ here."""
    name = "lap_path_controller"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "python" / "path_controller.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def read(name):
    return yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))


class RedLine:
    def __init__(self, c, two, speeds, crown_cm=CROWN_CM):
        lib = lap_controller()
        p = dict(read("config.yaml")["controller"]["predictive"])
        mx, mz = (lib.AxisModel(*MODEL[bool(two)][k]) for k in "xz")
        for key, m in (("x", mx), ("z", mz)):        # the gains belong to the plant gains of `design_gain`, as in the laps
            k = float(p["design_gain"][key]) / m.gain
            p[key] = {n: (float(v) * k if n in ("kp", "ki", "kd", "ka") else v) for n, v in p[key].items()}
        p.update(speeds, full_lap=False, launch_timeout_s=15.)
        self.limits = p["rc_limits"]
        line = c.red[1:].copy()
        # The drone arrives above B: it still climbs when the arc ends, and more so when it answers slowly. Aim lower there
        if crown_cm:
            line[:, 1] += crown_cm * np.clip(1. - (line[:, 1] - c.B[1]) / 40., 0., 1.)
        self.pc = lib.PredictivePathController(line, False, mx, mz, p)
        self.pc.geo.y_mid = -135.                    # the gain of the roll was measured around this height
        ends = np.r_[0., np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        self.ends = ends[1:4]                        # way flown at the end of LEFT, UP2 and RIGHT
        self.s = 0.
        self.bar_z = float(line[0, 1])

    def step(self, t, dt, p, valid, vz=0.):
        """Command (right, down) in RC units. vz = measured vertical speed [cm/s], + = down."""
        pc = self.pc
        pc.observe(t, tuple(map(float, p)) if valid else None)
        out = pc.step(t, dt)
        self.target = np.array(out.target_cm)
        if pc.stage in ("merge", "track"):
            self.s = max(self.s, pc.ref.s_offset + pc.dbg.get("lap", 0.) * pc.geo.length)
        down = out.u_z
        if pc.stage == "launch":
            # It does not obey yet. Whatever is sent acts at once when it does: take the height of the bar right away
            wanted = max(-35., min(35., 1.6 * (self.bar_z - p[1] - .3 * vz)))
            down = pc.mz.to_rc(wanted, pc.h(p[1]), 6.)
        lim = self.limits
        return (max(-lim["max_x"], min(lim["max_x"], out.u_x)),
                max(-lim["max_z_up"], min(lim["max_z_down"], down)))

    @property
    def leg(self):
        return LEGS[int(np.searchsorted(self.ends, self.s, side="right"))]

    def sent(self, t, rc):
        self.pc.record_command(t, rc[0], rc[2])
