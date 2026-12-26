"""Offline checks for the shared launcher and independent calibrations."""
import contextlib
import io
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from auto_calibrate import apply_auto_calibration_to_cfg, run_auto_calibration
from config_loader import FINAL_DIR, calibration_wall, load_config
from field_profile import CONFIGS, ROLES, apply_square_trial, apply_trial, placement_reference
from field_session import command_for, main as menu
from main import parse_args


class ReleaseTests(unittest.TestCase):
    def test_circle_and_square_profiles(self):
        self.assertEqual(ROLES, {"circle": {"official": "R10", "backup": "R8"},
                                 "square": {"official": "S16", "backup": "S18"}})
        for shape, profiles in ROLES.items():
            for run in ("SIM", "LIVE"):
                for role in profiles:
                    cmd = command_for(f"{run} {role}", "batch", shape)
                    args = parse_args(cmd[4:])
                    self.assertEqual((args.shape, args.profile, args.run, args.session_id),
                                     (shape, role, run, "batch"))
                for name in ("S16", "S21", "R10", "official extra", "S18", "R8", "S1"):
                    self.assertIsNone(command_for(f"{run} {name}", "batch", shape))
            for n in "12345":
                self.assertEqual(command_for(n, "batch", shape)[-2:], ["--config", CONFIGS[shape]])
            self.assertTrue(command_for("6", "batch", shape)[3].endswith("ground_check.py"))
        with self.assertRaises(ValueError):
            apply_trial(load_config(), "S16")
        with self.assertRaises(ValueError):
            apply_square_trial(load_config("square.yaml"), "S19")

    def test_laser_commands_and_shared_session(self):
        from field_profile import LASER_PROFILES
        self.assertEqual(LASER_PROFILES, {"official": "L63", "backup": "L65", "new": "L68", "evening": "L67", "previous": "L66",
                                          "next_safe": "L69S", "next_fast": "L69F", "next_ultra": "L69U",
                                          "auto_safe": "L70S", "auto_fast": "L70F", "auto_ultra": "L70U",
                                          "auto71_safe": "L71S", "auto71_fast": "L71F", "auto71_ultra": "L71U", "mine": "MY"})
        for role in LASER_PROFILES:
            for mode in ("SIM", "LIVE"):
                self.assertEqual(command_for(f"{mode} {role}", "batch", "laser")[3:],
                                 ["laser/flight.py", mode, role, "batch"])
        for bad in ("LIVE L63", "LIVE L61", "SIM L65", "LIVE", "3", "4", "5"):
            self.assertIsNone(command_for(bad, "batch", "laser"))
        self.assertEqual(command_for("1", "id", "laser")[3:], ["laser/flight.py", "ALIGN"])
        self.assertEqual(command_for("2", "id", "laser")[3:], ["laser/pad_survey.py"])
        self.assertEqual(command_for("6", "id", "laser")[3:], ["python/ground_check.py"])
        inputs = ["T", "SIM backup", "C", "SIM official", "T", "Q"]
        with patch("builtins.input", side_effect=inputs), patch("field_session.subprocess.run") as run:
            run.return_value.returncode = 0
            with contextlib.redirect_stdout(io.StringIO()):
                menu()
        first, second = [call.args[0] for call in run.call_args_list]
        self.assertEqual(first[-1], parse_args(second[4:]).session_id)

    def test_interactive_switch_never_starts_a_run_implicitly(self):
        inputs = ["LIVE official", "S", "C", "SIM backup", "S", "SIM official", "Q"]
        with patch("builtins.input", side_effect=inputs), patch("field_session.subprocess.run") as run:
            run.return_value.returncode = 0
            with contextlib.redirect_stdout(io.StringIO()):
                menu()
        args = [parse_args(call.args[0][4:]) for call in run.call_args_list]
        self.assertEqual([(a.run,a.shape,a.profile) for a in args],
                         [("SIM","circle","backup"), ("SIM","square","official")])
        self.assertEqual(args[0].session_id, args[1].session_id)

    def test_calibration_selects_one_of_two_boards_and_writes_only_its_yaml(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = {shape: Path(tmp) / name for shape, name in CONFIGS.items()}
            for p in paths.values():
                shutil.copyfile(FINAL_DIR / p.name, p)
            walls = [calibration_wall(load_config(paths[shape])) for shape in ("circle", "square")]
            scene = np.hstack(walls)
            for shape, other in (("circle", "square"), ("square", "circle")):
                before = paths[other].read_bytes()
                cfg = load_config(paths[shape])
                result = run_auto_calibration([scene], cfg, compute_roi=True)
                self.assertTrue(result.ok)
                self.assertEqual(hasattr(result.ref, "corners_px"), shape == "square")
                x, _, width, _ = result.roi
                self.assertEqual(x + width / 2 > walls[0].shape[1], shape == "square")
                apply_auto_calibration_to_cfg(cfg, result)
                self.assertEqual(load_config(paths[shape])["camera"]["roi"], list(result.roi))
                self.assertEqual(paths[other].read_bytes(), before)

    def test_placement_cache_is_separate_even_if_camera_settings_match(self):
        cam = load_config()["camera"]
        with tempfile.TemporaryDirectory() as tmp:
            args = (Path(tmp), "20261223_234121", cam)
            placement_reference(*args, (302, 540, False), shape="circle")
            self.assertIsNone(placement_reference(*args, shape="square"))
            placement_reference(*args, (415, 540, False), shape="square")
            self.assertEqual(placement_reference(*args, shape="circle"), (302,540))
            self.assertEqual(placement_reference(*args, shape="square"), (415,540))

    def test_headless_never_runs_live(self):
        for shape in ROLES:
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                parse_args(["LIVE", "official", "--shape", shape, "--headless"])

    def test_square_tuning(self):
        for code in ("S16", "S18"):
            cfg = load_config("square.yaml")
            apply_square_trial(cfg, code)
            tune = cfg["controller"]["square"]
            self.assertEqual(tune["speed_cm_s"], [65.,40.])
            self.assertEqual(tune["predict"]["kp"], [5.5,10.])
            self.assertEqual(tune["predict"]["release_cm"], [4.8,0.,4.2 if code == "S16" else 0.,0.])
            self.assertEqual(tune["predict"].get("bottom_pitch_lead",0.), .32 if code == "S18" else 0.)
