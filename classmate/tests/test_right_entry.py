"""R launch regression checks. Synthetic scene only."""
import contextlib
import io
import unittest
from pathlib import Path

import numpy as np

from auto_calibrate import run_auto_calibration
from circle_geometry import CircleGeometry
from circle_score import evaluate
from config_loader import load_config
from field_profile import apply_trial, PROFILES
from field_session import command_for
from mission_manager import MissionManager, MissionPhase
from tello_driver import SimulatedTelloDriver
from track_extractor import generate_synthetic_wall


def config(code):
    cfg = load_config()
    apply_trial(cfg, code)
    return cfg


class RightEntryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = generate_synthetic_wall("theme1", 640, 600, field=True)
        cls.scene = run_auto_calibration([cls.frame], load_config(), mode="theme1",
                                         known_cm=150., compute_roi=False).ref

    def mission(self, code):
        cfg = config(code)
        geo = CircleGeometry.calibrate(cfg, self.scene, self.frame)
        return MissionManager(cfg, geo.control_scene(self.scene, cfg), 1.)

    def test_same_handoff_and_same_other_axes(self):
        first = {}
        for code in PROFILES.values():
            m = self.mission(code)
            m.ascent_ref = 46.
            m.start_mission()
            for frame in range(15):
                out = m.step(1/30,tuple(m.waypoints_px[0]),span_px=46.)
                self.assertFalse(out["should_land"])
                if out["phase"] == MissionPhase.TRACKING:
                    first[code] = frame, out["rc"]
                    break
                self.assertEqual(out["right_up_reduction_rc"],0.)
            self.assertIn(code,first)
        self.assertEqual(first["R10"],first["R8"])

    def test_limited_to_start_and_cannot_reverse(self):
        for code in PROFILES.values():
            m = self.mission(code)
            p = m.waypoints_px[0]
            def trim(point=p,uz=-40.,ff=-35.,valid=True):
                return m._right_entry(point,uz,ff,valid)
            initial = trim()
            self.assertGreater(initial,0.)
            self.assertLessEqual(trim(uz=-1.),1.)
            self.assertEqual(trim(uz=10.),0.)
            self.assertEqual(trim(ff=10.),0.)
            self.assertEqual(trim(valid=False),0.)
            self.assertEqual(trim(point=None),0.)
            self.assertEqual(trim(point=(-50.,-79.)),0.)
            self.assertEqual(trim(point=(50.,-190.)),0.)
            m.phase_elapsed_s = m.right_entry["duration_s"]*.75
            self.assertLess(trim(),initial)
            m.phase_elapsed_s = m.right_entry["duration_s"]
            self.assertEqual(trim(),0.)
            m.phase_elapsed_s = 0.
            for m.lap_deg in (25.,350.,360.):
                self.assertEqual(trim(),0.)

    def test_entry_diagnostic_is_separate(self):
        t = np.arange(31)/10
        mat = dict(video_s=t,phase_id=np.where(t<.5,1,2),
                   sim_signed_err_cm=np.where(t<.5,8.,0.))
        r = evaluate(Path("."),config("R8"),[],None,None,mat)
        self.assertEqual(r["zone_entry_1p6_duration_s"],1.6)
        self.assertEqual(r["zone_entry_1p6_in_pct"],100.)
        self.assertEqual(r["zone_all_duration_s"],3.)
        self.assertNotIn("sim_red_lap_s",r)

    def test_handoff_preserves_slope_and_latches_once(self):
        def observe(up,offset=0.):
            m = self.mission("R10")
            x,y = m.waypoints_px[0]
            for i in range(9):
                out = m.step(1/30,(x,y+(8-i)*up/30),span_px=46.)
                self.assertEqual(out["rc"],(0,0,0,0))
            m.start_mission()
            m._right_entry((x,y-offset),-42.,-40.,True)
            self.assertAlmostEqual(m._right_initial_vz,-up)
            fraction = m._right_ratio
            m.phase_elapsed_s += .04
            m._right_entry((x,y+5.),-42.,-40.,True)
            self.assertEqual(fraction,m._right_ratio)
            return fraction
        self.assertGreater(observe(8.),observe(-8.))
        self.assertGreater(observe(0.,2.),observe(0.,-2.))
        self.assertTrue(0.<=observe(-15.,-5.)<=observe(15.,5.)<=1.)

    def test_final_lead_and_roll_locality(self):
        r8, r10 = self.mission("R8"), self.mission("R10")
        radial_only = self.mission("R8")
        radial_only.right_entry["upper_left_extra_rc"] = 0.
        for angle in range(360):
            rad = np.radians(angle)
            direction = np.array([np.sin(rad),np.cos(rad)])
            for err in (-4.,-1.,0.,1.,3.):
                p = r8._center+direction*(r8._radius+err)
                base = radial_only._left_offset(p,True)
                self.assertLessEqual(np.linalg.norm(base),1.150001)
                if not (202 < angle < 267 and err < 0):
                    self.assertAlmostEqual(np.linalg.norm(base),0.)
                left = r8._left_offset(p,True)
                self.assertEqual(left,r10._left_offset(p,True))
                self.assertEqual((0.,0.),r10._left_offset(p,False))
                x,z = np.subtract(left,base)
                if 187<angle<235 and err<2.:
                    self.assertTrue(-3.000001 <= x < 0.)
                    self.assertAlmostEqual(z,.45*x)
                else:
                    self.assertAlmostEqual(x,0.)
                    self.assertAlmostEqual(z,0.)
                roll = r10._right_roll(p,True)
                self.assertEqual(0.,r8._right_roll(p,True))
                self.assertEqual(0.,r10._right_roll(p,False))
                if 62<angle<115 and err>-2.5:
                    self.assertTrue(-1.650001 <= roll < 0.)
                else:
                    self.assertAlmostEqual(roll,0.)

    def test_final_rc_terms_reach_controller_and_clear(self):
        for n in (8,10):
            m = self.mission(f"R{n}")
            m.ascent_ref = 46.
            m.start_mission()
            for _ in range(15):
                m.step(1/30,tuple(m.waypoints_px[0]),span_px=46.)
            self.assertEqual(m.phase,MissionPhase.TRACKING)
            def step(angle):
                rad = np.radians(angle)
                p = m._center+np.array([np.sin(rad),np.cos(rad)])*m._radius
                out = m.step(1/30,tuple(p),span_px=46.)
                self.assertFalse(out["should_land"])
                return out
            right = step(90)
            self.assertAlmostEqual(right["right_roll_trim_rc"],-1.65 if n == 10 else 0.)
            upper = step(210)
            self.assertAlmostEqual(upper["left_offset_x_rc"],-3.)
            self.assertAlmostEqual(upper["right_roll_trim_rc"],0.)
            lost = m.step(1/30,None,span_px=None)
            self.assertEqual(lost["rc"],(0,0,0,0))
            self.assertFalse(lost["should_land"])

    def test_slow_mode_sim_only(self):
        from main import parse_args
        for role in PROFILES:
            self.assertTrue(parse_args(["SIM",role,"--slow-start"]).slow_start)
            self.assertIsNone(command_for("SIM "+role+" slow","session"))
            self.assertIsNone(command_for("LIVE "+role+" slow","session"))
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                parse_args(["LIVE",role,"--slow-start"])
        self.assertIsNone(command_for("SIM geo-b1 slow","session"))
        self.assertIsNone(command_for("SIM geo-r11 slow","session"))

    def test_sim_lag_is_transient_and_axis_specific(self):
        cfg = config("R8")
        sim = SimulatedTelloDriver(cfg, slow=True)
        sim.configure_projection(CircleGeometry.calibrate(cfg, self.scene, self.frame))
        model = sim.right_sim
        self.assertEqual(model.response(1.,21.,-17.)[:2],(21.,-17.))
        model.start_tracking(.1)
        model.start_tracking(.3)
        self.assertEqual(model.response(.6,21.,-17.)[:2],(0.,0.))
        self.assertEqual(model.response(.81,22.,-18.)[:2],(0.,-18.))
        self.assertEqual(model.response(.93,9.,-11.)[:2],(9.,-11.))
        self.assertEqual(model.response(10.,-17.,6.)[:2],(-17.,6.))

    def test_sim_report_splits_right_start_and_absolute_left_arc(self):
        t = np.arange(0,13,.05)
        a = np.radians(42+30*t)
        mat = dict(video_s=t,phase_id=np.full(len(t),2),
                   sim_signed_err_cm=np.zeros_like(t),
                   sim_x_cm=75*np.sin(a),sim_height_cm=135-75*np.cos(a))
        r = evaluate(Path("."),config("R8"),[],None,None,mat)
        self.assertAlmostEqual(r["zone_left_220_285_duration_s"],65./30,places=3)
        self.assertEqual(r["zone_left_220_285_in_pct"],100.)
        for key,duration in (("right_75_145",70),("upper_left_220_255",35),("exit_285_320",35)):
            self.assertAlmostEqual(r[f"zone_{key}_duration_s"],duration/30,places=3)
            self.assertEqual(r[f"zone_{key}_in_pct"],100.)
        self.assertLess(r["right_x5_s"],.3)
        self.assertNotIn("score_duration_s",r)

    def test_diagnostics_do_not_invent_partial_arc_completion(self):
        t = np.arange(0,5,.05)
        a = np.radians(80+30*t)
        mat = dict(video_s=t,phase_id=np.full(len(t),2),sim_signed_err_cm=t*0,
                   sim_x_cm=75*np.sin(a),sim_height_cm=135-75*np.cos(a))
        r = evaluate(Path("."),config("R10"),[],None,None,mat)
        for key in ("right_75_145","upper_left_220_255","left_220_285","exit_285_320"):
            self.assertNotIn(f"zone_{key}_in_pct",r)
