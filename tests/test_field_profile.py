"""Regression checks without camera, sockets or flight hardware."""
import unittest
from pathlib import Path
import numpy as np
import yaml
from field_profile import (PROFILES, apply_trial, draw_field_drone,
                           measure_span, field_span, floor_hint)
from vision_tracker import DroneVisionTracker
from field_session import command_for, SETUP
from field_monitor import DescentMonitor, airborne_times, flight_window
from tello_driver import SimulatedTelloDriver
from mission_manager import MissionManager, MissionPhase
from track_extractor import SceneReference


class FieldTests(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load((Path(__file__).resolve().parents[1]/"config.yaml").read_text("utf8"))
        self.cfg["project"].update(mode="theme1", dry_run=False)
        a = np.arange(180)*np.pi/90
        self.ref = SceneReference(np.c_[200+150*np.sin(a), 200+150*np.cos(a)],
                                  True, np.zeros((400,400), np.uint8))
        self.point = self.ref.waypoints_px[0]

    def feed(self, width, frames=1, repeated=False):
        for _ in range(frames):
            out = self.m.step(1/30, self.point, span_px=width, repeated=repeated)
            if out["should_land"]:
                break
        return out

    def test_red_band_and_clipping(self):
        bg = np.full((96,96,3), 150, np.uint8)
        bg[:, :48] = (30,35,130)
        frame = bg.copy()
        frame[42:54,27:70] = 25
        frame[43:51,17] = 10
        self.assertEqual(measure_span(frame,bg,(48,48)), 43)
        self.assertIsNone(measure_span(bg,bg,(48,48)))
        self.assertIsNone(measure_span(frame,bg,(27,48)))

    def test_session_floor_reference_is_first_unclipped_placement_only(self):
        import tempfile
        from field_profile import placement_reference
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = "20261222_195336"
            cam = self.cfg["camera"]
            self.assertIsNone(placement_reference(root,session,cam,(210,580,True)))
            self.assertEqual(placement_reference(root,session,cam,(210,555,False)),(210,555))
            self.assertEqual(placement_reference(root,session,cam,(211,520,False)),(210,555))
            self.assertIsNone(placement_reference(root,session,dict(cam,roi=[1,2,3,4])))
            self.assertIsNone(placement_reference(root,"20261222_195337",cam))
            self.assertIsNone(placement_reference(root,"../bad",cam,(210,555,False)))
        a=np.full((596,432,3),138,np.uint8)
        a[501:504,:]=25
        a[508:523,195:235]=22
        self.assertEqual(floor_hint(a,215,True),(214.5,515.,False))

    def test_floor_preview(self):
        f = np.full((596,432,3),132,np.uint8)
        self.assertIsNone(floor_hint(f,214))
        f[547:565,193:240] = 24
        self.assertEqual(floor_hint(f,214),(216,555.5,False))
        f[575:,193:240] = 24
        self.assertIsNone(floor_hint(f,214))
        f[547:565,193:240] = 132
        self.assertTrue(floor_hint(f,214)[-1])

    def test_offline_landing_near_board_edge(self):
        from unittest.mock import patch
        from flight_report import landing_pixels
        from pathlib import Path
        # A Z6-like landing at y=521 is cropped by the placement-only window.
        frame=np.full((596,432,3),130,np.uint8)
        frame[501:503,:]=25
        frame[513:530,220:265]=22
        self.assertIsNone(floor_hint(frame,210))
        landing=[dict(raw_frame="0")]
        with patch.object(Path,"exists",return_value=True), patch("flight_report.cv2.VideoCapture") as video:
            video.return_value.get.return_value=0
            video.return_value.read.return_value=(True,frame)
            landing_pixels(Path("."),[dict(floor_x_px=210)],landing)
        self.assertEqual(landing[0]["px_y"],521.)
        video.return_value.release.assert_called_once()

    def test_wide_retry_and_rejection(self):
        bg = np.full((96,144,3),155,np.uint8)
        frame = bg.copy()
        frame[44:55,48:108] = 20
        self.assertIsNone(field_span(frame,bg,(72,48),{})[0])
        settings = {"retry_half_width":52}
        self.assertEqual(field_span(frame,bg,(72,48),settings),(60.,52))
        self.assertIsNone(field_span(frame,bg,(60,48),settings)[0])
        frame[44:55,48:126] = 20
        self.assertIsNone(field_span(frame,bg,(72,48),settings)[0])

    def test_dark_drone_over_red(self):
        apply_trial(self.cfg, "Z20")
        tracker = DroneVisionTracker(self.cfg)
        bg = np.full((96,144,3), (30,30,140),np.uint8)
        tracker.learn_background_frame(bg)
        self.assertFalse(tracker.update(bg,1/30).found)
        frame = bg.copy()
        frame[40:54,48:96] = 61
        self.assertTrue(tracker.update(frame,1/30).found)

    def test_net_turn_both_directions(self):
        apply_trial(self.cfg, "Z20")
        for _ in range(2):
            mission = MissionManager(self.cfg,self.ref,.5)
            mission.start_mission()
            for i in [0,1,2,1,0,*range(180)]:
                mission._record_circle_angle(self.ref.waypoints_px[i])
            self.assertAlmostEqual(mission.lap_deg,358)
            mission._record_circle_angle(self.ref.waypoints_px[0])
            self.assertAlmostEqual(mission.lap_deg,360)
            self.ref.waypoints_px = self.ref.waypoints_px[::-1]

    def test_prelock_is_passive_and_requires_fresh_evidence(self):
        apply_trial(self.cfg, "Z20")
        self.m = MissionManager(self.cfg,self.ref,.5)
        for i in range(40):
            self.m.observe_ascent(43,80,i<15,True)
        self.assertIsNone(self.m.ascent_ref)
        self.m.observe_ascent(43,80,True,True)
        self.assertEqual(self.m.ascent_ref,43)
        self.assertEqual(self.feed(41)["rc"], (0,0,0,0))
        self.m.start_mission()
        self.assertEqual(self.m.depth_ref_w_px,43)
        self.assertFalse(self.m.depth_valid)
        self.feed(41,30)
        self.assertEqual(self.m.depth_ref_w_px,43)
        out = self.feed(38,60)
        self.assertFalse(out["should_land"])
        self.assertEqual(out["diagnostic"],"persistent_scale_error")

    def test_entry_and_full_turn_away_from_bottom(self):
        apply_trial(self.cfg, "Z20")
        self.m = MissionManager(self.cfg,self.ref,.5)
        self.m.start_mission()
        self.point=self.ref.waypoints_px[9]
        self.feed(44,30)
        self.assertEqual(self.m.entry_idx,9)
        self.assertAlmostEqual(self.m.lap_deg,0)
        for i in range(1,180):
            self.point=self.ref.waypoints_px[(9+i)%180]
            self.assertFalse(self.feed(44)["should_land"])
        self.assertAlmostEqual(self.m.lap_deg,358)
        self.point=self.ref.waypoints_px[9]
        out=self.feed(44,10)
        self.assertTrue(out["should_land"])
        self.assertEqual(out["phase"],MissionPhase.LANDED)

    def test_full_turn_outside_entry_keeps_tracking_until_return(self):
        self.begin_depth_trial("Z20")
        for point in self.ref.waypoints_px[1:]:
            self.point = point
            self.assertFalse(self.feed(45)["should_land"])
        self.point = (200,300)   # full angle but still 25 cm from the entry
        out = self.feed(45,12)
        self.assertGreaterEqual(self.m.lap_deg,360.)
        self.assertEqual(out["phase"],MissionPhase.TRACKING)
        self.assertEqual(out["diagnostic"],"finish_offset")
        self.assertFalse(out["should_land"])
        self.point = self.ref.waypoints_px[0]
        self.assertEqual(self.feed(45)["phase"],MissionPhase.LAND_ALIGN)
        self.assertTrue(self.feed(45,10)["should_land"])

    def begin_depth_trial(self, code):
        from copy import deepcopy
        cfg = deepcopy(self.cfg)
        apply_trial(cfg, code)
        self.m = MissionManager(cfg, self.ref, .5)
        self.m.start_mission()
        self.feed(45, 32)

    def test_finish_lead_only_during_descent(self):
        for code,lead in (("Z22",-16.),("Z20",-4.)):
            self.begin_depth_trial(code)
            self.assertAlmostEqual(self.m._finish_z_scale(.5,.3),.825)
            self.assertAlmostEqual(self.m._finish_z_lead(-16.,.5,.3),lead)
            for scale,z in ((1.,.3),(.4,-.3),(.4,0.)):
                self.assertEqual(self.m._finish_z_lead(-16.,scale,z),-16.)
                self.assertEqual(self.m._finish_z_scale(scale,z),scale)
            self.assertEqual(self.m._finish_z_lead(16.,.5,.3),16.)

    def test_z22_vertical_error_sign_cap_and_fade(self):
        self.begin_depth_trial("Z22")
        m=self.m
        m.phase_elapsed_s=.1
        m.lap_deg=0.
        self.assertEqual(m._entry_correction(None,5.),0.)
        self.assertEqual(m._entry_correction(-30.,4.),8.)
        self.assertEqual(m._entry_correction(30.,-4.),-8.)
        self.assertEqual(m._entry_correction(12.,5.),0.)
        self.assertEqual(m._entry_correction(-12.,-5.),0.)
        self.assertGreater(m._entry_correction(-8.,4.),0.)
        m.lap_deg=15.
        self.assertEqual(m._entry_correction(-8.,4.),0.)
        m.lap_deg=0.
        m.phase_elapsed_s=.85
        self.assertEqual(m._entry_correction(-8.,4.),0.)

    def test_z22_measurement_history_at_transition_and_no_retrigger(self):
        from copy import deepcopy
        observed=[]
        for code in ("Z20","Z22"):
            c=deepcopy(self.cfg)
            apply_trial(c,code)
            m=MissionManager(c,self.ref,.5)
            m.ascent_ref=45.
            m.start_mission()
            samples=[]
            for j in range(45):
                y=self.point[1]-6.-min(8.,j*.6)
                pt=(200.,y)
                s=m.step(1/30,pt,span_px=45.)
                samples.append(s)
                self.assertFalse(s["should_land"])
            observed.append(samples)
            if code=="Z22":
                self.assertTrue(any(s["entry_delta_rc"]>0 for s in samples))
                self.assertTrue(all(s["entry_delta_rc"]==0 for s in samples[-10:]))
                self.assertEqual(m.step(1/30,None,span_px=None)["entry_delta_rc"],0.)
                m.start_mission()
                self.assertFalse(m._entry_history)
                self.assertEqual(m._entry_clock,0.)
        self.assertEqual([s["phase"] for s in observed[0]],[s["phase"] for s in observed[1]])
        self.assertTrue(all(s["entry_delta_rc"]==0 for s in observed[0]))
        self.assertTrue(any(a["rc"][2]>b["rc"][2] for a,b in zip(*observed)))

    def test_effort_and_unresolved_drift_never_request_landing(self):
        for code in PROFILES.values():
            self.begin_depth_trial(code)
            out = self.feed(52,150)
            self.assertFalse(out["should_land"],code)
            self.assertGreater(self.m.saturation_s,2.5)
            self.assertEqual(self.m.depth_ref_w_px,45)
            self.assertGreater(self.m.drift_s,1.5)
            self.assertEqual(out["diagnostic"],"persistent_scale_error")
            self.assertEqual(out["phase"],MissionPhase.TRACKING)
            self.assertEqual(out["rc"][1],14)

    def test_descent_does_not_land_or_raise_output_limits(self):
        for code in PROFILES.values():
            self.point = self.ref.waypoints_px[0]
            self.begin_depth_trial(code)
            for i in range(10):
                self.point = (200,350+i*6)
                out = self.feed(45)
                self.assertFalse(out["should_land"])
                self.assertLessEqual(abs(out["rc"][2]),50)
            self.assertGreater(out["rc"][2],0)
            self.assertEqual(out["phase"],MissionPhase.TRACKING)
            self.assertGreater(out["down_rate_cm_s"],75)

    def test_selection_is_explicit(self):
        from main import parse_args
        for choice in ("", "LIVE", "official", "LIVE Z20", "LIVE A", "SIM Y3", "LIVE official extra", "R"):
            self.assertIsNone(command_for(choice, "batch"))
        for run in ("SIM", "LIVE"):
            for role, code in (("official", "Z20"), ("backup", "Z22")):
                cmd = command_for(run + " " + role, "batch")
                args = parse_args(cmd[4:])
                self.assertEqual((args.run, PROFILES[args.profile]), (run, code))
                self.assertFalse(args.headless)
        for key in SETUP:
            cmd = command_for(key, "batch")
            self.assertTrue((Path(__file__).resolve().parents[1]/cmd[3]).is_file())
            self.assertNotIn("LIVE", cmd)

    def test_frozen_profiles(self):
        from copy import deepcopy
        a = deepcopy(self.cfg)
        b = deepcopy(self.cfg)
        apply_trial(a, "Z20")
        apply_trial(b, "Z22")
        self.assertEqual(a["controller"].pop("finish_lead_relief"), .75)
        self.assertEqual(b["controller"].pop("entry_velocity"),
                         dict(preview_s=.30, gain=2.5, limit=8., fade_s=.85))
        self.assertEqual(a["controller"], b["controller"])
        self.assertEqual(a["controller"]["finish_descent_keep"], .65)
        self.assertEqual(a["drone"]["initial_up_cm"], 0)
        self.assertEqual(a["drone"]["rc_limits"]["max_z"], 50)
        self.assertTrue(a["project"]["field_diagnostics_only"])
        with self.assertRaises(ValueError):
            apply_trial(self.cfg, "Z19")

    def test_live_cannot_run_headless(self):
        from contextlib import redirect_stderr
        import io
        from main import parse_args
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["LIVE", "official", "--headless"])


if __name__ == "__main__":
    unittest.main()
