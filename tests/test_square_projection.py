"""Offline checks of normal projection, scoring and measured corner progress."""
from copy import deepcopy
import unittest

import cv2
import numpy as np

from config_loader import load_config
from field_profile import SQUARE_PROFILES, apply_square_trial as apply_trial
from mission_manager import MissionPhase
from square_mission import MissionManager
from square_geometry import SquareGeometry
from square_predict import DelayedAxis
from square_score import score, zone_seconds, first_red, live_samples
from square_track import extract_scene_reference, generate_synthetic_wall


class ProjectedSquareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config("square.yaml")
        image = generate_synthetic_wall("square",640,640,flight=True)
        src = np.float32([[0,0],[639,0],[639,639],[0,639]])
        dst = np.float32([[12,5],[611,17],[633,634],[5,620]])
        cls.ref = extract_scene_reference(cv2.warpPerspective(
            image,cv2.getPerspectiveTransform(src,dst),(640,640)),cls.cfg)

    def setUp(self):
        self.geo = SquareGeometry(self.cfg,self.ref)
        self.ctrl_ref = self.geo.control_scene(self.ref)

    def test_plane_dimensions_and_perspective(self):
        g = self.geo
        np.testing.assert_allclose(g.ray(self.ref.corners_px),g.vertices,atol=.001)
        np.testing.assert_allclose(g.vertices,[[75,-60],[75,-210],[-75,-210],[-75,-60]])
        np.testing.assert_allclose(self.ctrl_ref.waypoints_px[0],[0,-60])
        np.testing.assert_allclose(self.ctrl_ref.waypoints_px[30::60],g.vertices)
        self.assertAlmostEqual(g.nominal,365.)
        for gap in (35,65,95):
            pts = [[0,0],[75,-135],[-72,-201],[3,-73]]
            np.testing.assert_allclose(g.position(g.pixels(pts,430-gap),430-gap),pts,atol=1e-6)
        self.assertAlmostEqual(g.position(self.ref.corners_px[1])[0],75*365/430,places=3)
        self.assertTrue(7 < g.red_margin(self.ref.red_mask) < 12)

    def test_depth_is_relative_rate_limited_and_freezes_on_invalid(self):
        g = self.geo
        for w,r in ((None,43),(43,None),(10,43),(np.nan,43)):
            self.assertFalse(g.update_depth(.1,w,r,True))
        self.assertFalse(g.update_depth(.1,42,43,False))
        self.assertAlmostEqual(g.distance,365.)
        for expected in (345.,385.):
            for i in range(150):
                old = g.distance
                self.assertTrue(g.update_depth(1/30,43*365/expected,43,True))
                self.assertLessEqual(abs(g.distance-old),25/30+1e-8)
            self.assertAlmostEqual(g.distance,expected,delta=.05)
        self.assertAlmostEqual(g.front_span(g.pixels([75,-135],365),43*1.035),43.)

    def test_true_distance_to_segments_including_outside_corner(self):
        g = self.geo
        np.testing.assert_allclose(g.error([[78,-214],[75,-60],[72,-64],[0,-210],[0,-55]]),
                                   [5,0,-3,0,5],atol=1e-5)

    def test_red_window_counts_bounce_and_excludes_alignment(self):
        samples = [(i/20,60-h,0,65,1,0,h)
                   for i,h in enumerate((50,54,50,58,60,60,60,60,50,25))]
        r = score(samples,0,.2,.35,self.geo,8.,self.cfg["square_zones"])
        self.assertAlmostEqual(r["red_start_s"],.025)
        self.assertAlmostEqual(r["score_duration_s"],.325)
        self.assertAlmostEqual(r["red_to_track_s"],.175)
        self.assertAlmostEqual(r["zone_track_in_pct"],100.)
        self.assertGreater(r["zone_all_far_s"],0.)
        for lift,end in ((None,.35),(0,None)):
            self.assertNotIn("score_duration_s",score(samples,lift,.2,end,self.geo,8.,self.cfg["square_zones"]))
        self.assertIsNone(first_red(samples[1:],0,self.geo,8.))
        self.assertIsNone(first_red([samples[0],*samples[3:]],0,self.geo,8.))

    def test_right_launch_matches_floor_handoff_and_first_red(self):
        from tello_driver import SimulatedTelloDriver
        from early_lap import EarlyLap
        cfg = deepcopy(self.cfg)
        apply_trial(cfg,"S16")
        g = SquareGeometry(cfg,self.ref)
        np.testing.assert_allclose(g.position(g.floor_target),[75.,-2.5],atol=.001)
        np.testing.assert_allclose(g.handoff_offset([75.,-80]),[0.,0.])
        np.testing.assert_allclose(g.handoff_offset([0.,-80]),[-75.,0.])
        sim = SimulatedTelloDriver(cfg)
        sim.early_lap = EarlyLap("S16")
        sim.configure_projection(g)
        sim.takeoff()
        self.assertEqual(sim.x_cm,75.)
        self.assertTrue(7 < g.red_margin(self.ref.red_mask,right=True) < 12)
        # Cross the bottom height outside the right edge. First contact later
        # happens from the side. Last sample is an unambiguous right-side join.
        samples = [(i/20,0,0,65,1,x,h) for i,(x,h) in enumerate(
            ((85,50),(85,55),(81,60),(75,75),(75,80)))]
        self.assertAlmostEqual(first_red(samples,0,g,8.,7.),.0875)
        r = score(samples,0,.12,.2,g,8.,cfg["square_zones"],7.)
        self.assertEqual(r["red_to_right_s"],.0625)
        self.assertNotIn("red_to_bottom_s",r)
        self.assertIsNone(first_red(samples[:2],0,g,8.))
        self.assertIsNone(first_red([samples[0],samples[3]],0,g,8.))
        miss = [(0,0,0,65,1,80,48),(.05,0,0,65,1,90,54)]
        self.assertIsNone(first_red(miss,0,g,8.))

    def test_time_weighting_unknown_and_equal_thresholds(self):
        series = [(0,2.5),(.08,2.5),(.28,-5),(.36,-5),(.56,3),(.64,3)]
        r = zone_seconds(series,0,.64)
        for field in ("in_s","near_s","far_s"):
            self.assertEqual(r[field],.08)
        self.assertEqual(r["unknown_s"],.4)
        self.assertEqual(r["in_pct"],12.5)
        self.assertEqual(zone_seconds([(0,-10),(.1,10)],0,.1)["in_pct"],25.)

    def test_predicted_coasting_stale_and_duplicate_positions_not_scored(self):
        row = dict(video_s="0",px_x="120",px_y="230",capture_age_ms="10")
        mixed = [row,dict(row,coasting="1"),dict(row,duplicate_frame="1"),
                 dict(row,capture_age_ms="155"),dict(row,px_y="")]
        self.assertEqual(len(live_samples(mixed,self.geo)),1)

    def test_rc_in_flight_changes_prediction_before_observed_velocity(self):
        a = DelayedAxis([.43,.51,.93,1.62,2.,0.],35,6,1.8,1,9)
        a.observe(0,0)
        a.remember(0,35)
        a.observe(.2,0)
        self.assertGreater(a.position,0)
        self.assertEqual(a.velocity,0)
        self.assertLess(a.drive(0,65),0)
        self.assertGreater(a.brake_cm,0)

    def test_turn_target_cannot_finish_a_lap(self):
        for name in SQUARE_PROFILES.values():
            cfg = deepcopy(self.cfg)
            apply_trial(cfg,name)
            m = MissionManager(cfg,self.ctrl_ref,1.)
            m.ascent_ref = 45
            m.start_mission()
            def step(p,repeated=False):
                out = m.step(1/30,p,span_px=45.,repeated=repeated)
                self.assertLessEqual(abs(out["rc"][0]),35)
                self.assertLessEqual(abs(out["rc"][2]),50)
                self.assertFalse(out["should_land"])
                return out
            w = self.ctrl_ref.waypoints_px
            np.testing.assert_allclose(w[m.entry_idx],[75,-80])
            for _ in range(15):
                out = step([75,-83])
            self.assertGreater(out["rc"][2],0)
            self.assertEqual(m.square.progress,0)
            self.assertEqual(m.square.count,0)
            np.testing.assert_allclose(m.square.anchor,[75,-83])
            np.testing.assert_allclose(m.square.goal,[75,-210])
            for p in w[40:91]:
                step(p)
            for _ in range(20):
                step([75,-210])
            self.assertEqual(m.square.leg,1)
            self.assertEqual(m.square.count,0)
            for p in np.vstack((w[91:],w[:31])):
                step(p)
            self.assertEqual(m.square.count,3)
            for p in w[31:40]:
                step(p)
            self.assertEqual(m.square.count,4)
            self.assertLess(m.square.progress,600.)
            self.assertEqual(step([75,-83],True)["phase"],MissionPhase.TRACKING)
            self.assertEqual(step([75,-83])["phase"],MissionPhase.LAND_ALIGN)
            self.assertAlmostEqual(m.square.progress,600.)
            np.testing.assert_allclose(step([75,-84])["target_px"],[75,-83])


if __name__=="__main__":
    unittest.main()
