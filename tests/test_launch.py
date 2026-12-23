"""Synthetic launch geometry and scoring regression."""
import unittest
import numpy as np

from auto_calibrate import run_auto_calibration
from circle_geometry import CircleGeometry
from circle_score import simulated_lap
from config_loader import load_config
from field_profile import apply_trial
from track_extractor import generate_synthetic_wall


class LaunchTests(unittest.TestCase):
    def test_entry_and_placement(self):
        cfg = load_config()
        apply_trial(cfg,"R10")
        self.assertEqual(cfg["project"]["projection"], "width")
        frame = generate_synthetic_wall("theme1",640,600,field=True)
        scene = run_auto_calibration([frame],cfg,mode="theme1",known_cm=150.,compute_roi=False).ref
        geo = CircleGeometry.calibrate(cfg,scene,frame)
        ref = geo.control_scene(scene,cfg)
        x,z = ref.waypoints_px[0]
        self.assertAlmostEqual(x,50.)
        self.assertAlmostEqual(z,-79.0983,places=3)
        self.assertAlmostEqual(-z,cfg["project"]["launch"]["target_height_cm"])
        self.assertTrue(np.allclose(geo.radial(ref.waypoints_px),0))
        self.assertGreater(ref.waypoints_px[1,0],x)
        self.assertLess(ref.waypoints_px[1,1],z)

    def test_simulated_window_does_not_count_descent(self):
        samples = [(i/10,60-h,None,None,None,0,h) for i,h in enumerate([40,50,60,60,60,40])]
        self.assertEqual(simulated_lap(samples,None,135,75),{})
        r = simulated_lap(samples,.4,135,75)
        self.assertAlmostEqual(r["sim_red_lap_s"],.2945)
        self.assertNotIn("score_duration_s",r)
