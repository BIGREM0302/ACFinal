import unittest

import numpy as np
import cv2

from auto_calibrate import run_auto_calibration
from circle_geometry import CircleGeometry, board_matrix, _map
from circle_score import zone_seconds, evaluate
from config_loader import load_config
from field_profile import apply_trial
from field_session import command_for
from mission_manager import MissionManager
from tello_driver import SimulatedTelloDriver
from track_extractor import generate_synthetic_wall


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        apply_trial(self.cfg,"R8")
        self.frame = generate_synthetic_wall("theme1",640,600,field=True)
        self.scene = run_auto_calibration([self.frame],self.cfg,compute_roi=False).ref
        self.g = CircleGeometry.calibrate(self.cfg,self.scene,self.frame)

    def test_known_board_hits_and_inverse(self):
        g = self.g
        self.assertEqual(g.nominal,365)
        self.assertEqual(g.fit, "stripe+cross")
        p = g.path(4)
        np.testing.assert_allclose(p,[[0,-60],[75,-135],[0,-210],[-75,-135]],atol=1e-7)
        q = g.ray(g.pixels(p))
        np.testing.assert_allclose(q[:,0],[0,88.35616,0,-88.35616],atol=.001)
        np.testing.assert_allclose(q[:,1],[-51.09589,-139.45205,-227.80822,-139.45205],atol=.001)
        np.testing.assert_allclose(g.position(g.pixels(p,430))[:,1],
                                   [-67.55814,-131.22093,-194.88372,-131.22093],atol=.001)
        for d in (325,365,395,430):
            np.testing.assert_allclose(g.position(g.pixels(p,d),d),p,atol=1e-7)
        np.testing.assert_allclose(g.ray(g.pixels(g.foot)),g.foot,atol=1e-7)

    def test_projective_center_and_ellipse(self):
        h = board_matrix(((235,195),(360,300),0.),(238,193),75,135)
        np.testing.assert_allclose(_map(h,[0,-135]),[238,193])
        p = _map(h,self.g.path(120))
        np.testing.assert_allclose(np.linalg.norm((p-[235,195])/[180,150],axis=1),1.)
        self.frame[185:290,260:380] = 225
        g = CircleGeometry.calibrate(self.cfg,self.scene,self.frame)
        self.assertTrue(g.fit.endswith("affine"))

    def test_auto_roi_with_other_target(self):
        f = np.full((720,1280,3),213,np.uint8)
        cv2.rectangle(f,(42,120),(360,438),(30,30,200),46)
        f[30:630,415:1055] = self.frame
        r = run_auto_calibration([f],self.cfg,compute_roi=True)
        self.assertTrue(r.ok)
        x,y,w,h = r.roi
        self.assertAlmostEqual(r.ref.circle_params[0]+x,735,delta=2)
        g = CircleGeometry.calibrate(self.cfg,r.ref,f[y:y+h,x:x+w])
        meta = g.metadata(g.control_scene(r.ref,self.cfg),(h,w))
        self.assertGreater(meta["floor_margin_px"],10)
        self.assertGreater(meta["path_margin_px"],40)

    def test_adaptation_and_rejected_observations(self):
        g = self.g
        for width,fresh in ((None,True),(43,False),(np.nan,True),(56,True)):
            self.assertFalse(g.update_depth(.1,width,43,fresh))
        self.assertEqual(g.distance,365)
        for ratio in (365/345,365/385):
            for _ in range(180):
                prev = g.distance
                self.assertTrue(g.update_depth(1/30,43*ratio,43,True))
                self.assertLessEqual(abs(g.distance-prev),25/30+1e-8)
            self.assertAlmostEqual(g.distance,365/ratio,delta=.1)
        d = g.distance
        for _ in range(60):
            g.update_depth(.1,None,43,False)
        self.assertEqual(g.distance,d)

    def test_profiles_retain_gains_and_no_control_change_on_exact_path(self):
        cfg = load_config()
        apply_trial(cfg,"R8")
        for role,code in (("official","R10"),("backup","R8")):
            self.assertEqual(command_for("LIVE "+role,"test")[5],role)
            apply_trial(self.cfg,code)
            entry = dict(cfg["controller"]["right_entry"])
            if code == "R10":
                entry["right_roll_rc"] = 1.65
            self.assertEqual(dict(cfg["controller"],right_entry=entry),self.cfg["controller"])
            self.assertEqual(cfg["drone"],self.cfg["drone"])
            self.assertEqual(cfg["vision_track"],self.cfg["vision_track"])
            geo = CircleGeometry.calibrate(self.cfg,self.scene,self.frame)
            ref = geo.control_scene(self.scene,self.cfg)
            sim = SimulatedTelloDriver(self.cfg)
            sim.configure_projection(geo)
            self.assertEqual(sim.depth_ref_cm,365)
            self.assertAlmostEqual(sim.projected_span_px(),43,delta=1)
            self.assertEqual(sim.x_cm,sim.right_sim.x)
            self.assertAlmostEqual(sim.right_sim.plane_scale,365./430.)
            self.assertAlmostEqual(geo.front_span(geo.pixels([75,-135]),43*1.035),43)
            ctrl = MissionManager(self.cfg,ref,1.)
            ctrl.ascent_ref=43
            ctrl.start_mission()
            for _ in range(25):
                p = tuple(geo.position(geo.pixels(ref.waypoints_px[0])))
                out = ctrl.step(1/30,p,span_px=43.)
            self.assertFalse(out["should_land"])
            self.assertAlmostEqual(out["err_radial_cm"],0.,delta=.01)


class ZoneTests(unittest.TestCase):
    def test_strict_edges_and_coverage(self):
        for error,key in ((2.5,"in_s"),(-2.5,"in_s"),(2.51,"near_s"),
                          (4.999,"near_s"),(-5.,"far_s"),(5.,"far_s")):
            result = zone_seconds([(0,error),(.1,error)],.01,.09)
            self.assertEqual(result[key],.08)
            self.assertEqual(result["unknown_s"],0)

    def test_crossings_and_unknown(self):
        r = zone_seconds([(0,-10),(.1,10),(.1,1),(.4,5),(.5,5)],0,.5)
        self.assertEqual(r["in_s"],.025)
        self.assertEqual(r["near_s"],.025)
        self.assertEqual(r["far_s"],.15)
        self.assertEqual(r["unknown_s"],.3)
        self.assertEqual(r["longest_out_s"],.1)
        self.assertEqual(r["in_pct"],5.)
        self.assertEqual(zone_seconds([],0,2)["unknown_s"],2.)

    def test_sim_uses_truth_not_measured_error(self):
        cfg = load_config()
        cfg["project"]["dry_run"] = True
        mat = dict(video_s=[0,.1,.2,.3],phase_id=[1,2,2,4],
                   sim_signed_err_cm=[5.,5.,5.,5.],err_radial_cm=[0.]*4)
        r = evaluate(None,cfg,[],None,None,mat)
        self.assertEqual(r["zone_window"],"sim_handoff_to_end")
        self.assertEqual(r["zone_track_far_s"],.2)
        self.assertEqual(r["zone_all_in_pct"],0)
        self.assertEqual(r["zone_all_far_s"],.3)
        cfg["project"]["dry_run"]=False
        self.assertEqual(evaluate(None,cfg,[],.1,None,mat),{"zone_window":"incomplete"})


if __name__ == "__main__":
    unittest.main()
