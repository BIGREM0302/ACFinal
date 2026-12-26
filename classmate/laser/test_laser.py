import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import cv2 as cv
import numpy as np
import fixtures

from race import Guide, Race, PROFILES
import flight


def scene():
    return fixtures.scene()[:3]


class TestGuidance(unittest.TestCase):
    def setUp(self):
        self.cfg,self.c,self.bg=scene()

    def test_pad_light_ignores_old_lighting_and_short_flash(self):
        from platform_marker import PadLight
        _,c,bg,_=fixtures.scene(True,(7.5,0.))
        light=PadLight()
        lit=bg.copy()
        u,v=map(round,c.marker.uv)
        lit[v+28:v+30,u-25:u+25,0]=255
        for i in range(48):
            light.observe(i/30,lit if i<5 or i==20 or i>34 else bg,c.marker)
            if i<=39:
                self.assertIsNone(light.confirmed)
        self.assertAlmostEqual(light.flash,20/30)
        self.assertAlmostEqual(light.confirmed,35/30)

    def test_no_laser_no_progress(self):
        r=Race(self.cfg,self.c,"L63")
        r.switch(0.,"GUIDE")
        r.axes[0].position=self.c.B[0]
        for i in range(600):
            r.guide.observe(i/30,None)
            r.plan(i/30,self.c.B,1/30,True)
        np.testing.assert_allclose(r.goal,self.c.B)
        self.assertFalse(r.land)
        self.assertEqual(r.phase,"GUIDE")

    def test_different_directions_and_loss(self):
        for direction in (-1,1):
            trail=Guide(self.c)
            for i in range(11):
                q=self.c.B+[direction*max(0,i-1)*2.,0]
                trail.observe(i/30,q)
            goal=trail.aim(self.c.B,40)
            self.assertGreater((goal[0]-self.c.B[0])*direction,15)
            trail.observe(4,None)
            self.assertEqual(trail.status,"RETURN TO LAST")
            np.testing.assert_allclose(goal,trail.aim(self.c.B,40))
            for j in range(10):
                trail.observe(5+j/30,self.c.C)
            self.assertFalse(trail.finished)
            np.testing.assert_allclose(goal,trail.aim(self.c.B,40))
            trail.observe(7,q)
            self.assertEqual(trail.status,"FOLLOW")

    def test_black_cut_rejected(self):
        g=Guide(self.c)
        for i in range(30):
            g.observe(i/30,self.c.B+[0,min(85,max(0,i-2)*4)])
        self.assertLess(g.raw[-1][1],self.c.lo[1])
        self.assertFalse(g.finished)

    def test_green_led_and_occlusion(self):
        self.assertIsNone(self.c.spot(self.bg)[0])
        m=self.bg.copy()
        x,y=np.rint(self.c.pixels(self.c.B,self.c.board_cm)).astype(int)
        cv.circle(m,(x,y),4,(100,255,100),-1)
        self.assertLess(np.linalg.norm(self.c.spot(m)[0]-self.c.B),1)
        self.assertIsNone(self.c.spot(m,(x-10,y-10,20,20))[0])

    def test_observation_required_at_C(self):
        r=Race(self.cfg,self.c,"L63")
        r.switch(0.,"GUIDE")
        r.guide.finished=True
        r.axes[0].position=self.c.C[0]
        for _ in range(5):
            r.plan(4,self.c.C,.033,False)
        self.assertEqual(r.phase,"GUIDE")

    def test_official_sim(self):
        video_loop("L63")

    def test_backup_sim(self):
        video_loop("L65")

    def test_new_sim(self):
        video_loop("L68")

    def test_next_safe_sim(self):
        video_loop("L69S")

    def test_next_fast_sim(self):
        video_loop("L69F")

    def test_next_ultra_sim(self):
        video_loop("L69U")

    def test_auto_safe_sim(self):
        video_loop("L70S")

    def test_auto_fast_sim(self):
        video_loop("L70F")

    def test_auto_ultra_sim(self):
        video_loop("L70U")

    def test_auto71_safe_sim(self):
        video_loop("L71S")

    def test_auto71_fast_sim(self):
        video_loop("L71F")

    def test_auto71_ultra_sim(self):
        video_loop("L71U")

    def test_own_version_sim(self):
        """profiles/my_laser.yaml: what the team changed there has to fly the whole course too."""
        self.assertNotIsInstance(PROFILES["MY"],str,PROFILES["MY"])
        video_loop("MY")

    def test_next_camera_view_sim(self):
        video_loop("L69F",True)


def video_loop(code,camera_view=False):
    """Synthetic board and pen through the camera-processing and recording loop."""
    cfg,c,bg,_=fixtures.scene(True,(3.,-5.))
    c.pad_ref=(dict(guard_px=37.,scale_px=55.55*c.deck_scale*c.nominal/c.refined_marker.depth_cm),None)
    c.pad_status="PAD OK"
    if camera_view:
        c.use_camera_view()
    d=flight.demo(cfg,c,code)
    class Reader:
        read_at=10.
        step=0
        origin=None
        travel=None
        def read(self):
            if self.step>=1200:
                raise AssertionError("Beam sequence did not finish")
            self.read_at=10.+self.step/30
            self.step+=1
            if self.origin is None:
                return True,bg.copy()
            elapsed=-1. if self.travel is None else self.read_at-self.travel
            return True,fixtures.dot(bg.copy(),c,fixtures.pen(c,elapsed,True))
    cam=Reader()
    def hud(frame,r,*args,**kwargs):
        if r.phase=="LIGHT B" and cam.origin is None:
            cam.origin=cam.read_at
        if r.phase=="GUIDE" and cam.travel is None:
            cam.travel=cam.read_at
        return real_render(frame,r,*args,**kwargs)
    real_render=flight.render
    with tempfile.TemporaryDirectory() as td:
        folder=Path(td)
        rec=flight.Recorder(folder,bg)
        rec.t0=10.
        out={}
        with patch.object(flight,"announce"),patch.object(flight,"clock",lambda:cam.read_at),patch.object(flight,"render",hud), \
             patch.object(flight,"show",lambda image:32 if cam.step==1 else 255):
            flight.race_loop(cfg,None,c,bg,False,code,d,cam,rec,out)
        summary=json.loads((folder/"summary.json").read_text())
        assert summary["reason"]=="after_C"
        assert summary["marker_used"] and summary["dense_lock"]
        assert summary["handoff_eligible_s"]==PROFILES[code].handoff_s
        assert summary["events"]["GUIDE"]<summary["events"]["ALIGN"]<summary["events"]["LAND"]
        with (folder/"data.csv").open() as f:
            lines=list(csv.reader(f))
        assert all(len(row)==len(lines[0]) for row in lines)
        for file in ("raw.mp4","hud.mp4"):
            stream=cv.VideoCapture(str(folder/file))
            assert stream.isOpened() and stream.read()[0]
            assert stream.get(cv.CAP_PROP_FRAME_COUNT)==len(lines)-1
            stream.release()
        if PROFILES[code].calm_land:
            # This simulation slides 5 cm to the board after LAND, the real flights of L68 did not: L69 aims at the middle
            assert max(abs(summary["dx_cm"]),abs(summary["depth_error_cm"]))<9.
        else:
            assert summary["whole_deck_est"]
        assert summary["red_unknown_s"] == 0
        print(f'{code} simulated touchdown {summary["sim_touchdown_est_s"]:.2f} s, '
              f'offset ({summary["dx_cm"]:.2f}, {summary["depth_error_cm"]:.2f}) cm')


if __name__ == "__main__":
    unittest.main()
