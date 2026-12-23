"""Offline checks. No SDK, camera or network access."""
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import cv2 as cv
import numpy as np
import fixtures

from course import Course, setup
from race import Guide, Race, TRIALS
import flight
from bench import init_sim


def scene():
    return fixtures.scene()[:3]


class TestGuidance(unittest.TestCase):
    def setUp(self):
        self.cfg,self.c,self.bg=scene()

    def test_no_laser_no_progress(self):
        r=Race(self.cfg,self.c,"L1")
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
        r=Race(self.cfg,self.c,"L1")
        r.switch(0.,"GUIDE")
        r.guide.finished=True
        r.axes[0].position=self.c.C[0]
        for _ in range(5):
            r.plan(4,self.c.C,.033,False)
        self.assertEqual(r.phase,"GUIDE")

    def test_preflight_image_hints_do_not_launch(self):
        f=self.bg.copy()
        u,v=map(round,self.c.floor_target)
        f[v-25:v+25,u-86:u+86]=135
        self.assertIsNone(self.c.launch_center(f))
        cv.rectangle(f,(u-15,v-10),(u+35,v+10),(26,26,26),-1)
        np.testing.assert_allclose(self.c.launch_center(f),[u+10,v],atol=1)
        r=Race(self.cfg,self.c,"L14")
        r.placement=self.c.launch_center(f)
        flight.render(f,r,(None,None,False,None,0),"LIVE",0,{},False,30.)
        self.assertFalse(r.started)
        self.assertEqual(r.rc,(0,0,0,0))

    def test_pitch_lead_respects_reference_and_drops_stale_data(self):
        for code in ("L8","L13","L14"):
            r=Race(setup(),self.c,code)
            r.depth.depth_ref_w_px=r.deck_ref
            r.switch(0,"ALIGN")
            for i in range(27):
                w=r.deck_ref+(.35 if i>=16 else -.65)
                r.dock_feedback(i/30,1/30,r.depth._verified_width(w,True))
            self.assertEqual(r.dock_lead>0,code!="L8")
            self.assertLessEqual(r.dock_lead,.6)
            self.assertEqual(r.depth.depth_ref_w_px,r.deck_ref)
            self.assertFalse(r.land)
            r.dock_feedback(.91,1/30,None)
            self.assertEqual(r.dock_lead,0.)
            self.assertFalse(r.dock_samples)

    def test_follow_side_requires_observed_descent_and_clearance(self):
        c=self.c
        r=Race(self.cfg,c,"L14")
        r.switch(0,"GUIDE")
        for i in range(3):
            r.guide.observe(i/30,c.B)
        for i in range(1,12):
            r.guide.observe((i+2)/30,c.B+[-5*i,0])
        p=np.array([c.lo[0]-c.pad-8,c.lo[1]-5])
        r.plan(.6,p,.03,True)
        self.assertLessEqual(r.goal[1],p[1])
        self.assertFalse(r.fast_descent(p))
        for i in range(1,19):
            r.guide.observe(.6+i/30,c.B+[-55,5*i])
        r.plan(1.3,p,.03,True)
        self.assertGreater(r.goal[1],p[1])
        self.assertLessEqual(r.goal[1],max(q[1] for q in r.guide.path))
        self.assertLessEqual(r.goal[0],c.lo[0]-c.pad)
        self.assertFalse(r.fast_descent(p))
        r.goal=c.C.copy()
        self.assertTrue(r.fast_descent(c.C-[0,65]))
        self.assertFalse(r.fast_descent(c.C-[0,32]))
        self.assertFalse(r.land)

    def test_geometry(self):
        for q in [self.c.B,self.c.C,self.c.D,self.c.vertices[0]]:
            for d in [340,365,390]:
                np.testing.assert_allclose(q,self.c.position(self.c.pixels(q,d),d),atol=.001)
        self.assertGreater(self.c.margin,25)
        self.assertGreater(self.c.floor_margin,18)

    def test_light_beyond_board_and_guard_inside_roi(self):
        c=self.c
        frame=self.bg.copy()
        q=np.array([-103.,-191.])
        x,y=np.rint(c.pixels(q,c.board_cm)).astype(int)
        cv.circle(frame,(x,y),3,(155,230,110),-1)
        spot,_=c.spot(frame)
        np.testing.assert_allclose(spot,q,atol=.6)
        guide=Guide(c)
        for t in range(22):
            guide.observe(t/30.,c.B+[-min(73.,max(0,t-2)*5.),0])
        self.assertLess(guide.path[-1][0],-87.5)
        self.assertGreater(c.pixels(guide.path[-1])[0],45.)

    def test_deck_is_independent_of_launch_width(self):
        for code in TRIALS:
            for start in (51.2,56.0):
                cfg=setup()
                c=self.c
                c.distance=c.nominal
                r=Race(cfg,c,code)
                r.started=True
                r.depth.start_mission()
                r.depth.depth_ref_w_px=start
                r.switch(0,"GUIDE")
                px=c.pixels(c.B)
                for i in range(76):
                    r.update(i/30.,1/30.,None,0,(px,52.,True,None,0))
                self.assertAlmostEqual(r.depth.depth_ref_w_px,r.deck_ref)
                self.assertEqual(r.ascent_width,start)
                self.assertLess(r.rc[1],0)
                self.assertFalse(r.land)

    def test_early_or_missing_beam_never_triggers_alignment(self):
        for code in TRIALS:
            r=Race(setup(),self.c,code)
            r.switch(0.,"GUIDE")
            r.axes[0].position=self.c.C[0]
            for i in range(50):
                r.guide.observe(i,self.c.C)
                r.plan(i,self.c.C,.033,True)
            self.assertFalse(r.land)
            self.assertEqual(r.phase,"GUIDE")


    def test_identical_red_segment(self):
        from race import PROFILES
        for k in TRIALS:
            for attr in ("red_speed","arc_preview","red_limits","lead","up_trim_cm","arc_trim_cm"):
                self.assertEqual(getattr(PROFILES[k],attr),getattr(PROFILES["L11"],attr))

    def test_buffer_only_recent_light_no_auto_guide(self):
        r=Race(self.cfg,self.c,"L20")
        r.early_spots.extend([(0,self.c.B),(.05,self.c.B),(1.95,self.c.B)])
        r.switch(2.,"LIGHT B")
        self.assertFalse(r.guide.path)
        r.guide.observe(2.,self.c.B)
        self.assertTrue(r.guide.path)
        self.assertEqual(r.phase,"LIGHT B")
        r.plan(2.,self.c.B,.033,True)
        self.assertEqual(r.phase,"LIGHT B")
        r.plan(2.03,self.c.B,.033,True)
        self.assertEqual(r.phase,"GUIDE")

    def test_dropouts_no_phantom_c_or_black_shortcut(self):
        g=Guide(self.c,True)
        for i in range(30):
            g.observe(i/30,self.c.B+[0,min(85,max(0,i-2)*4)])
        self.assertLess(g.raw[-1][1],self.c.lo[1])
        g=Guide(self.c,True)
        for i in range(111):
            g.observe(i/30,fixtures.pen(self.c,i/30,False,2))
        g.observe(4.,self.c.C)
        g.observe(4.,self.c.C)
        self.assertFalse(g.finished)
        g.observe(4.3,self.c.C)
        self.assertFalse(g.finished)
        g.observe(4.33,None)
        g.observe(4.37,self.c.C)
        self.assertTrue(g.finished)

    def test_back_authority_is_directional_and_drops_on_loss(self):
        for code in TRIALS:
            for diff in (-5.,5.):
                r=Race(setup(),self.c,code)
                d=r.depth
                d.depth_ref_w_px=r.deck_ref
                r.switch(0,"GUIDE")
                for i in range(50):
                    r.dock_feedback(i/30,1/30,d._verified_width(r.deck_ref+diff,True))
                self.assertEqual(d.depth_output<-14.,diff<0 and code in ("L17","L20"))
                self.assertLessEqual(d.depth_output,14.)
                self.assertGreaterEqual(d.depth_output,-20.)
                r.dock_feedback(1.7,1/30,d._verified_width(None,False))
                self.assertEqual(d._compute_depth_u_y(),0.)
                self.assertEqual(r.dock.trim,0.)
                self.assertFalse(r.land)

    def test_dock_changes_only_after_c_and_retains_original_land_paths(self):
        for code in TRIALS:
            for timeout in (True,False):
                r=Race(setup(),self.c,code)
                r.switch(0,"GUIDE")
                self.assertEqual(r.axes[0].kp,r.tracking_kp)
                r.switch(1,"ALIGN")
                self.assertAlmostEqual(r.axes[0].kp/r.tracking_kp,.4 if code=="L20" else 1.)
                for i in range(90):
                    r.plan(1+i/30,self.c.D-[0,20.],1/30,not timeout)
                    if r.land:
                        break
                self.assertTrue(r.land)
                self.assertEqual(r.events["alignment_timeout"],timeout)
                if timeout:
                    self.assertAlmostEqual(r.events["LAND"],3.5)
                else:
                    self.assertLess(r.events["LAND"],1.25)


def video_loop(code,fast):
    """Synthetic board and pen through the camera-processing and recording loop."""
    cfg,c,bg=scene()
    d=init_sim(cfg,c)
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
            return True,fixtures.dot(bg.copy(),c,fixtures.pen(c,elapsed,fast))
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
        with patch.object(flight,"clock",lambda:cam.read_at),patch.object(flight,"render",hud), \
             patch.object(flight,"show",lambda image:32 if cam.step==1 else 255):
            flight.race_loop(cfg,None,c,bg,False,code,d,cam,rec,out)
        summary=json.loads((folder/"summary.json").read_text())
        assert summary["reason"]=="after_C"
        assert summary["events"]["GUIDE"]<summary["events"]["ALIGN"]<summary["events"]["LAND"]
        with (folder/"data.csv").open() as f:
            lines=list(csv.reader(f))
        assert all(len(row)==len(lines[0]) for row in lines)
        for file in ("raw.mp4","hud.mp4"):
            stream=cv.VideoCapture(str(folder/file))
            assert stream.isOpened() and stream.read()[0]
            assert stream.get(cv.CAP_PROP_FRAME_COUNT)==len(lines)-1
            stream.release()
        print("PASS synthetic pixels -> vision -> RC -> landing -> both videos / CSV",code,fast)


if __name__=="__main__":
    unittest.main()
