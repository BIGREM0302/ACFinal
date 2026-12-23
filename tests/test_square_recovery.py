"""Right launch regression, no network or camera."""
from copy import deepcopy
import unittest
import numpy as np

from config_loader import load_config
from early_lap import EarlyLap
from field_profile import SQUARE_PROFILES, apply_square_trial as apply_trial
from mission_manager import MissionPhase
from square_mission import MissionManager
from square_geometry import SquareGeometry
from square_track import extract_scene_reference, generate_synthetic_wall

RIGHT = tuple(SQUARE_PROFILES.values())


class Recovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=load_config("square.yaml")
        scene=extract_scene_reference(generate_synthetic_wall("square",640,640,flight=True),cls.cfg)
        cls.ref=SquareGeometry(cls.cfg,scene).control_scene(scene)

    def manager(self,code):
        cfg=deepcopy(self.cfg)
        apply_trial(cfg,code)
        m=MissionManager(cfg,self.ref,1.)
        m.ascent_ref=50.
        m.start_mission()
        for _ in range(6):
            m.step(1/30,[75.,-81.],50.)
        self.assertEqual(m.phase,MissionPhase.TRACKING)
        return m

    def test_s4_width_trace_and_return_to_reference(self):
        for code in RIGHT:
            m=self.manager(code)
            for i in range(60):
                out=m.step(1/30,[75,-82-i],min(71.,61.+i*.5),
                           span_issue="width_out_of_range",width_confirmed=True)
                self.assertFalse(out["should_land"])
                self.assertLessEqual(abs(out["rc"][1]),14)
                self.assertEqual(out["square_sample"],1)
                if i>12:
                    self.assertGreater(out["rc"][1],0)
            self.assertGreater(m.square.progress,58)
            self.assertEqual(m.width_mode,"recover")
            for _ in range(60):
                out=m.step(1/30,[75,-142],50.)
            self.assertEqual(m.depth_ref_w_px,50.)
            self.assertEqual(m.width_mode,"normal")
            self.assertLessEqual(abs(out["rc"][1]),1)

    def test_opposite_side_recovers_in_opposite_direction(self):
        m=self.manager("S16")
        for _ in range(30):
            out=m.step(1/30,[75,-95],37.,width_confirmed=True)
        self.assertLess(out['rc'][1],0)
        self.assertEqual(m.width_mode,"recover")

    def test_missing_width_does_not_invalidate_good_xy(self):
        m=self.manager("S18")
        for i,w in enumerate([None,68.,39.,71.,39.,70.,None,65.,None,70.]*3):
            out=m.step(1/30,[75,-82-i],w,width_confirmed=True)
            self.assertEqual(out['rc'][1],0)
            self.assertFalse(out['should_land'])
        self.assertGreater(m.square.progress,28)
        for i in range(20):
            out=m.step(1/30,[75,-112],70.,width_confirmed=False)
            self.assertEqual(out["rc"][1],0)
        self.assertFalse(m.depth_valid)

    def test_stale_coast_duplicate_and_lost_cannot_advance(self):
        for code in RIGHT:
            m=self.manager(code)
            for issue in ("tracking_lost","camera_stale","telemetry_stale"):
                out=m.step(1/30,[75,-120],70.,span_issue=issue,width_confirmed=True)
                self.assertEqual(out['rc'],(0,0,0,0))
                self.assertFalse(out["should_land"])
            m.step(1/30,[75,-150],70.,repeated=True,width_confirmed=True)
            m.step(1/30,None,None)
            self.assertAlmostEqual(m.square.progress,0.)
            self.assertEqual(m.square.count,0)
            self.assertNotEqual(m.width_mode,'recover')

    def test_high_climb_consensus(self):
        for code in RIGHT:
            p=EarlyLap(code)
            p.begin(0.)
            for i in range(16):
                t=2.2+i/30
                if i%3==0:
                    p.state(t,dict(h=50,tof=94+i//6,pitch=1,roll=0))
                p.claim(t,t-.01,[1.,-14.-i/6],50.,50.)
            self.assertIsNotNone(p.claimed_at)
            if p.claimed_at:
                self.assertGreaterEqual(p.claimed_at,2.5)

    def test_extra_pitch_is_local_bounded_and_requires_confirmation(self):
        for code,leg,confirmed in (("S16",3,True),("S18",1,True),("S18",3,False),
                                   ("S18",3,True)):
            for sign in (-1,1):
                m=self.manager(code)
                m.square.leg=leg
                offsets=[]
                for j in range(18):
                    m.step(1/30,[75,-85],50.+sign*j*.17,width_confirmed=confirmed)
                    offsets.append(m.bottom_advance*sign)
                    self.assertLessEqual(abs(m.bottom_advance),.016)
                    self.assertLessEqual(abs(m.depth_output),14.)
                self.assertEqual(max(offsets)>0,leg==3 and code!="S16" and confirmed)
                m.step(1/30,[75,-85],53.,repeated=True,width_confirmed=True)
                self.assertEqual(m.bottom_advance,0.)

    def test_apex_is_isolated_and_requires_agreement(self):
        def apex(code,x=0.,dz=0.,tof=102,drop=0.):
            p=EarlyLap(code)
            p.begin(0.)
            for i in range(16):
                t=2.16+i/30
                if i%3==0:
                    p.state(t,dict(h=40,tof=tof,pitch=0,roll=0))
                p.claim(t,t-.01,[x,-19.+dz+i*drop],50.,50.)
            return p
        for code in RIGHT:
            p=apex(code)
            self.assertEqual(p.apex_used,code=="S18")
            self.assertEqual(p.claimed_at is not None,code=="S18")
        self.assertGreaterEqual(apex("S18").claimed_at,2.50)
        for params in (dict(x=3.),dict(dz=4.),dict(tof=104),dict(drop=.14)):
            self.assertIsNone(apex("S18",**params).claimed_at)
