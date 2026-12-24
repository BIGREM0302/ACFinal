"""Last-segment regression tests. No camera or live driver."""
import unittest
import fixtures
from pad_control import COLUMNS, Diagnostics
from race import PROFILES, Race
from field_profile import LASER_PROFILES

DT=1/30


def make(code="L65", *, survey=True):
    cfg,c,_,_=fixtures.scene(True,(3.,-5.))
    if survey:
        c.pad_ref=(dict(guard_px=37.,scale_px=52.),None)
        c.pad_status="PAD OK"
    r=Race(cfg,c,code)
    r.depth.start_mission()
    r.depth.depth_ref_w_px=52.
    r.started=True
    r.last_valid=True
    r.switch(0,"UP1")
    r.pos=c.vertices[1].copy()
    return r


def step(r,t,width):
    r.pad.log=Diagnostics()
    s=r.depth._verified_width(width,True)
    r.axis.update(r,t,1/30,s,1.)
    r.rc=r.depth._map_xz_to_rc(0.,0.,r.depth._compute_depth_u_y())
    return r.rc[1]


class LandingTests(unittest.TestCase):
    def test_only_release_profiles(self):
        self.assertEqual(set(PROFILES),set(LASER_PROFILES.values()))
        self.assertFalse(PROFILES["L63"].landing_y)
        self.assertTrue(PROFILES["L65"].quick_pad)
        self.assertIn("landing_guard_rate",COLUMNS)
        self.assertIn("landing_speed_limit",COLUMNS)

    def test_signed_drift_slew_and_dropout(self):
        for k in PROFILES:
            for sign in (-1,1):
                r=make(k)
                old=0.
                for i in range(34):
                    cmd=step(r,i/30,52.+sign*4.)
                    self.assertLessEqual(abs(r.axis.u-old),22/30+1e-6)
                    old=r.axis.u
                    self.assertTrue(-14<=cmd<=14)
                self.assertGreater(sign*cmd,0)
                self.assertEqual(step(r,1.2,None),0)
                self.assertEqual(step(r,1.5,None),0)
                self.assertEqual(r.pad.log.axis_mode,"missing")
                self.assertEqual(r.axis.bias,0.)
                self.assertFalse(r.land)

    def test_reference_ramp_is_not_wind(self):
        r=make()
        r.depth.depth_ref_w_px=48.
        for i in range(60):
            r.axis.update(r,i/30,1/30,48.,i/59)
        self.assertAlmostEqual(r.axis.bias,0.)
        self.assertAlmostEqual(r.axis.projection_ref(1.)*r.c.nominal,52.*r.deck_depth)

    def test_x_does_not_push_a_left_return_further_left(self):
        r=make("L63")
        r.switch(0.,"ALIGN")
        ax=r.axes[0]
        ax.velocity,ax.pred_v,ax.drift,ax.speed=3.,2.,6.,-7.
        p=r.D-[0.,20.]
        for i in range(10):
            r.goal=p.copy()
            r.landing_motion.horizontal(r,1.+i*DT,DT,*p)
        self.assertTrue(-2.6<=r.pad.log.landing_x_shift< -1.)
        ax.velocity,ax.pred_v,ax.drift,ax.speed=-4.,-3.,-2.,4.
        r.goal=p.copy()
        r.landing_motion.horizontal(r,2.,DT,*p)
        self.assertEqual(r.pad.log.landing_x_shift,0.)

    def test_depth_sign_and_missing_data(self):
        r=make("L65")
        r.switch(0.,"ALIGN")
        r.pos=r.D-[0.,20.]
        r.depth._verified_width(52.,True)
        for sign in (-1,1):
            r.pad.log=Diagnostics(axis_speed=5.*sign,axis_bias=0.,axis_acc=0.,axis_y=sign)
            target=r.landing_motion.depth_target(r,1.,DT,True)
            self.assertLess(target*sign,0.)
            self.assertEqual(r.landing_motion.depth_target(r,1.+DT,DT,False),0.)
            self.assertEqual(r.landing_motion.y_trim,0.)
        r.pad.log=Diagnostics(axis_speed=-3.,axis_bias=0.,axis_acc=0.,axis_y=12.)
        self.assertEqual(r.landing_motion.depth_target(r,2.,DT,True),0.)
        r.axis.velocity=-17.
        r.axis.u=-16.
        r.pad.log.axis_speed=-16.
        self.assertGreater(r.landing_motion.depth_target(r,2.+DT,DT,True),0.)

    def test_guard_trend_needs_contiguous_reliable_frames(self):
        m=make("L65").landing_motion
        s=Diagnostics(pad_quality=.78,pad_weight=.25)
        for i in range(14):
            s.pad_guard_y=5.*i*DT
            rate=m.guard_rate(s,i*DT,45.)
        self.assertAlmostEqual(rate,5.)
        self.assertIsNone(m.guard_rate(s,1.,45.))
        s.pad_quality=.2
        self.assertIsNone(m.guard_rate(s,1.+DT,45.))
        self.assertFalse(m.guard)

    def test_quick_exit_waits_for_light_and_two_body_samples(self):
        r=make("L65")
        r.switch(0.,"GUIDE")
        c=r.c
        r.guide.path=[c.C.copy()]
        p=c.C-[0.,18.]
        r.plan(.2,p,DT,True)
        self.assertFalse(r.approach)
        r.guide.finished=True
        r.plan(.3,p,DT,True)
        self.assertTrue(r.approach and c.in_box(r.goal,c.C))
        self.assertEqual(r.phase,"GUIDE")
        r.plan(.4,c.C,DT,True)
        self.assertEqual(r.phase,"GUIDE")
        r.plan(.4+DT,c.C,DT,True)
        self.assertEqual(r.phase,"ALIGN")
        self.assertFalse(r.land)

    def test_height_lead_only_on_slow_high_approach(self):
        r=make("L65")
        r.switch(0.,"ALIGN")
        r.axes[1].position=-44.5
        p=r.D-[0.,28.]
        r.plan(.6,p,DT,True)
        self.assertGreater(r.pad.log.landing_z_lead,1.)
        self.assertEqual(r.goal[1],r.D[1]-20.)
        self.assertEqual(r.align,0.)
        r.axes[1].velocity=27.
        r.plan(.7,p,DT,True)
        self.assertEqual(r.pad.log.landing_z_lead,0.)
        r.axes[1].velocity=0.
        r.axes[1].position=r.goal[1]+1.
        r.plan(.8,p,DT,True)
        self.assertEqual(r.pad.log.landing_z_lead,0.)

    def test_timeout_and_normal_land_use_original_pose(self):
        for code in PROFILES:
            r=make(code)
            r.switch(0.,"ALIGN")
            r.c.distance=r.deck_depth
            for i in range(8):
                r.plan(i*DT,r.D-[0.,20.],DT,True)
            self.assertTrue(r.land)
            self.assertFalse(r.events["alignment_timeout"])
            r=make(code)
            r.switch(0.,"ALIGN")
            r.plan(2.49,r.D-[0.,30.],DT,True)
            self.assertFalse(r.land)
            r.plan(2.5,r.D-[0.,30.],DT,True)
            self.assertTrue(r.land and r.events["alignment_timeout"])


if __name__=="__main__":
    unittest.main()
