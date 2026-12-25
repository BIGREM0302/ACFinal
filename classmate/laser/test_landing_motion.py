"""Last-segment regression tests. No camera or live driver."""
import unittest
import numpy as np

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
        self.assertEqual(set(PROFILES)-{"L67"},set(LASER_PROFILES.values()))  # L67 only to replay old logs
        self.assertFalse(PROFILES["L63"].landing_y)
        self.assertTrue(PROFILES["L65"].quick_pad)
        self.assertIn("landing_guard_rate",COLUMNS)
        self.assertIn("landing_speed_limit",COLUMNS)

    def test_signed_drift_slew_and_dropout(self):
        # L63 and L65 keep their limits; L66 has more pitch on purpose
        for k,slew,back in (("L63",22.,14),("L65",22.,14),("L66",60.,30)):
            for sign in (-1,1):
                r=make(k)
                old=0.
                for i in range(34):
                    cmd=step(r,i/30,52.+sign*4.)
                    self.assertLessEqual(abs(r.axis.u-old),slew/30+1e-6)
                    old=r.axis.u
                    self.assertTrue(-back<=cmd<=14)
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

    def pad_step(self,r,t,y,ground,speed=0.):
        """One frame of L66 at the height of the last hover: y = estimated distance error, ground = height below."""
        r.pos=r.D-[0.,20.]
        r.axis.ready,r.axis.y,r.axis.velocity=True,y,0.
        h=-r.pos[1]
        r.pad.log=Diagnostics(axis_y=y,axis_bias=0.,axis_speed=speed,range_s=t,
                              pad_surface_cm=ground+(110.-h)*y/r.c.board_cm)
        r.pad.log.axis_target=r.edges.update(r,t,.1)
        r.plan(t,r.pos,.08,True)

    def test_l66_lands_only_above_the_platform(self):
        r=make("L66")
        r.switch(0.,"ALIGN")
        for i in range(30):                         # centred by the size, but the range finder sees the floor
            self.pad_step(r,i*.1,0.,0.)
        self.assertIs(r.edges.over,False)
        self.assertFalse(r.land)
        r=make("L66")
        r.switch(0.,"ALIGN")
        for i in range(10):                         # far behind the centre, platform below: 4 flights of 25 Dec landed here
            self.pad_step(r,i*.1,17.,18.)
        self.assertFalse(r.land)
        for i in range(10,20):
            self.pad_step(r,i*.1,0.,18.)
            if r.land:
                break
        self.assertTrue(r.land)
        self.assertFalse(r.events["alignment_timeout"])

    def test_l66_never_hovers_for_ever(self):
        r=make("L66")
        r.switch(0.,"ALIGN")
        self.pad_step(r,7.9,20.,0.)
        self.assertFalse(r.land)
        self.pad_step(r,8.,20.,0.)
        self.assertTrue(r.land and r.events["alignment_timeout"])

    def test_l66_edges_give_the_centre(self):
        for direction in (-1.,1.):                  # crosses the edge while moving away from the platform
            r=make("L66")
            r.switch(0.,"ALIGN")
            for i in range(24):
                y=direction*i
                self.pad_step(r,i*.1,y,18. if i<12 else 0.)
            self.assertEqual(r.edges.found,1)
            self.assertLess(r.edges.centre*direction,2.)     # back towards the platform, not further away
            self.assertAlmostEqual(r.edges.centre,direction*(11.-14.),delta=3.)
        r=make("L66")                               # floor at the supposed centre: search on in the direction of travel
        r.switch(0.,"ALIGN")
        for i in range(30):
            self.pad_step(r,i*.1,max(0.,20.-2.*i)+r.edges.aim*(i>=10),0.)
        self.assertLess(r.edges.centre,-10.)
        self.assertFalse(r.land)

    def test_l67_waits_until_it_has_been_above_the_platform(self):
        r=make("L67")
        r.switch(0.,"ALIGN")
        aim=r.edges.centre-r.edges.slide
        self.assertGreater(aim,3.)                  # the known offset of the size estimate, not 0
        for i in range(20):                         # floor below: stay high, no LAND
            self.pad_step(r,i*.1,aim,0.)
        self.assertFalse(r.land or r.low)
        self.assertAlmostEqual(r.goal[1],r.D[1]-r.tune.wait_height)
        t=None
        for i in range(20,60):                      # platform below: go down, LAND only after the quiet time
            r.pos=r.D-[0.,26.]
            self.pad_step(r,i*.1,r.edges.aim,18.)
            if r.edges.over and t is None:
                t=i*.1
            if r.land:
                break
        self.assertTrue(r.land and r.low)
        self.assertGreaterEqual(i*.1-t,r.tune.dwell_s-.11)

    def test_l67_never_lands_while_climbing_or_without_radio(self):
        for case in ("climbing","radio"):
            r=make("L67")
            r.switch(0.,"ALIGN")
            for i in range(50):
                r.axes[1].velocity=-9. if case=="climbing" else 0.
                r.state_age=1. if case=="radio" else 0.
                self.pad_step(r,i*.1,r.edges.aim,18.)
            self.assertFalse(r.land,case)

    def test_l67_belief_moves_to_the_side_with_the_platform(self):
        for place in (0.,20.):                      # true centre in the coordinate of the size estimate
            r=make("L67")
            r.switch(0.,"ALIGN")
            for i in range(60):
                y=min(28.,i*.6)
                self.pad_step(r,i*.1,y,18. if abs(y-place)<14.5 else 0.)
                r.land=False
                r.phase="ALIGN"
            self.assertAlmostEqual(r.edges.centre,place,delta=5.)

    def test_l67_each_drone_has_its_own_offset(self):
        cfg,c,_,_=fixtures.scene(True,(3.,-5.))
        c.pad_ref=(dict(guard_px=37.,scale_px=52.),None)
        c.pad_status="PAD OK"
        a=[]
        for name in ("s_drone1","s_drone2",None):
            cfg["project"]["session_id"]=name
            a.append(Race(cfg,c,"L67").edges.centre)
        self.assertEqual(a,[10.,14.,10.])

    def test_l68_size_reference_follows_the_real_camera(self):
        """A camera at a known place, the drone 65 cm from the board: its width must give distance error 0."""
        from types import SimpleNamespace
        from depth_axis import FOCAL_PX, size_at_nominal
        for distance,height,tilt in ((430.,110.,0.),(458.,135.,.04),(400.,120.,-.05)):
            ct,st=np.cos(tilt),np.sin(tilt)
            turn=np.array([[1,0,0],[0,ct,-st],[0,st,ct]])
            place=np.array([[1,0,-10.],[0,-1,height],[0,0,distance]])
            roi=[360,0,608,720]
            m=np.array([[FOCAL_PX,0,640-roi[0]],[0,FOCAL_PX,360],[0,0,1.]])@turn@place@np.diag([1,-1,1])
            c=SimpleNamespace(roi=roi,gap_cm=65.,matrix=m)
            right=FOCAL_PX*17.7/(distance-65.)
            self.assertAlmostEqual(size_at_nominal(c,17.7,right*1.06),right,places=2)
        # A wrong board calibration stays close to the old reference
        c=SimpleNamespace(roi=roi,gap_cm=65.,matrix=m/m[2,2]@np.diag([3.,3.,1.]))
        self.assertEqual(size_at_nominal(c,17.7,48.),48.)

    def test_l68_starts_at_the_launch_place_and_has_no_drift_table(self):
        r=make("L68")
        self.assertEqual(r.depth_push,())
        self.assertEqual(r.deck_depth,r.c.deck_depth)
        self.assertLess(r.axis.scale,r.nominal_width)
        self.assertAlmostEqual(r.edges.centre,0.)
        for k in ("L63","L65","L66"):
            self.assertFalse(make(k).axis.absolute)

    def test_timeout_and_normal_land_use_original_pose(self):
        for code in ("L63","L65"):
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
