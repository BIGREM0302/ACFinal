"""Offline A-D dynamics using one fixed field scenario, independent of private logs."""
from collections import deque
from math import cos, radians, sin, tan

import numpy as np

from depth_axis import size_at_nominal
from race import PROFILES, launch_observer
from pad_control import Observation
from tello_driver import FieldVelocity, SimulatedTelloDriver


def demo(cfg, c, code):
    # Session 213306, flight 213803. Relative ascent and ToF every 100 ms.
    np.random.seed(3)
    d = SimulatedTelloDriver(cfg)
    d.configure_projection(c)
    d.rc_to_vel = 1.
    d.plant.axes = [(.40, .56, 1.70, 1.22, 1.38, -.65),
                    (.25, .20, .438, 1.90, .478, .27)]
    d.plant.left_rate = d.plant.turn_rate = [0.] * 3
    d.vx_filter = FieldVelocity(1.70 * .95, .40 + .055, .56, 1.22)
    d.vz_filter = FieldVelocity(.438, .25 + .035, .20, 1.90)
    d.span_product = 55.55 * c.deck_scale * c.nominal
    if PROFILES[code].drone_cm:
        d.span_product = size_at_nominal(c, PROFILES[code].drone_cm, 55.65 * c.deck_scale) * c.nominal
    d.plant.depth_rate = [1., -2., 2., 1., 0.]
    d.depth_wind_cm_s = 0.
    d.early_lap = launch_observer(code)
    d.plant.rng = np.random.default_rng(220304)
    scale = 51.25 / 51.197
    d.initial_drift = c.nominal * (scale - 1.)
    d.launch_x = (c.start_x + 2.678) * scale
    height = np.array([2.5, 2.2, 1.9, 1.6, 1.3, 1., .7, .5, 2.9, 9.5, 17., 26.2,
                       34.9, 43.7, 50.5, 57.2, 63., 67.2, 70.6, 73.2, 75.3, 76.5, 77.4])
    times = np.arange(len(height)) * .1
    ratio = 1. + (scale - 1.) * np.clip((times - .7) / .85, 0., 1.)
    d.plant.climb_s = times.tolist()
    d.plant.climb_cm = (110. + (height - 110.) * ratio).tolist()
    d.plant.tof = [10, 10, 10, 10, 10, 10, 10, 10, 12, 10, 17, 29, 38, 48, 54,
                   60, 65, 69, 74, 77, 80, 80, 81]
    d.plant.reply = 3.293
    d.drift_case = (-3.04, 23.57, 5.3, 0.)
    d.low_drift = 17.24
    d.release_shift = (-.35, .75 * .29 - .27 * 5.3)
    return d


def advance(driver,race,dt):
    leg={"UP1":0,"LEFT":1,"UP2":1,"RIGHT":2,"ARC":2,"LIGHT B":3,"GUIDE":3,"ALIGN":4}.get(race.phase,0)
    before,late,align,_=driver.drift_case
    driver.plant.depth_rate[3]=late if driver.y_cm>-178. else before
    if driver.y_cm>-120. and getattr(driver,"low_drift",None) is not None:
        driver.plant.depth_rate[3]=driver.low_drift
    driver.plant.depth_rate[4]=align
    x,z=driver.step_physics(dt=dt,leg=leg)
    if driver.takeoff_pending and not driver.is_flying:
        driver.depth_cm=race.c.nominal+driver.initial_drift*np.clip((driver.climb_clock-.7)/.85,0.,1.)
    return race.c.pixels([x,z],driver.depth_cm),driver.projected_span_px()


def touchdown(driver,c,marker=None):
    # Approximate observed 1.5-1.8 s from land send to touchdown at 40-45 cm.
    x,depth,h=driver.x_cm,driver.depth_cm,-driver.y_cm
    dt=1/30
    vx=driver.vx_filter.y
    vy=driver.vy_filter.y+driver.drift_case[2]
    ts=0.
    while h> -c.D[1]+2.5:
        vx*=np.exp(-dt/.32)
        vy*=np.exp(-dt/.35)
        x+=vx*dt
        depth+=(vy+driver.drift_case[3]*np.exp(-ts/1.5))*dt
        ts+=dt
        h-=dt*min(27.,max(0.,ts-.65)*95.)
    dx=x-(marker.right_cm if marker else c.D[0])
    dy=depth-(marker.depth_cm if marker else c.deck_depth)
    if hasattr(driver,"release_shift"):
        dx+=driver.release_shift[0]
        dy+=driver.release_shift[1]
    return ts,dx,dy


class FieldModel:
    """Optical feature bias and delayed telemetry. Truth stays in the simulator."""
    def __init__(self,r):
        self.shift=(r.D[0]-r.c.D[0], r.deck_depth-r.c.deck_depth)
        self.history=deque(maxlen=24)
        self.packet=None
        self.next=None

    def sample(self,d,c,t,width,guard_ref):
        h=-d.y_cm
        if h>156 or not width:
            return width,None
        k=3
        x=d.x_cm-c.D[0]-self.shift[0]
        y=d.depth_cm-c.deck_depth-self.shift[1]
        # Five static pad positions. Includes manual placement uncertainty.
        bias=.6*float(np.interp(y,(-10.,-5.,0.,5.,10.),(4.28,.40,0.,6.28,2.57)))
        bias+=2.2*sin(k*2.37)+1.55*sin(t*8.1+k)+.8*sin(47*t)
        observed=guard_ref*(c.deck_depth+self.shift[1])/(d.depth_cm+bias)
        quality=.73+.075*sin(2.6*t+k)
        o=Observation(observed,quality,width)
        if h>49:
            mix=min(1.,(h-49)/23)
            branch=1 if sin(19*t+2*k)>-.52 else 0
            o.guard*=1.+mix*(.099*branch-.004)
            o.quality=(1-mix)*o.quality+mix*(.615+.042*sin(t*9+k))
        pitch=round(2.5*sin(3*t+k)+1.2*sin(t*8))
        roll=round(1.8*sin(t*4-k))
        pitch_rad,roll_rad=map(radians,(pitch,roll))
        # A small footprint and mixed returns near either physical edge.
        lever=max(0.,h+c.D[1])
        extent=max(abs(x+lever*tan(roll_rad)),abs(y+lever*tan(pitch_rad)))
        fraction=np.clip(.5+(c.deck_half-extent)/6.,0.,1.)
        z=(h+c.D[1]*fraction)/(cos(pitch_rad)*cos(roll_rad))
        self.history.append((t,z,pitch,roll))
        if self.next is None:
            self.next=t
        if t+1.e-7>=self.next:
            stamp=self.next
            # Observed ~102 ms cadence, occasional longer gap. Relative
            # offsets bracket two optical fits, not known sensor latency.
            lag=.018
            period=.1005+.005*sin(17*stamp+k)
            self.next=max(t+.001,stamp+period)
            _,z,pitch,roll=min(self.history,key=lambda a:abs(a[0]-stamp+lag))
            rng=round(z+1.3*sin(6*stamp+k)+1.0*sin(k*2.3))
            self.packet=(stamp,rng,pitch,roll)
        o.tof_at,o.tof,o.pitch,o.roll=self.packet
        return width,o
