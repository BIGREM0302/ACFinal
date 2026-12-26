"""Laser course feedback. The only source of B-C targets is Guide.observe."""
import math
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np
import yaml

from course import Course
from depth_axis import DepthAxis, WideDepthAxis, size_at_nominal
from landing_motion import LandingMotion
from pad_control import PadControl
from pad_edges import FrontEdgeBelief, PadBelief, PadEdges
from red_line import RedLine
from early_lap import EarlyLap
from quick_start import QuickStart
from mission_manager import MissionPhase
from square_mission import MissionManager
from square_predict import DelayedAxis
from square_track import SceneReference


@dataclass(frozen=True)
class Profile:
    red_speed: tuple = (81., 59.)
    red_limits: tuple = (41, 57)
    lead: float = 6.
    up_trim_cm: float = 3.5
    arc_preview: float = 36.
    arc_trim_cm: tuple = (2., 5.)
    light_speed: tuple = (83., 56.)
    light_limits: tuple = (43, 56)
    preview: float = 62.
    guide_kp_scale: float = 1.34
    side_rate: float = 66.
    side_limit: int = 64
    descent_limit: int = 62
    handoff_s: float = 2.10
    blend_at: str = "UP2"
    blend_s: float = 3.
    deck_px: float = 55.65
    back_limit: float = 18.
    dock_speed: float = 30.
    align_x_kp_scale: float = .75
    landing_y: bool = False
    quick_pad: bool = False
    # L66: enough pitch to win against the drift, and LAND only when the drone is above the platform
    pitch_back: float = 0.          # 0 = limits of L63 (14 to the board, 18 back)
    pitch_forward: float = 0.       # only in GUIDE and ALIGN, 14 before that
    pitch_slew: float = 0.
    careful_land: bool = False
    align_max_s: float = 0.
    # L67: aim at the true centre, stay higher until the platform is below, LAND only after a quiet moment above it
    steady_land: bool = False
    pad_offset_cm: tuple = (0., 0.)   # drone 1, drone 2: how much nearer to the board the size estimate reads there
    pad_slide_cm: float = 0.          # movement to the board between LAND and touchdown
    dwell_s: float = .3               # platform seen without a break before LAND
    wait_height: float = 20.          # above the platform, until the range finder sees it
    low_height: float = 20.           # above the platform before LAND; the firmware itself stays about 30 cm above it
    low_tolerance: float = 7.
    rest_cm: tuple = (3.,6.)          # allowed error of the predicted resting place, normal and after a while
    land_speed: float = 9.
    corner_push_cm: float = 0.        # first bar: aim beyond the corner, or the drone crawls into it with 20 cm/s
    # Expected drift to the board (+) [cm/s]: first bar, left from B, descent, above the platform. One row for each drone
    depth_push: tuple = ()
    # L68: distance from the real width of the drone and the real place of the camera, see depth_axis.size_at_nominal
    drone_cm: float = 0.
    far_side_growth: float = 0.       # the drone looks wider by this part on the left side (C, platform)
    pad_sigma_cm: float = 5.          # how well the place of the platform is known before the range finder sees it
    wake_start: bool = False          # first bar: the drone ignores commands for about 0.5 s, do not count them
    # L69: the clock stops in C, the landing has 20 s after that. Three paces: S = as L68, F = fast, U = ultra
    pace: str = ""
    wide_depth: bool = False          # distance control that also works far from the line, see depth_axis.WideDepthAxis
    flow_B: bool = False              # do not stop in B when the pointer already shows the way on
    light_memory_s: float = 1.2       # light in B this long before the drone comes still counts, it covers the dot itself
    red_line: dict = None             # speeds of the path controller for the red section, None = corner by corner as L68
    corner_lead_cm: float = 4.        # corner above the black block: how much of the expected way counts as flown
    speed_C: tuple = (50., 36.)       # above C [cm/s]: distance to the board settled, not settled
    quick_start: bool = False         # commands from 2.2 s after the take-off on, whatever the height, see quick_start.py
    calm_land: bool = False           # stand still above the middle of the platform before LAND, less strict only after a while
    # L70: use the camera pose (right, height, distance) decomposed from board calibration instead of hardcoded 0/110/430
    auto_camera_pose: bool = False
    strict_land_pos: bool = False     # also require actual position (not only velocity-predicted rest) within rest_cm
    probe_front_edge: bool = False    # actively touch the near-camera edge with ToF in ALIGN, then return +14.5 cm
    # L71: arc crown depression [cm] passed to RedLine (4.0 = L69/L70 legacy; 0.0 = follow true arc centreline)
    arc_crown_cm: float = 4.0


PROFILES = {"L63": Profile(), "L65": Profile(landing_y=True, quick_pad=True),
            "L66": Profile(pitch_back=30., pitch_forward=24., pitch_slew=60., careful_land=True, align_max_s=8.),
            "L67": Profile(pitch_back=30., pitch_forward=24., pitch_slew=60., careful_land=True, align_max_s=9.,
                           steady_land=True, pad_offset_cm=(10., 14.), corner_push_cm=8., pad_slide_cm=5., dwell_s=.3, wait_height=34.,
                           low_height=26., low_tolerance=10., rest_cm=(4.,7.), land_speed=9., wake_start=True,
                           # As flown on 2026-12-25 from 20:38 to 20:49 (10 flights). Measured with the old, wrong distance
                           depth_push=((9.,-3.,12.,0.), (9.,-9.,9.,-7.))),
            "L68": Profile(pitch_back=30., pitch_forward=24., pitch_slew=60., careful_land=True, align_max_s=9.,
                           steady_land=True, corner_push_cm=8., pad_slide_cm=5., dwell_s=.3, wait_height=34.,
                           low_height=26., low_tolerance=10., rest_cm=(4.,7.), land_speed=9., wake_start=True,
                           drone_cm=17.7, far_side_growth=.025, pad_sigma_cm=9.)}
# L69 = L68 with an earlier start, the red section flown by the path controller of the laps, the distance control repaired
# and a calm landing. The paces F and U also fly faster and do not stop above B.
PROFILES["L69S"] = replace(PROFILES["L68"], pace="SAFE", quick_start=True, handoff_s=2.2, wide_depth=True, light_memory_s=4.,
                           calm_land=True, pad_slide_cm=-1., dwell_s=.8, rest_cm=(3.,5.), land_speed=6., align_max_s=11.,
                           red_line=dict(cruise_vx_cm_s=50., climb_cm_s=46., descent_cm_s=30., accel_tangent_cm_s2=70.,
                                         accel_corner_cm_s2=70., finish_speed_cm_s=40., launch_speed_cm_s=55., path_smooth_cm=4.,
                                         rc_limits=dict(max_x=50, max_z_up=68, max_z_down=45)))
PROFILES["L69F"] = replace(PROFILES["L69S"], pace="FAST", flow_B=True, corner_lead_cm=12., guide_kp_scale=1.7, light_limits=(52,56),
                           speed_C=(58.,44.),
                           red_line=dict(cruise_vx_cm_s=62., climb_cm_s=56., descent_cm_s=30., accel_tangent_cm_s2=90.,
                                         accel_corner_cm_s2=90., finish_speed_cm_s=46., launch_speed_cm_s=70., path_smooth_cm=4.5,
                                         rc_limits=dict(max_x=62, max_z_up=84, max_z_down=50)))
PROFILES["L69U"] = replace(PROFILES["L69F"], pace="ULTRA", descent_limit=70, side_limit=70, side_rate=72.,
                           red_line=dict(cruise_vx_cm_s=78., climb_cm_s=64., descent_cm_s=30., accel_tangent_cm_s2=130.,
                                         accel_corner_cm_s2=130., finish_speed_cm_s=50., launch_speed_cm_s=80., path_smooth_cm=5.,
                                         rc_limits=dict(max_x=76, max_z_up=96, max_z_down=50)))
# L70 = L69 (S / F / U) with automatic camera pose + active near-camera front-edge probe + calm landing
# L70F / L70U also speed up the laser-guided B->C segment horizontally and near C (vertical descent kept <= 70 RC).
PROFILES["L70S"] = replace(PROFILES["L69S"], auto_camera_pose=True, pad_slide_cm=0.5, land_speed=4.5,
                           strict_land_pos=True, probe_front_edge=True, align_max_s=13.5)
PROFILES["L70F"] = replace(PROFILES["L69F"], auto_camera_pose=True, pad_slide_cm=0.5, land_speed=4.5,
                           strict_land_pos=True, probe_front_edge=True, align_max_s=13.5,
                           light_limits=(68, 62), light_speed=(98., 64.), side_rate=72., side_limit=70,
                           descent_limit=68, speed_C=(68., 52.), preview=72., guide_kp_scale=2.0, corner_lead_cm=16.)
PROFILES["L70U"] = replace(PROFILES["L69U"], auto_camera_pose=True, pad_slide_cm=0.5, land_speed=4.5,
                           strict_land_pos=True, probe_front_edge=True, align_max_s=13.5,
                           light_limits=(74, 66), light_speed=(105., 68.), side_rate=76., side_limit=70,
                           descent_limit=70, speed_C=(72., 56.), preview=76., guide_kp_scale=2.2, corner_lead_cm=18.)
# L71 = L70 with the 4 cm downward arc depression removed (fixes inside-arc red-line clips)
PROFILES["L71S"] = replace(PROFILES["L70S"], arc_crown_cm=0.0)
PROFILES["L71F"] = replace(PROFILES["L70F"], arc_crown_cm=0.0)
PROFILES["L71U"] = replace(PROFILES["L70U"], arc_crown_cm=0.0)
MY_FILE = Path(__file__).resolve().parents[2]/"profiles"/"my_laser.yaml"


def own_version(file=MY_FILE):
    """The team's own version "MY": a version of above with the numbers of profiles/my_laser.yaml. Text = what is wrong there."""
    try:
        d = yaml.safe_load(file.read_text(encoding="utf8")) or {}
        base = PROFILES[d.pop("base", "L69F")]
        if d.get("red_line") and base.red_line:
            d["red_line"] = {**base.red_line, **{k:float(v) if not isinstance(v,dict) else v for k,v in d["red_line"].items()}}
            unknown = set(d["red_line"])-set(PROFILES["L69F"].red_line)
            if unknown:
                raise ValueError(f"red_line: {sorted(unknown)}")
        else:
            d.pop("red_line", None)
        kinds = {k:type(getattr(base, k)) for k in d}
        return replace(base, pace="OWN", **{k:v if k=="red_line" else kinds[k](v) for k,v in d.items()})
    except (OSError, yaml.YAMLError, AttributeError, KeyError, TypeError, ValueError) as e:
        return f"profiles/{file.name}: {type(e).__name__} {e}"


PROFILES["MY"] = own_version()
PLACEMENT_SHIFT_CM=-2.


def launch_observer(code):
    # Isolated to this driver instance. Preserve S16 image, ToF, attitude,
    # duration and freshness checks as well as the normal SDK reply path.
    if PROFILES[code].quick_start:
        return QuickStart(PROFILES[code].handoff_s)
    observer=EarlyLap("S16")
    observer.delay=PROFILES[code].handoff_s
    return observer


class Guide:
    """Causal trail. Discard unverified gaps; never interpolate through the obstacle."""
    def __init__(self,course):
        self.c=course
        self.rejoins=0
        self.vote_at=-math.inf
        self.last_c=None
        self.raw=[]
        self.path=[]
        self.index=0
        self.last=-math.inf
        self.status="NEED B"
        self.finished=False
        self.votes=0
        self.arrivals=0

    def observe(self,t,q):
        c=self.c
        if self.finished:
            return
        if q is None:
            if t-self.last>.35:
                self.status="RETURN TO LAST" if self.path else "NEED B"
                self.arrivals=0
                self.votes=0
            return
        if not self.path:
            if not 0<t-self.vote_at<=.16:
                self.votes=0
            self.vote_at=t
            self.votes=self.votes+1 if c.in_box(q,c.B) else 0
            if self.votes<2:
                return
        else:
            prev=self.raw[-1]
            d=np.linalg.norm(q-prev)
            if d>min(32.,11.+300*(t-self.last)):
                self.status="RETURN TO LAST"
                return
            # No chord through the actual black region, even across a dropped frame.
            samples=prev+(q-prev)*np.linspace(0,1,10)[:,None]
            if np.any(np.all((samples>=c.lo)&(samples<=c.hi),axis=1)):
                self.status="RETRACE"
                return
        if self.last_c is not None:
            if not 0<t-self.last<=.16 or np.linalg.norm(q-self.last_c)>6.:
                self.arrivals=0
        self.last=t
        self.status="FOLLOW"
        self.arrivals=self.arrivals+1 if c.in_box(q,c.C) else 0
        self.last_c=q.copy() if self.arrivals else None
        self.finished=self.arrivals>=2
        if self.finished:
            self.status="C SEEN"
        if self.path and not self.finished and np.linalg.norm(q-self.raw[-1])<3.:
            return
        # Expand each observed point away from the nearest face/corner.
        # The sign is measured, never prescribed. No board-edge clamp.
        self.raw.append(q.copy())
        normal=q-np.clip(q,c.lo,c.hi)
        dist=np.linalg.norm(normal)
        target=q+normal*max(0.,(c.pad+9.)/max(dist,.1)-1.)
        target[0]=np.clip(target[0],*c.light_limits)
        target[1]=max(target[1],c.B[1])
        if self.finished:
            target=.25*q+.75*c.C
        self.path.append(target)

    def aim(self,p,preview,predicted_x=None,lead=4.):
        if not self.path:
            return self.c.B.copy()
        c=self.c
        # Drop samples already traversed, smoothing hand jitter by local lookahead.
        if np.linalg.norm(self.path[self.index]-p)>20:
            # A pen reversal near B can leave the cursor behind the aircraft
            # after lookahead. Advance only to a recorded point already reached
            # on the same clear side. No jump across the black rectangle.
            for j in range(self.index+1,min(self.index+25,len(self.path))):
                q=self.path[j]
                if np.linalg.norm(q-p)>11:
                    continue
                gap=np.maximum(c.lo-np.maximum(p,q),np.minimum(p,q)-c.hi)
                if gap.max()>=c.pad:
                    self.index=j
                    self.rejoins+=1
                    break
        while self.index+1<len(self.path):
            cur,nxt=self.path[self.index:self.index+2]
            if np.linalg.norm(cur-p)>9 and np.linalg.norm(nxt-p)>np.linalg.norm(cur-p):
                break
            self.index+=1
        # For longer lookahead allow the queued horizontal input to bring
        # the guards clear during throttle latency. Keep measured clearance.
        start=p.copy()
        if preview>40 and predicted_x is not None:
            start[0]+=np.clip((predicted_x-p[0])*(.5 if lead<=4. else 1.),-lead,lead)
        end=self.index
        for j in range(self.index+1,min(self.index+45,len(self.path))):
            q=self.path[j]
            if np.linalg.norm(q-p)>preview:
                break
            samples=start+np.linspace(.1,1.,10)[:,None]*(q-start)
            gap=np.maximum(c.lo-samples,samples-c.hi).max(axis=1)
            if gap.min()<c.pad+1 and gap.min()<gap[0]-.1:
                break
            end=j
        target=self.path[end].copy()
        # Suppress corner cutting while the lateral axis is still spooling up.
        upper=c.lo[1]-c.pad-5
        lower=c.hi[1]+c.pad+2
        side=np.maximum(c.lo[0]-start[0],start[0]-c.hi[0])
        if upper<=p[1]<lower and side>=c.pad+1:
            # An inward flick of the pen below the block used to truncate
            # vertical preview. Keep X on the measured side until clear,
            # taking Z only from contiguous, already observed descent samples.
            sign=-1 if p[0]<c.lo[0] else 1
            edge=c.lo[0] if sign<0 else c.hi[0]
            if sign*(p[0]-edge)>=c.pad+1:
                for q in self.path[end+1:end+45]:
                    if q[1]<target[1]-3 or abs(q[0]-edge)>preview or sign*(q[0]-edge)<0:
                        break
                    candidate=np.array([edge+sign*max(c.pad+7,sign*(q[0]-edge)),q[1]])
                    if np.linalg.norm(candidate-p)>preview:
                        break
                    if q[1]>target[1]:
                        target=candidate
        if p[1]<lower and target[1]>upper:
            if side<c.pad+1 and p[1]<c.lo[1]:
                target[1]=min(upper,target[1])
            if side>0 and p[1]>=upper-6:
                if p[0]<c.lo[0]:
                    target[0]=min(target[0],c.lo[0]-c.pad-7)
                elif p[0]>c.hi[0]:
                    target[0]=max(target[0],c.hi[0]+c.pad+7)
        return target


class PatientGuide(Guide):
    """L69: a drone in front of B covers the dot. When it comes out right beside B, the way starts there too."""
    def observe(self,t,q,body=None):
        c=self.c
        if (not self.path and q is not None and body is not None and c.in_box(body,c.B)
                and not c.in_box(q,c.B) and np.linalg.norm(q-c.B)<30.):
            self.votes=self.votes+1 if 0<t-self.vote_at<=.16 else 1
            self.vote_at=t
            if self.votes>=4:
                self.raw.append(c.B.copy())
                self.path.append(c.B.copy())
                self.last=t
            return
        super().observe(t,q)


class Race:
    def __init__(self,cfg,c:Course,code):
        self.c,self.code,self.tune=c,code,PROFILES[code]
        # Reuse the S16 depth observer, RC mapping and asynchronous handoff.
        # Its square waypoint planner is never stepped.
        corners=np.array([[75,-60],[75,-210],[-75,-210],[-75,-60]],float)
        self.depth=MissionManager(cfg,SceneReference(corners,corners,None,[]),1.)
        opt=cfg["controller"]["square"]["predict"]
        lim=cfg["drone"]["rc_limits"]
        self.axes=[DelayedAxis(opt["model"][i],lim[key],opt["kp"][i],opt["damping"][i],
                              opt["brake"][i],opt["smooth"][i])
                   for i,key in enumerate(("max_x","max_z"))]
        self.guide=PatientGuide(c) if self.tune.wide_depth else Guide(c)
        self.tracking_kp=self.axes[0].kp
        self.early_spots=deque(maxlen=150 if self.tune.light_memory_s>1.2 else 50)
        self.buffered=0
        self.approach=False
        self.transit=False
        self.phase="WAIT"
        self.goal=c.vertices[1].copy()
        self.pos=None
        self.seen_B=self.seen_C=0
        self.align=0.
        self.events={}
        self.limits=cfg["controller"]["landing_align"]
        self.rc=self.rc_sent=(0,0,0,0)
        self.state_age=0.       # of the last telemetry packet [s]
        self.land=False
        self.last_valid=False
        self.speed=(0,0)
        self.started=False
        self.placement=None
        self.body_in_background=False
        self.ascent_width=None
        self.D=c.D.copy()
        self.marker=c.refined_marker
        # HUD only: prior field mark about 7 cm nearer the camera than D.
        # A, the control target, and scoring stay in board coordinates.
        self.placement_target=c.pixels([c.start_x+PLACEMENT_SHIFT_CM,-2.5],c.nominal-7.)
        self.deck_depth=c.deck_depth
        self.nominal_width=self.tune.deck_px*c.deck_scale
        if self.marker:
            self.D[0]=self.marker.right_cm
            self.deck_depth=self.marker.depth_cm
        if self.tune.drone_cm:
            if not (self.tune.auto_camera_pose and self.marker):
                # L68/L69 assume camera_height=110 cm: keep 65 cm from the board and move H along its ray.
                # L70 has the true camera pose, so marker.depth_cm gives the real 3D platform depth.
                if self.marker:
                    self.D[0]=c.foot[0]+(self.D[0]-c.foot[0])*c.deck_depth/self.deck_depth
                self.deck_depth=c.deck_depth
        self.deck_ref=self.nominal_width*(c.deck_depth/self.deck_depth)
        self.pad=PadControl(self)
        if self.tune.drone_cm:
            nom_px=size_at_nominal(c,self.tune.drone_cm,self.deck_ref)
            self.pad.scale=nom_px*(c.nominal/self.deck_depth) if self.tune.auto_camera_pose else nom_px
        self.landing_motion=LandingMotion()
        self.axis=(WideDepthAxis if self.tune.wide_depth else DepthAxis)(self,cfg)
        self.edges=None
        two=str(cfg["project"].get("session_id") or "").endswith("drone2")
        self.depth_push=self.tune.depth_push[two] if self.tune.depth_push else ()
        if self.tune.careful_land:
            belief = FrontEdgeBelief if self.tune.probe_front_edge else PadBelief
            self.edges=(belief(c.deck_half,self.tune.pad_offset_cm[two],self.tune.pad_slide_cm,self.tune.pad_sigma_cm)
                        if self.tune.steady_land else PadEdges(c.deck_half))
        self.low=False          # L67: the platform was seen, go down to the last hover
        self.link_lost_s=0.     # L67: no news from the drone during ALIGN
        self.awake=not self.tune.wake_start
        self.wake_from=None
        self.left_gain=self.axes[0].minus
        if self.tune.wake_start:
            # The first bar was braked far too early: the model of S16 expects 84 cm/s for rc -37, the flights
            # of 25 Dec show 60 cm/s. Used until the end of LEFT, the other legs keep their tuned model.
            self.axes[0].minus=1.3
        self.align_max=self.tune.align_max_s or self.limits["max_align_time_s"]
        self.line=RedLine(c,two,self.tune.red_line,crown_cm=self.tune.arc_crown_cm) if self.tune.red_line else None
        self.pass_B=self.line is not None       # the planned line goes on straight through B
        self.deck_ref=self.axis.scale

    def switch(self,t,phase):
        self.phase=phase
        self.events[phase]=t
        if phase=="UP2":
            self.axes[0].minus=self.left_gain
        if phase=="ALIGN":
            # Prevent lateral reversal over D. Never soften the red or laser legs.
            self.axes[0].kp=self.tracking_kp*self.tune.align_x_kp_scale
        if phase=="LIGHT B":
            # Consume only recorded light, once. Body confirmation at B is
            # still required before a GUIDE command can be issued.
            for stamp,q in self.early_spots:
                if 0<=t-stamp<=self.tune.light_memory_s:
                    self.guide.observe(stamp,q)
            self.buffered=len(self.guide.path)
            self.early_spots.clear()

    def plan(self,t,p,dt,valid):
        x,z=p
        c=self.c
        speed=self.tune.red_speed
        v=c.vertices
        if self.tune.quick_start and self.phase=="UP1":
            # A quarter of the take-offs end below 72 cm: climb inside the lower red bar before turning left
            if valid and self.too_low<8. or t-self.events["UP1"]>5.:
                self.switch(t,"LEFT")
        elif self.line and self.phase in ("LEFT","UP2","RIGHT"):
            while self.phase!=self.line.leg:
                self.switch(t,{"LEFT":"UP2","UP2":"RIGHT","RIGHT":"ARC"}[self.phase])
        # Use each actual leg before releasing the next axis. Z is negative above ground.
        elif self.phase=="UP1":
            # L67: turn left at once. The firmware finishes its own climb first anyway, the rest is corrected on the way.
            if valid and abs(x-v[1,0])<(18 if self.tune.wake_start else 13) and (
                    abs(z-v[1,1])<10 or self.tune.wake_start and -14<z-v[1,1]<26):
                self.switch(t,"LEFT")
        elif self.phase=="LEFT":
            if valid and x-v[2,0] < 11+self.tune.lead and self.axes[0].position-v[2,0]<6:
                self.switch(t,"UP2")
        elif self.phase=="UP2":
            if valid and z-v[3,1]<16+self.tune.lead:
                self.switch(t,"RIGHT")
        elif self.phase=="RIGHT":
            if valid and v[4,0]-x<10+self.tune.lead:
                self.switch(t,"ARC")
        elif self.phase=="ARC":
            if valid and z<c.B[1]+18 and x<c.B[0]+42:
                self.switch(t,"LIGHT B")
        elif self.phase=="LIGHT B":
            self.seen_B=self.seen_B+1 if valid and c.in_box(p,c.B) else 0
            if self.seen_B>=2:
                self.switch(t,"GUIDE")
        elif self.phase=="GUIDE":
            self.seen_C=self.seen_C+1 if valid and self.guide.finished and c.in_box(p,c.C) else 0
            if self.seen_C>=2:
                self.switch(t,"ALIGN")
        phase=self.phase
        self.approach=False
        self.transit=False
        if phase in ("UP1","LEFT","UP2","RIGHT"):
            self.goal=v[("UP1","LEFT","UP2","RIGHT").index(phase)+1].copy()
            if phase=="UP2":
                self.goal[0]+=self.tune.up_trim_cm
            elif phase=="LEFT":
                self.goal[0]-=self.tune.corner_push_cm
        elif phase=="ARC":
            dx,dz=p-c.center
            angle=max(0.,math.atan2(-dz,max(.1,dx)))
            a=min(math.pi/2,angle+self.tune.arc_preview/c.r)
            self.goal=c.center+c.r*np.array([math.cos(a),-math.sin(a)])
            # Inward at entry, outside at the crown.
            # Trim the aim, leaving the course, scoring and B box unchanged.
            tx,tz=self.tune.arc_trim_cm
            self.goal[0]+=tx*max(0.,1.-angle/.5)
            self.goal[1]+=tz*min(1.,max(0.,(angle-.26)/.5))
        elif phase=="LIGHT B":
            self.goal=c.B.copy()
            if not self.guide.path and x<c.B[0]+28.:
                self.pass_B=False
            # Stay inside B. A measured exit direction can move the aim
            # within this box, never start GUIDE before body confirmation.
            if self.guide.path:
                travel=self.guide.path[-1][0]-c.B[0]
                self.goal[0]+=np.clip(travel,-8.,8.)
                if self.tune.flow_B:
                    # Seen dots at the height of B: the way on is known, so B is only a point on it
                    left=min(q[0] for q in self.guide.path if abs(q[1]-c.B[1])<16.)
                    if left<c.B[0]-14.:
                        self.goal[0]=max(c.B[0]-45.,left)
                    elif x<c.B[0]+28.:
                        self.pass_B=False       # last place from where the drone can still stop in B
        elif phase=="GUIDE":
            self.goal=self.guide.aim(p,self.tune.preview,self.axes[0].position,self.tune.corner_lead_cm)
            if valid and self.guide.path:
                self.widen_pass(p)
            speed=self.tune.light_speed
            if self.fast_descent(p):
                speed=(speed[0],62.)
            # Additional descent only along a recorded downhill segment.
            # Actual lateral clearance, or complete passage below the block,
            # is required. Yield to the normal C controller well before C.
            if (self.guide.path and valid and
                    z<c.C[1]-58 and self.goal[1]-z>27 and
                    (max(c.lo[0]-x,x-c.hi[0])>c.pad+1 or z>c.hi[1]+c.pad+1)):
                self.transit=True
                speed=(speed[0],self.tune.side_rate)
            if (valid and self.guide.finished
                    and c.in_box(self.goal,c.C) and 0<c.C[1]-z<34 and abs(x-c.C[0])<8):
                # Keep the selected C aim inside its box. Aim at the exit
                # side to avoid braking to hover before the handoff to D.
                self.approach=True
                self.goal[0]=c.C[0]+np.clip((self.D[0]-c.C[0])*.60,-4.,4.)
                self.goal[1]=c.C[1]+7.
                if self.tune.steady_land:
                    self.goal[1]=min(self.goal[1],self.D[1]-self.tune.wait_height)
                if self.tune.quick_pad and self.pad.ready:
                    # Body still has to pass C. Keep the lead point inside
                    # the observed box and only after the real trace arrived.
                    self.landing_motion.horizontal(self,t,dt,x,z)
                    self.goal[1]=c.C[1]+min(8.5,c.blue-1.)
            if self.tune.steady_land and self.guide.finished and 0<c.C[1]-z<48 and abs(x-c.C[0])<16:
                # Brake a little above C, more when the distance to the board has not settled yet
                log=self.pad.log
                off=abs(self.axis.y-log.axis_target)+.4*abs(log.axis_speed) if log.axis_target is not None else 9.
                top,low=self.tune.speed_C
                speed=(speed[0],min(speed[1],top-(top-low)*min(1.,max(0.,(off-4.)/6.))))
        elif phase=="ALIGN":
            self.goal=self.D-[0,self.tune.low_height]
            if self.tune.steady_land:
                e=self.edges
                if getattr(e,"probing",False):
                    self.low=False      # hold safe hover height while actively probing the front edge
                elif e.over and e.over_s>.2 and abs(self.axis.y-e.aim)<10.:
                    self.low=True
                elif e.over is False:
                    self.low=False      # beside it: go up again, or the ground effect of the edge lifts the drone
                if not self.low:
                    self.goal=self.D-[0,self.tune.wait_height]
            if valid and self.pad.ready:
                self.landing_motion.horizontal(self,t,dt,x,z)
            speed=(25.,self.tune.dock_speed)
            if valid and self.tune.quick_pad and self.pad.ready:
                speed=(speed[0],self.landing_motion.descent_limit(self,z))
            ok=(valid and abs(x-self.D[0])<3.5 and abs(z-self.goal[1])<7
                and abs(self.axes[0].velocity)<9 and abs(self.axes[1].velocity)<16
                and abs(c.distance-self.deck_depth)<5)
            if self.edges:
                ok=self.above_pad(t) and valid and abs(x-self.D[0])<3.5 and abs(z-self.goal[1])<self.tune.low_tolerance \
                    and abs(self.axes[0].velocity)<9 and abs(self.axes[1].velocity)<16
                if self.tune.steady_land:
                    # Settled target, not climbing, and the drone still answers
                    ok=ok and self.low and abs(self.edges.wanted-self.edges.aim)<2.5 and self.axes[1].velocity>-5 \
                        and not self.link_lost
            self.align=self.align+min(dt,.08) if ok else 0.
            waited=t-self.events["ALIGN"]-min(self.link_lost_s,8.)
            timeout=waited>=self.align_max
            if timeout and self.tune.steady_land and self.edges.over is False:
                timeout=waited>=self.align_max+4.       # only floor below: a little more time to find the platform
            if self.align>=self.limits["hold_time_s"] or timeout:
                self.switch(t,"LAND")
                self.events["alignment_timeout"]=bool(timeout)
                self.land=True
        if phase in ("LIGHT B","GUIDE"):
            self.axes[0].kp=self.tracking_kp*(self.tune.guide_kp_scale if z<-145 else 1.)
        return speed

    def above_pad(self,t):
        """Distance from the board, its speed and the range finder all agree. Less strict when it takes long."""
        log=self.pad.log
        steady=self.tune.steady_land
        if getattr(self.edges,"probing",False):
            return False
        if log.axis_target is None or self.edges.over is False or (self.edges.over and self.edges.over_s<self.tune.dwell_s):
            return False
        if steady and not self.edges.over:
            return False
        late=bool(t-self.events["ALIGN"]>(7. if self.tune.calm_land else 4.) and self.edges.over)
        # Where it will come to rest, not where it is: the platform leaves only 7 cm on each side of the guards
        err=self.axis.y-log.axis_target
        rest=err+(.55 if steady else .35)*log.axis_speed
        pos_ok=(not self.tune.strict_land_pos) or abs(err)<self.tune.rest_cm[late]
        return pos_ok and abs(rest)<self.tune.rest_cm[late] and abs(log.axis_speed)<self.tune.land_speed

    @property
    def on_line(self):
        return self.line is not None and (self.phase in ("LEFT","UP2","RIGHT","ARC") or self.phase=="LIGHT B" and self.pass_B)

    @property
    def link_lost(self):
        return self.tune.steady_land and self.state_age>.5

    @property
    def too_low(self):
        """How far [cm] below the middle of the first bar the drone will be in 0.3 s."""
        return self.pos[1]+.3*self.axes[1].velocity-self.c.vertices[1,1]

    def line_rc_up(self):
        return min(62.,30.+1.6*max(0.,self.too_low))

    def wake(self,t):
        """The firmware ignores commands until its own take-off is complete. Forget what was sent before."""
        if self.awake:
            return
        ax=self.axes[0]
        if self.wake_from is None:
            self.wake_from=(t,self.pos.copy())
        moved=self.pos[0]-self.wake_from[1][0]
        climbs=(self.tune.quick_start and self.phase=="UP1" and self.axes[1].velocity<-20. and self.pos[1]-self.wake_from[1][1]<-4.)
        if (abs(ax.velocity)>9. and abs(moved)>2. and moved*ax.velocity>0) or climbs or t-self.wake_from[0]>3.5:
            self.awake=True
            # From here on the last command acts; start the model with the measured speed
            for a,rc in zip(self.axes,(self.rc_sent[0],-self.rc_sent[2])):
                a.history.clear()
                a.history.append((t-a.delay-.02,a.response(round(rc))))
                a.speed=a.velocity
                a.drift=a.correction=0.

    def widen_pass(self,p):
        # Only enlarge separation on the side already observed in the pen
        # trace. Never choose a bypass or supply the next unobserved point.
        c,q=self.c,self.goal
        near=(c.lo[1]-c.pad-12 <= q[1] <= c.hi[1]+c.pad+9 or
              c.lo[1]-c.pad-10 < p[1] < c.hi[1]+c.pad+5)
        if near:
            for side,edge in ((-1,c.lo[0]),(1,c.hi[0])):
                gap=side*(q[0]-edge)
                if gap>c.pad:
                    q[0]=np.clip(edge+side*max(c.pad+10,gap),*c.light_limits)
                    break
        x=p[0]
        if self.tune.corner_lead_cm>4.:
            # The throttle answers later than the roll: start down when the drone will be clear, not when it is
            x+=np.clip(self.axes[0].position-x,-self.tune.corner_lead_cm,self.tune.corner_lead_cm)
        lateral=max(c.lo[0]-x,x-c.hi[0])
        if lateral<c.pad+1 and p[1]<c.lo[1]-.75*c.pad:
            q[1]=min(q[1],c.lo[1]-c.pad-10.)

    def fast_descent(self,p):
        # More vertical authority only after passing the lower guard
        # envelope, with an observed downhill target, away from C.
        return (self.tune.descent_limit and self.phase=="GUIDE"
                and self.c.hi[1]+self.c.pad+2<p[1]<self.c.C[1]-45
                and self.goal[1]-p[1]>30)

    def update(self,t,dt,driver,captured,measurement,*,frame=None,observation=None):
        px,width,valid,spot,_=measurement
        c,d=self.c,self.depth
        self.last_valid=valid
        self.state_age=(driver.get_state().get("state_age_ms") or 0.)/1e3 if self.tune.steady_land else 0.
        self.link_lost_s+=min(dt,.1) if self.phase=="ALIGN" and self.link_lost else 0.
        self.pos=c.position(px) if px is not None else None
        if not self.started:
            d.observe_ascent(width,driver.get_state().get("tof",0),valid,driver.takeoff_pending)
            if driver.takeoff_pending and valid:
                driver.try_early_lap(captured,c.handoff_offset(self.pos),width,d.ascent_ref)
            if not driver.is_flying:
                return self.rc
            self.started=True
            d.start_mission()
            self.switch(t,"UP1")
        d.pose_fresh=valid
        if self.ascent_width is None and d.depth_ref_w_px:
            self.ascent_width=d.depth_ref_w_px
        mix=0.
        if self.deck_ref and self.ascent_width and self.tune.blend_at in self.events:
            # Blend from the measured launch width to D once per flight.
            mix=min(1.,(t-self.events[self.tune.blend_at])/self.tune.blend_s)
            d.depth_ref_w_px=self.ascent_width+(self.deck_ref-self.ascent_width)*mix
        if self.tune.drone_cm and self.ascent_width:
            d.depth_ref_w_px=self.deck_ref      # the absolute distance is known from the start
        measured=self.pad.read(self,t,dt,px,width,valid,frame,driver,observation,captured)
        span=(self.axis.gate(self,t,measured) if self.tune.wide_depth else
              d._verified_width(measured if valid else None,valid))
        self.axis.update(self,t,dt,span,mix)
        if d.depth_ref_w_px:
            d.phase=MissionPhase.TRACKING
        # The pitch target follows D. The projection must stay referenced to
        # the original plane, otherwise a displaced platform becomes invisible.
        optical_ref=d.depth_ref_w_px
        if mix:
            optical_ref=self.ascent_width+(self.nominal_width-self.ascent_width)*mix
        if self.axis.ready:
            optical_ref=self.axis.projection_ref(mix)
        if self.tune.wide_depth and self.axis.ready:
            # The projection follows the estimated distance everywhere, not only within 35 cm of the plan
            step=min(.1,dt)
            wanted=min(c.board_cm-15.,max(.45*c.nominal,self.axis.depth+self.axis.y))
            c.distance+=max(-60.*step,min(60.*step,(wanted-c.distance)*(1.-math.exp(-step/.25))))
        else:
            c.update_depth(dt,d.depth_w_ema,optical_ref,d.depth_valid and valid)
        if self.phase=="ARC":
            self.early_spots.append((t,spot))
        if self.phase in ("LIGHT B","GUIDE"):
            if self.tune.wide_depth:
                self.guide.observe(t,spot,self.pos if valid else None)
            else:
                self.guide.observe(t,spot)
        self.rc=(0,0,0,0)
        if px is not None:
            self.pos=c.position(px)
            for ax,s in zip(self.axes,self.pos):
                ax.observe(t,s)
            self.wake(t)
            self.speed=self.plan(t,self.pos,dt,valid)
            if not self.land and valid:
                limits=(self.tune.light_limits if self.phase=="GUIDE" else
                        (35,50) if self.phase in ("ALIGN","LIGHT B") else self.tune.red_limits)
                if self.tune.flow_B and self.phase=="LIGHT B":
                    limits=(self.tune.light_limits[0],50)
                if self.fast_descent(self.pos):
                    limits=(limits[0],self.tune.descent_limit)
                if self.transit:
                    limits=(limits[0],self.tune.side_limit)
                if self.phase=="ALIGN":
                    limits=(limits[0],55)
                for a,limit in zip(self.axes,limits):
                    a.limit=limit
                d.rc_limits.update(max_x=limits[0],max_z=limits[1])
                follow=self.on_line
                if follow:
                    red=self.line.step(t,dt,self.pos,valid,self.axes[1].velocity)
                    self.goal=self.line.target
                    d.rc_limits.update(max_x=100,max_z=100)
                ux=self.axes[0].drive(self.goal[0],self.speed[0])
                # The LAND checks and all logged geometric goals retain
                # the actual height above H. Only throttle sees this lead.
                uz=self.axes[1].drive(self.goal[1]+self.pad.log.landing_z_lead,self.speed[1])
                if follow:
                    ux,uz=red
                if self.tune.quick_start and self.phase=="UP1":
                    uz=-self.line_rc_up()
                elif not self.awake and not (self.tune.quick_start and follow):
                    uz=max(-18.,min(18.,uz))    # acts all at once when the firmware lets go
                self.rc=d._map_xz_to_rc(ux,uz,d._compute_depth_u_y())
                if self.tune.wide_depth and d.depth_valid:
                    self.rc=(self.rc[0],round(self.axis.u),*self.rc[2:])     # not limited to 30
        elif self.phase=="ALIGN" and t-self.events["ALIGN"]>=self.align_max:
            self.switch(t,"LAND")
            self.events["alignment_timeout"]=True
            self.land=True
        if self.phase=="ALIGN" and self.link_lost:
            self.rc=(0,0,0,0)       # nothing arrives; when the link returns the first command must not be an old large one
        self.rc_sent=self.rc
        for ax,rc in zip(self.axes,(self.rc[0],-self.rc[2])):
            ax.remember(t,rc if self.awake else 0)
        if self.on_line:
            self.line.sent(t,self.rc)
        return self.rc
