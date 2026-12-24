"""Laser course feedback. The only source of B-C targets is Guide.observe."""
import math
from collections import deque
from dataclasses import dataclass
import numpy as np

from course import Course
from depth_axis import DepthAxis
from landing_motion import LandingMotion
from pad_control import PadControl
from early_lap import EarlyLap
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


PROFILES = {"L63": Profile(), "L65": Profile(landing_y=True, quick_pad=True)}
PLACEMENT_SHIFT_CM=-2.


def launch_observer(code):
    # Isolated to this driver instance. Preserve S16 image, ToF, attitude,
    # duration and freshness checks as well as the normal SDK reply path.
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

    def aim(self,p,preview,predicted_x=None):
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
            start[0]+=np.clip((predicted_x-p[0])*.5,-4.,4.)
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
        self.guide=Guide(c)
        self.tracking_kp=self.axes[0].kp
        self.early_spots=deque(maxlen=50)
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
        self.rc=(0,0,0,0)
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
        self.deck_ref=self.nominal_width*(c.deck_depth/self.deck_depth)
        self.pad=PadControl(self)
        self.landing_motion=LandingMotion()
        self.axis=DepthAxis(self,cfg)
        self.deck_ref=self.axis.scale

    def switch(self,t,phase):
        self.phase=phase
        self.events[phase]=t
        if phase=="ALIGN":
            # Prevent lateral reversal over D. Never soften the red or laser legs.
            self.axes[0].kp=self.tracking_kp*self.tune.align_x_kp_scale
        if phase=="LIGHT B":
            # Consume only recorded light, once. Body confirmation at B is
            # still required before a GUIDE command can be issued.
            for stamp,q in self.early_spots:
                if 0<=t-stamp<=1.2:
                    self.guide.observe(stamp,q)
            self.buffered=len(self.guide.path)
            self.early_spots.clear()

    def plan(self,t,p,dt,valid):
        x,z=p
        c=self.c
        speed=self.tune.red_speed
        v=c.vertices
        # Use each actual leg before releasing the next axis. Z is negative above ground.
        if self.phase=="UP1":
            if valid and abs(z-v[1,1])<10 and abs(x-v[1,0])<13:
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
            # Stay inside B. A measured exit direction can move the aim
            # within this box, never start GUIDE before body confirmation.
            if self.guide.path:
                travel=self.guide.path[-1][0]-c.B[0]
                self.goal[0]+=np.clip(travel,-8.,8.)
        elif phase=="GUIDE":
            self.goal=self.guide.aim(p,self.tune.preview,self.axes[0].position)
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
                if self.tune.quick_pad and self.pad.ready:
                    # Body still has to pass C. Keep the lead point inside
                    # the observed box and only after the real trace arrived.
                    self.landing_motion.horizontal(self,t,dt,x,z)
                    self.goal[1]=c.C[1]+min(8.5,c.blue-1.)
        elif phase=="ALIGN":
            self.goal=self.D-[0,20.]
            if valid and self.pad.ready:
                self.landing_motion.horizontal(self,t,dt,x,z)
            speed=(25.,self.tune.dock_speed)
            if valid and self.tune.quick_pad and self.pad.ready:
                speed=(speed[0],self.landing_motion.descent_limit(self,z))
            ok=(valid and abs(x-self.D[0])<3.5 and abs(z-self.goal[1])<7
                and abs(self.axes[0].velocity)<9 and abs(self.axes[1].velocity)<16
                and abs(c.distance-self.deck_depth)<5)
            self.align=self.align+min(dt,.08) if ok else 0.
            timeout=t-self.events["ALIGN"]>=self.limits["max_align_time_s"]
            if self.align>=self.limits["hold_time_s"] or timeout:
                self.switch(t,"LAND")
                self.events["alignment_timeout"]=bool(timeout)
                self.land=True
        if phase in ("LIGHT B","GUIDE"):
            self.axes[0].kp=self.tracking_kp*(self.tune.guide_kp_scale if z<-145 else 1.)
        return speed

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
        lateral=max(c.lo[0]-p[0],p[0]-c.hi[0])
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
        measured=self.pad.read(self,t,dt,px,width,valid,frame,driver,observation,captured)
        span=d._verified_width(measured if valid else None,valid)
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
        c.update_depth(dt,d.depth_w_ema,optical_ref,d.depth_valid and valid)
        if self.phase=="ARC":
            self.early_spots.append((t,spot))
        if self.phase in ("LIGHT B","GUIDE"):
            self.guide.observe(t,spot)
        self.rc=(0,0,0,0)
        if px is not None:
            self.pos=c.position(px)
            for ax,s in zip(self.axes,self.pos):
                ax.observe(t,s)
            self.speed=self.plan(t,self.pos,dt,valid)
            if not self.land and valid:
                limits=(self.tune.light_limits if self.phase=="GUIDE" else
                        (35,50) if self.phase in ("ALIGN","LIGHT B") else self.tune.red_limits)
                if self.fast_descent(self.pos):
                    limits=(limits[0],self.tune.descent_limit)
                if self.transit:
                    limits=(limits[0],self.tune.side_limit)
                if self.phase=="ALIGN":
                    limits=(limits[0],55)
                for a,limit in zip(self.axes,limits):
                    a.limit=limit
                d.rc_limits.update(max_x=limits[0],max_z=limits[1])
                ux=self.axes[0].drive(self.goal[0],self.speed[0])
                # The LAND checks and all logged geometric goals retain
                # the actual height above H. Only throttle sees this lead.
                uz=self.axes[1].drive(self.goal[1]+self.pad.log.landing_z_lead,self.speed[1])
                self.rc=d._map_xz_to_rc(ux,uz,d._compute_depth_u_y())
        elif self.phase=="ALIGN" and t-self.events["ALIGN"]>=self.limits["max_align_time_s"]:
            self.switch(t,"LAND")
            self.events["alignment_timeout"]=True
            self.land=True
        for ax,rc in zip(self.axes,(self.rc[0],-self.rc[2])):
            ax.remember(t,rc)
        return self.rc
