"""Laser course feedback. The only source of B-C targets is Guide.observe."""
import math
from collections import deque
from dataclasses import dataclass, replace
import numpy as np

from course import Course
from dock import Dock
from mission_manager import MissionPhase
from square_mission import MissionManager
from square_predict import DelayedAxis
from square_track import SceneReference


@dataclass(frozen=True)
class Profile:
    red_speed: tuple = (62.,41.)
    arc_preview: float = 23.
    light_speed: tuple = (56.,40.)
    preview: float = 38.
    deck_px: float = 0.
    red_limits: tuple = (35,50)
    light_limits: tuple = (35,50)
    lead: float = 0.
    up_trim_cm: float = 0.
    arc_trim_cm: tuple = (0.,0.)
    follow_side: bool = False
    descent_limit: int = 0
    dock_damping: bool = False
    pen_buffer: bool = False
    blend_s: float = 2.
    back_limit: float = 14.
    damping: bool = False
    drift_trim: bool = False
    landing_reserve: float = 0.
    align_x_kp_scale: float = 1.


PROFILES = {"L1":Profile(), "L2":Profile((70.,48.),30.),
            "L3":Profile(light_speed=(66.,48.),preview=50.),
            "L4":Profile((70.,48.),30.,(66.,48.),50.)}
PROFILES["L5"]=replace(PROFILES["L4"],deck_px=55.65)
PROFILES["L6"]=replace(PROFILES["L5"],red_speed=(77.,55.),red_limits=(39,55),
                       arc_preview=32.,lead=2.)
PROFILES["L7"]=replace(PROFILES["L5"],light_speed=(69.,56.),light_limits=(36,56),preview=54.)
PROFILES["L8"]=replace(PROFILES["L6"],light_speed=PROFILES["L7"].light_speed,
                       light_limits=PROFILES["L7"].light_limits,preview=PROFILES["L7"].preview)
PROFILES["L9"]=replace(PROFILES["L8"],deck_px=56.0)
PROFILES["L10"]=replace(PROFILES["L8"],up_trim_cm=3.5,arc_trim_cm=(2.,4.))
PROFILES["L11"]=replace(PROFILES["L10"],red_limits=(41,57),red_speed=(81.,59.),arc_preview=31.,lead=3.)
PROFILES["L12"]=replace(PROFILES["L8"],follow_side=True,descent_limit=60)
PROFILES["L13"]=replace(PROFILES["L8"],dock_damping=True)
PROFILES["L14"]=replace(PROFILES["L11"],follow_side=True,descent_limit=60,dock_damping=True)
PROFILES["L15"]=replace(PROFILES["L11"],pen_buffer=True)
PROFILES["L16"]=replace(PROFILES["L15"],blend_s=.8)
PROFILES["L17"]=replace(PROFILES["L15"],back_limit=20.)
PROFILES["L18"]=replace(PROFILES["L15"],damping=True)
PROFILES["L19"]=replace(PROFILES["L15"],drift_trim=True)
PROFILES["L20"]=replace(PROFILES["L19"],blend_s=.8,back_limit=20.,damping=True,
                        landing_reserve=2.,align_x_kp_scale=.4)
TRIALS=("L11","L15","L16","L17","L18","L19","L20")


class Guide:
    """Causal trail. Discard unverified gaps; never interpolate through the obstacle."""
    def __init__(self,course,tolerant=False):
        self.c=course
        self.tolerant=tolerant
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
            if self.tolerant and not 0<t-self.vote_at<=.16:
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
        if self.tolerant and self.last_c is not None:
            if not 0<t-self.last<=.16 or np.linalg.norm(q-self.last_c)>6.:
                self.arrivals=0
        self.last=t
        self.status="FOLLOW"
        self.arrivals=self.arrivals+1 if c.in_box(q,c.C) else 0
        self.last_c=q.copy() if self.arrivals else None
        self.finished=self.arrivals>=(2 if self.tolerant else 3)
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

    def aim(self,p,preview,predicted_x=None,follow_side=False):
        if not self.path:
            return self.c.B.copy()
        c=self.c
        # Drop samples already traversed, smoothing hand jitter by local lookahead.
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
        if follow_side and upper<=p[1]<lower and side>=c.pad+1:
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
        self.guide=Guide(c,self.tune.pen_buffer)
        self.tracking_kp=self.axes[0].kp
        self.early_spots=deque(maxlen=50)
        self.buffered=0
        self.dock=Dock(self.tune,self.depth.depth_max_rc)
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
        self.dock_samples=deque(maxlen=45)
        self.dock_lead=0.
        self.ascent_width=None
        self.deck_ref=self.tune.deck_px*c.deck_scale

    def switch(self,t,phase):
        self.phase=phase
        self.events[phase]=t
        if phase=="ALIGN":
            # Prevent lateral reversal over D. Never soften the red or laser legs.
            self.axes[0].kp=self.tracking_kp*self.tune.align_x_kp_scale
        if phase=="LIGHT B" and self.tune.pen_buffer:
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
        if phase in ("UP1","LEFT","UP2","RIGHT"):
            self.goal=v[("UP1","LEFT","UP2","RIGHT").index(phase)+1].copy()
            if phase=="UP2":
                self.goal[0]+=self.tune.up_trim_cm
        elif phase=="ARC":
            dx,dz=p-c.center
            angle=max(0.,math.atan2(-dz,max(.1,dx)))
            a=min(math.pi/2,angle+self.tune.arc_preview/c.r)
            self.goal=c.center+c.r*np.array([math.cos(a),-math.sin(a)])
            # Inward at entry, outside at the crown (all 10 runs in 030750).
            # Trim the aim, leaving the course, scoring and B box unchanged.
            tx,tz=self.tune.arc_trim_cm
            self.goal[0]+=tx*max(0.,1.-angle/.5)
            self.goal[1]+=tz*min(1.,max(0.,(angle-.26)/.5))
        elif phase=="LIGHT B":
            self.goal=c.B.copy()
        elif phase=="GUIDE":
            self.goal=self.guide.aim(p,self.tune.preview,self.axes[0].position,self.tune.follow_side)
            speed=self.tune.light_speed
            if self.fast_descent(p):
                speed=(speed[0],62.)
        elif phase=="ALIGN":
            self.goal=c.D-[0,20.]
            speed=(25.,26.)
            ok=(valid and abs(x-c.D[0])<3.5 and abs(z-self.goal[1])<7
                and abs(self.axes[0].velocity)<9 and abs(self.axes[1].velocity)<16
                and abs(c.distance-c.deck_depth)<5)
            self.align=self.align+min(dt,.08) if ok else 0.
            timeout=t-self.events["ALIGN"]>=self.limits["max_align_time_s"]
            if self.align>=self.limits["hold_time_s"] or timeout:
                self.switch(t,"LAND")
                self.events["alignment_timeout"]=bool(timeout)
                self.land=True
        return speed

    def fast_descent(self,p):
        # More vertical authority only after passing the lower guard
        # envelope, with an observed downhill target, away from C.
        return (self.tune.descent_limit and self.phase=="GUIDE"
                and self.c.hi[1]+self.c.pad+2<p[1]<self.c.C[1]-45
                and self.goal[1]-p[1]>30)

    def dock_feedback(self,t,dt,span):
        d=self.depth
        self.dock_lead=0.
        if self.tune.dock_damping and self.phase=="ALIGN" and d.depth_ref_w_px:
            buf=self.dock_samples
            if span is None or d.width_mode!="normal" or (buf and t-buf[-1][0]>.14):
                buf.clear()
            if span is not None and d.width_mode=="normal":
                buf.append((t,span))
            while buf and t-buf[0][0]>.85:
                buf.popleft()
            if buf and t-buf[0][0]>=.7:
                # Lead only a sustained motion toward the camera at deck width.
                # Use two windows so an isolated one-pixel step is insufficient.
                early=[w for s,w in buf if t-s>=.5]
                recent=[w for s,w in buf if t-s<.2]
                if len(early)>=4 and len(recent)>=4:
                    cur=float(np.median(recent))
                    rise=cur-float(np.median(early))
                    if cur>=d.depth_ref_w_px-.25:
                        self.dock_lead=min(.6,max(0.,rise-.35))
        # Temporary pitch setpoint only. The observer / landing checks
        # continue to use the unmodified deck reference and actual width.
        ref=d.depth_ref_w_px
        if self.dock_lead:
            d.depth_ref_w_px=ref-self.dock_lead
        previous=d.depth_output
        d._field_feedback(span,dt,False)
        if self.phase in ("GUIDE","ALIGN") and self.tune.pen_buffer:
            self.dock.apply(d,t,dt,previous,self.rc[1],self.phase=="ALIGN")
        if self.dock_lead:
            d.depth_ref_w_px=ref

    def update(self,t,dt,driver,captured,measurement):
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
        if self.deck_ref and self.ascent_width and "GUIDE" in self.events:
            # Absolute *image* target from the platform trials. Blend in during
            # the crossing, leaving ascent and red-segment projection unchanged.
            mix=min(1.,(t-self.events["GUIDE"])/self.tune.blend_s)
            d.depth_ref_w_px=self.ascent_width+(self.deck_ref-self.ascent_width)*mix
        span=d._verified_width(width if valid else None,valid)
        self.dock_feedback(t,dt,span)
        if d.depth_ref_w_px:
            d.phase=MissionPhase.TRACKING
        c.update_depth(dt,d.depth_w_ema,d.depth_ref_w_px,d.depth_valid and valid)
        if self.tune.pen_buffer and self.phase=="ARC":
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
                for a,limit in zip(self.axes,limits):
                    a.limit=limit
                d.rc_limits.update(max_x=limits[0],max_z=limits[1])
                ux,uz=[a.drive(g,v) for a,g,v in zip(self.axes,self.goal,self.speed)]
                self.rc=d._map_xz_to_rc(ux,uz,d._compute_depth_u_y())
        elif self.phase=="ALIGN" and t-self.events["ALIGN"]>=self.limits["max_align_time_s"]:
            self.switch(t,"LAND")
            self.events["alignment_timeout"]=True
            self.land=True
        for ax,rc in zip(self.axes,(self.rc[0],-self.rc[2])):
            ax.remember(t,rc)
        return self.rc
