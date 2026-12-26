"""R423 third board. Like S16, X right and Z down in centimetres, floor at zero."""
import cv2 as cv
import numpy as np
import yaml
from capture import ROOT, settings
from square_geometry import SquareGeometry
from field_profile import apply_square_trial, field_span
from vision_tracker import calibrated_tracker
from platform_marker import locate as locate_marker

BASE = ROOT.parent
CAL = ROOT / "alignment.yaml"


def setup(live=False):
    cfg = yaml.safe_load((BASE/"square.yaml").read_text(encoding="utf8"))
    cfg["project"]["dry_run"] = not live
    apply_square_trial(cfg, "S16")
    # The platform leaves less drift allowance than a lap. Reject persistent
    # wind with integral trim, retaining the S16 pitch and slew limits.
    cfg["controller"]["depth_hold"].update(deadband_ratio=.003, kp=260., ki=65.,
                  integral_cap=7., bias_decay_s=12.)
    cfg["controller"]["square"]["predict"]["pitch_lead"]=.48
    field = settings()
    cfg["camera"] = field["camera"]
    cfg["geometry"] = field["geometry"]
    cfg["race"] = field["race"]
    cfg["survey"] = field["survey"]
    cfg["project"].update(mode="theme2_race", projection="laser", launch_edge="below_A")
    cfg["square_geometry"]["sim_span_cm"] = cfg["geometry"]["guarded_width"]
    return cfg


class Course(SquareGeometry):
    def __init__(self, cfg, calibration, bg):
        g = cfg["geometry"]
        self.board_cm, self.gap_cm = g["camera_board"], g["body_board"]
        self.distance = self.nominal
        self.half = 75.  # same side-growth calibration as S16
        self.side_growth = cfg["square_geometry"]["side_growth_ratio"]
        self.foot = np.array([g["camera_right"],-g["camera_height"]],float)
        self.bottom = g["A_lower_edge"]
        self.guard = g["guarded_width"]/2
        self.pad = self.guard + g["clearance_cm"]
        self.blue = g["blue_side"]/2
        self.roi = calibration["roi"]
        x,y,w,h = self.roi
        assert (h,w) == bg.shape[:2]
        self.matrix = (np.array([[1,0,-x],[0,1,-y],[0,0,1]]) @
                       calibration["board_cm_to_full_px"] @ np.diag([1,-1,1]))
        self.inverse = np.linalg.inv(self.matrix)
        b,green,r = cv.split(bg.astype(np.int16))
        def locate(mask, expected, size):
            _,_,stats,centers = cv.connectedComponentsWithStats(mask.astype("uint8"))
            candidates = []
            for (u,v,sw,sh,area), center in zip(stats[1:],centers[1:]):
                if area<300:
                    continue
                dims = abs(self.ray([u+sw,v+sh])-self.ray([u,v]))
                if np.all(abs(dims/size-1)<.26):
                    c = self.ray(center)
                    candidates.append((np.linalg.norm(c-expected),c,dims))
            if not candidates or min(q[0] for q in candidates)>8:
                raise ValueError(f"Check board corners / lighting near {expected}. Repeat ALIGN.")
            return min(candidates,key=lambda q:q[0])[1:]
        blue = (b>r+32)&(b>green+13)
        s = cfg["survey"]
        self.B,_ = locate(blue,[s["B_x"],-g["B_height"]],g["blue_side"])
        self.C,_ = locate(blue,[s["C_x"],-g["C_height"]],g["blue_side"])
        dims = np.array([g["obstacle_width"],g["obstacle_height"]])
        black,measured = locate(np.maximum(np.maximum(b,green),r)<75,
                                [s["obstacle_left_x"]+dims[0]/2,
                                self.B[1]+self.blue+g["B_bottom_to_obstacle_top"]+dims[1]/2],dims)
        ext = np.maximum(dims,measured)/2
        self.lo,self.hi = black-ext,black+ext
        self.D = np.array([self.C[0]+g["platform_offset_from_C_x"],-g["platform_height"]])
        self.deck_depth = self.board_cm-g["platform_board"]
        self.deck_half = min(g["platform_width"],g["platform_depth"])/2
        self.marker = locate_marker(self, bg)
        self.marker_check = {}
        self.refined_marker = locate_marker(self, bg, dense=True,diagnostic=self.marker_check)
        rows,cols = np.nonzero((r>green+35)&(r>b+27))
        xx,zz = self.ray(np.c_[cols,rows]).T
        stripe = xx[(abs(xx-s["A_x"])<14)&(zz < -35)&(zz > -70)]
        offset=float(np.median(stripe)-s["A_x"]) if len(stripe) else None
        if len(stripe)<500 or abs(offset)>4:
            if len(stripe)<500:
                reason=f"too few red pixels ({len(stripe)} < 500)"
            else:
                reason=f"red centre offset {offset:+.3f} cm exceeds +/-4 cm ({len(stripe)} pixels)"
            raise ValueError(f"A alignment failed: {reason}. Check A and board registration.")
        self.start_x = float(np.median(stripe))
        z1 = -g["first_turn_height"]
        xm = self.start_x-g["left_length"]
        z2 = z1-g["up_length"]
        xr = xm+g["right_length"]
        self.r = g["arc_radius"]
        self.center = np.array([xr-self.r,z2-g["pre_arc_up_length"]])
        self.vertices = np.array([[self.start_x,-self.bottom],[self.start_x,z1],[xm,z1],
                                  [xm,z2],[xr,z2],[xr,self.center[1]]])
        angles = np.linspace(0,np.pi/2,151)
        self.arc = self.center+self.r*np.c_[np.cos(angles),-np.sin(angles)]
        self.red = np.vstack((self.vertices[:-1],self.arc,self.B))
        self.seg = np.diff(self.red,axis=0)
        self.seg2 = (self.seg**2).sum(1)
        # B through C must leave the laser on the board. The drone can cross its outline.
        self.margin = float(self.pixels(self.B)[1])
        self.floor_margin = h-1-self.pixels([self.start_x,0])[1]
        self.cam_shape = (h,w)
        # Optical space for the body including guards and tracking lag. The laser
        # can remain visible well past the painted board, between it and the ROI.
        u0,u1=55,w-55
        depths=(self.nominal-15,self.nominal)
        self.light_limits=(
            max(self.position([u0,v],d)[0] for v in (20,h-30) for d in depths),
            min(self.position([u1,v],d)[0] for v in (20,h-30) for d in depths))
        if self.light_limits[0] > self.lo[0]-self.pad or self.light_limits[1]<self.start_x:
            raise ValueError("Check camera framing; left corridor or A is clipped")
        # Field-calibrated scale of the visible silhouette, separate from
        # the physical 16.5 cm envelope. Survey 013128 measured at C.
        self.deck_scale=np.linalg.norm(self.pixels(self.C+[1.,0])-self.pixels(self.C))/2.916
        self.window = self._spot_window(g)
        self.bg_green = bg[self.window][:,:,1]
        self.view = "board"
        self.drawn_cm = self.board_cm       # distance at which the geometry above lies in the picture

    def apply_camera_pose(self, pose, cfg, bg=None):
        """Override nominal camera distance/height/offset with measured pose [cm] (used by L70 only)."""
        g = cfg["geometry"]
        self.board_cm = float(pose["camera_board"])
        self.distance = self.nominal
        self.foot = np.array([float(pose["camera_right"]), -float(pose["camera_height"])], float)
        self.deck_depth = self.board_cm - g["platform_board"]
        self.drawn_cm = self.board_cm
        h, w = self.cam_shape
        u0, u1 = 55, w - 55
        depths = (self.nominal - 15, self.nominal)
        self.light_limits = (
            max(self.position([u0, v], d)[0] for v in (20, h - 30) for d in depths),
            min(self.position([u1, v], d)[0] for v in (20, h - 30) for d in depths))
        self.window = self._spot_window(g)
        if bg is not None:
            self.bg_green = bg[self.window][:, :, 1]
            self.marker = locate_marker(self, bg, wide=True)
            self.marker_check = {}
            self.refined_marker = locate_marker(self, bg, dense=True, diagnostic=self.marker_check, wide=True)
        self.auto_pose = dict(pose)

    def use_camera_view(self):
        """Fly so that the drone covers the line in the camera picture, instead of being straight in front of it.

        The drone is nearer to the camera than the board, so the picture shows it farther out than it is. Every place of the
        course moves toward the point opposite the camera by the same ratio. The platform is a real object and stays.
        """
        k = self.nominal/self.board_cm
        for name in ("B","C","lo","hi","center","vertices","arc","red"):
            setattr(self,name,self.foot+(getattr(self,name)-self.foot)*k)
        self.start_x = float(self.vertices[0,0])
        self.r *= k
        self.blue *= k
        self.seg = np.diff(self.red,axis=0)
        self.seg2 = (self.seg**2).sum(1)
        self.view = "camera"
        self.drawn_cm = self.nominal

    def launch_center(self,frame):
        """Optional preflight silhouette only. No control or launch decision."""
        u,v=np.rint(self.floor_target).astype(int)
        left,top=max(0,u-92),max(0,v-28)
        cut=frame[top:v+48,left:u+92]
        if not cut.size:
            return None
        # Restrict to the dark guard + fuselage group near the floor. A
        # background subtraction would miss aircraft already present at B.
        mask=(cut.max(axis=2)<68).astype("uint8")
        mask=cv.dilate(mask,np.ones((3,5),np.uint8))
        stats=cv.connectedComponentsWithStats(mask)[2][1:]
        candidates=[]
        for x,y,w,h,area in stats:
            if (42<=w<=78 and 13<=h<=39 and area>340 and x>0 and y>0
                    and x+w<cut.shape[1] and y+h<cut.shape[0]):
                candidates.append((left+x+(w-1)/2,top+y+(h-1)/2))
        return candidates[0] if len(candidates)==1 else None

    def _spot_window(self,g):
        pts = self.pixels([[-g["board_width"]/2,-250],[g["board_width"]/2,-250],
                           [-g["board_width"]/2,-35],[g["board_width"]/2,-35]],self.board_cm)
        x,y = np.maximum(0,np.floor(pts.min(0)-[88,6]).astype(int))
        u,v = np.ceil(pts.max(0)+[88,6]).astype(int)
        return np.s_[y:v,x:u]

    def spot(self,frame,airframe=None):
        # Green halo of a saturated white core, measured on the original survey.
        patch=frame[self.window]
        b,g,r=cv.split(patch)
        score=cv.subtract(g,cv.addWeighted(b,.5,r,.5,0))
        score[g<100]=0
        if airframe is not None:
            # Suppress green LEDs on the aircraft; a covered dot is unobserved.
            x,y,w,h=airframe
            u,v=self.window[1].start,self.window[0].start
            cv.rectangle(score,(round(x-u)-2,round(y-v)-2),
                         (round(x+w-u)+2,round(y+h-v)+2),0,-1)
        _,peak,_,(x,y)=cv.minMaxLoc(score)
        if peak<35:
            return None, peak
        i,j=max(0,x-12),max(0,y-12)
        win=np.s_[j:y+13,i:x+13]
        wt=cv.subtract(score[win],28)
        m=cv.moments(wt)
        if m["m00"]<35 or cv.subtract(g[win],self.bg_green[win]).max()<20:
            return None, peak
        uv=[self.window[1].start+i+m["m10"]/m["m00"],self.window[0].start+j+m["m01"]/m["m00"]]
        q = self.ray(uv)
        if self.view == "camera":
            q = self.foot+(q-self.foot)*(self.nominal/self.board_cm)
        return q, peak

    def error_cm(self,p):
        delta = p-self.red[:-1]
        along = np.clip((delta*self.seg).sum(1)/self.seg2,0,1)
        return float(np.linalg.norm(delta-along[:,None]*self.seg,axis=1).min())

    def gap(self,p):
        # Conservative square envelope including guard width in both image axes.
        return float(np.max(np.maximum(self.lo-p,p-self.hi))-self.guard)

    def in_box(self,p,box):
        return p is not None and np.max(abs(p-box)) <= self.blue


class Sensor:
    def __init__(self,cfg,course,bg):
        self.bg,self.course = bg,course
        self.opt = cfg["controller"]["depth_hold"]
        self.tracker = calibrated_tracker(cfg,[],bg,field=True)
        self.tracker.max_jump_px=65
        self.px = self.det = None
        self.span_bg = bg.copy()
        self.span_bg[:,:,2] = bg.max(axis=2)

    def read(self,frame,dt,launch):
        det = self.tracker.update(frame,dt,launch=launch)
        spot,peak = self.course.spot(frame,det.bbox_px)
        self.det = det
        self.px = det.centroid_px
        span = None
        if det.raw_wh_px is not None:
            # Red alone is dim inside C. Use the brightest channel in both
            # frames to measure silhouette width across red, blue and white.
            u,v=map(round,self.px)
            cut=np.s_[max(v-20,0):v+21,max(u-56,0):u+57]
            patch=frame[cut].copy()
            patch[:,:,2]=patch.max(axis=2)
            span,_=field_span(patch,self.span_bg[cut],(u-cut[1].start,v-cut[0].start),self.opt)
            span = self.course.front_span(self.px,span)
        return self.px,span,not det.coasting and det.raw_wh_px is not None,spot,peak
