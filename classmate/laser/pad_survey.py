"""Local H and guard measurements. No SDK, no changes to the course calibration."""
from datetime import datetime
import json

import cv2 as cv
import numpy as np
import yaml

from course import CAL, ROOT, Course, Sensor, setup
from config_loader import open_camera_capture
from display import WIN, label, show, GREEN, YELLOW
from board_lock import register

REF = ROOT / "pad_reference.npz"


def patch(frame, uv):
    u, v = map(float, uv)
    if u < 41 or v < 21 or u >= frame.shape[1]-41 or v >= frame.shape[0]-21:
        return None
    # Compute the bright channel before sub-pixel interpolation, as in the static trial.
    x, y = int(u)-41, int(v)-21
    gray = frame[y:y+43, x:x+83].max(axis=2)
    return cv.getRectSubPix(gray, (80,40), (u-x,v-y))


def match(sample, template):
    response = cv.matchTemplate(sample,template,cv.TM_CCOEFF_NORMED)
    _, strength, _, (i,j) = cv.minMaxLoc(response)
    if i == 0 or i == response.shape[1]-1 or j == 0 or j == response.shape[0]-1:
        return None
    a,b,c = map(float,response[j,i-1:i+2])
    if a+c >= 2*b:
        return None
    return strength, i+.5*(a-c)/(a-2*b+c), j


def guards(template, sample):
    if sample is None:
        return None, 0.
    left = match(sample[:,:40],template[6:28,10:32])
    right = match(sample[:,40:],template[6:28,48:70])
    if left is None or right is None or abs(left[2]-right[2])>5:
        return None, 0.
    return 40.+right[1]-left[1], min(left[0],right[0])


def ring_diameter(bg, marker):
    """Local metric for the same physical pad. Ignore the LED below the top."""
    u,v=map(round,marker.uv)
    a = bg[max(0,v-19):v+20, max(0,u-46):u+47].max(axis=2)
    votes=[]
    for threshold in range(68,171,3):
        contours,hierarchy=cv.findContours((a<threshold).astype('uint8'),cv.RETR_TREE,cv.CHAIN_APPROX_NONE)
        for i,outline in enumerate(contours):
            child=hierarchy[0,i,2]
            if len(outline)<26 or child<0 or len(contours[child])<20:
                continue
            (x,y),(minor,major),angle=cv.fitEllipse(outline)
            area=np.pi*minor*major/4
            if (40<major<70 and .14*major<minor<.43*major and abs(angle-90)<14
                    and abs(x-46)<3 and abs(y-19)<3 and .82*area<cv.contourArea(outline)<1.15*area
                    and .48*area<cv.contourArea(contours[child])<.97*area):
                votes.append(major)
    return float(np.median(votes)) if len(votes)>=4 else None


def refine(bg, cal):
    """Fit four lines only to nearby edge pixels. Reject low support or large shifts."""
    x,y,_,_=cal["roi"]
    p=np.array(cal["board_pixels"],float)-[x,y]
    gray=cv.GaussianBlur(cv.cvtColor(bg,cv.COLOR_BGR2GRAY),(5,5),.9)
    lines=[]
    for a,b in zip(p,np.roll(p,-1,axis=0)):
        unit=(b-a)/np.linalg.norm(b-a)
        normal=np.array([-unit[1],unit[0]])
        points=a+np.linspace(.07,.93,120)[:,None]*(b-a)
        samples=(points[:,None]+np.arange(-8,9)[None,:,None]*normal).astype('float32')
        band=cv.remap(gray,samples,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE).astype(float)
        grad=abs(band[:,2:]-band[:,:-2])
        offsets=grad.argmax(1)-7
        ok=(grad.max(1)>=5)&(abs(offsets)<=6)
        if ok.sum()<48:
            return None
        pts=(points+offsets[:,None]*normal)[ok]
        dx,dy,x0,y0=cv.fitLine(pts.astype('float32'),cv.DIST_HUBER,0,.01,.01).ravel()
        ln=np.array([-dy,dx,dy*x0-dx*y0])
        if np.mean(abs(pts@ln[:2]+ln[2])<1.7)<.67:
            return None
        lines.append(ln)
    q=np.cross(np.roll(lines,1,axis=0),lines)
    if np.any(abs(q[:,2])<.8):
        return None
    q=q[:,:2]/q[:,2:]
    return q if np.max(np.linalg.norm(q-p,axis=1))<=7 else None


def local_scale(cfg, course, bg, cal, marker):
    """Correct the D width model only. Red path, B/C and H pixel coordinates stay fixed."""
    corners=refine(bg,cal)
    ring=ring_diameter(bg,marker)
    nominal=55.65*course.deck_scale*course.deck_depth/marker.depth_cm
    refined=nominal
    if corners is not None:
        geom=cfg["geometry"]
        half,height=geom["board_width"]/2,geom["board_height"]
        plane=np.float32([[-half,height],[half,height],[half,0],[-half,0]])
        mat=cv.getPerspectiveTransform(plane,np.float32(corners))
        # Re-estimate local width and camera-to-pad distance at the refined H ray.
        x,y,_,_=cal["roi"]
        c2=dict(cal,board_cm_to_full_px=(np.array([[1,0,x],[0,1,y],[0,0,1]])@mat).tolist())
        try:
            other=Course(cfg,c2,bg)
            if other.refined_marker:
                refined=55.65*other.deck_scale*other.deck_depth/other.refined_marker.depth_cm
        except ValueError:
            pass
    # Observed ratio of L35 platform reference to H outer diameter in the lab.
    # A different ring or a poor edge fit should not set the scale on its own.
    candidate=.6*refined+.4*nominal
    if ring and abs(.969*ring-nominal)<2.4:
        candidate=.52*candidate+.48*.969*ring
    return dict(scale_px=float(np.clip(candidate,nominal-.85,nominal+.85)),
                base_px=float(nominal),ring_px=ring,edge_px=float(refined),
                corners_roi=corners.tolist() if corners is not None else None)


def build(cfg,cal,bg,frames,origin):
    c=Course(cfg,cal["calibration"],bg)
    m=c.refined_marker
    if not m and cal["calibration"].get("camera_pose"):
        c.apply_camera_pose(cal["calibration"]["camera_pose"],cfg,bg)
        m=c.refined_marker
    if not m:
        raise ValueError("No H LOCK. Show the entire empty pad and repeat 2.")
    sensor=Sensor(cfg,c,bg)
    samples=[]
    for frame in frames:
        uv,_,valid,_,_=sensor.read(frame,1/30,False)
        if not valid or uv is None:
            continue
        f=patch(frame,uv)
        if f is not None and abs(uv[0]-m.uv[0])<12 and -20<uv[1]-m.uv[1]<5:
            samples.append((uv,f))
    if len(samples)<12:
        raise ValueError("No stable body at H. Check alignment and the empty reference.")
    centres=np.asarray([uv for uv,_ in samples])
    if np.max(np.ptp(np.percentile(centres,[10,90],axis=0),axis=0))>2.5:
        raise ValueError("Body moved during capture. Repeat 2 with hands clear.")
    template=np.rint(np.median([a for uv,a in samples],axis=0)).astype('uint8')
    widths=[]
    for uv,img in samples:
        span,score=guards(template,img)
        if span and score>=.70:
            widths.append(c.front_span(uv,span))
    if len(widths)<12 or not 31<np.median(widths)<46 or np.std(widths)>.8:
        raise ValueError("Guard reference unclear. Check camera, guards and lighting.")
    meta=dict(source=origin,alignment=cal,guard_px=float(np.median(widths)),
              valid=len(widths),uv=list(m.uv),body_uv=np.median(centres,axis=0).tolist(),
              landmarks=np.array([c.B,c.C]).tolist(),
              **local_scale(cfg,c,bg,cal["calibration"],m))
    return meta,template


def write_reference(meta,template,path=REF,*,empty=None):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        extra={} if empty is None else dict(board_gray=cv.cvtColor(empty,cv.COLOR_BGR2GRAY))
        np.savez_compressed(f,meta=json.dumps(meta,allow_nan=False),template=template,**extra)
    tmp.replace(path)
    print(f"PAD OK  {meta['source']} | H {meta['uv']} | guard {meta['guard_px']:.2f} px | "
          f"D scale {meta['scale_px']:.2f} px | edges {meta['corners_roi'] is not None}")


def prepare(cfg,cal,bg,path=REF):
    """One estimate per B. Keep board, control, overlays and H in the same frame."""
    aligned,info=register(cal,bg,path)
    c=Course(cfg,aligned["calibration"],bg)
    c.board_lock=info
    attach(cfg,cal,c,bg,path,aligned=aligned)
    return c,aligned


def attach(cfg,cal,c,bg,path=REF,*,aligned=None):
    """Load only this camera's reference. A mismatch leaves the guard template disabled."""
    c.pad_ref=None
    c.pad_status="NO PAD REF | use T > 2"
    if not path.exists():
        return
    if not c.refined_marker:
        c.pad_status=c.marker_check['reason']
        return
    try:
        with np.load(path,allow_pickle=False) as data:
            m=json.loads(str(data["meta"]))
            template=data["template"]
        if m['alignment']!=cal or template.shape!=(40,80) or template.dtype!=np.uint8:
            c.pad_status="ALIGN CHANGED | redo 2"
            return
        scene=local_scale(cfg,c,bg,(aligned or cal)['calibration'],c.refined_marker)
        drift=np.max(abs(np.array(m['landmarks'])-np.array([c.B,c.C])))
        old,new=m['corners_roi'],scene['corners_roi']
        info=getattr(c,'board_lock',{})
        shift=np.array([info['dx'],info['dy']]) if info.get('applied') else np.zeros(2)
        moved=old is not None and new is not None and np.max(abs(np.array(old)+shift-new))>3.
        if 'uv' in m:
            info['relative_h_px']=(np.array(c.refined_marker.uv)-m['uv']-shift).tolist()
        if drift>1.8 or moved or not 31<m['guard_px']<46:
            c.pad_status="VIEW CHANGED | redo 1+2"
            return
        ratio=scene['scale_px']/m['scale_px']
        if m['ring_px'] and scene['ring_px']:
            ratio=.65*ratio+.35*scene['ring_px']/m['ring_px']
        if not .95<ratio<1.05:
            c.pad_status="PAD SCALE | redo 2"
            return
        c.pad_ref=(dict(scene,source=m['source'],guard_px=m['guard_px']*ratio,
                        uv=c.refined_marker.uv,centre_uv=m['body_uv'],ratio=ratio),template)
        c.pad_background=bg
        c.pad_status="PAD OK"
    except (OSError,ValueError,KeyError,TypeError,ZeroDivisionError):
        c.pad_status="BAD PAD REF | redo 2"


def survey():
    if not CAL.exists():
        raise ValueError("First run Laser > 1")
    cal=yaml.safe_load(CAL.read_text(encoding='utf8'))
    cfg=setup()
    cap=open_camera_capture(cal['index'],cfg,preflight=True)
    folder=ROOT.parent/'logs'/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_pad')
    folder.mkdir(parents=True)
    try:
        x,y,w,h=cal['calibration']['roi']
        def read():
            ok,f=cap.read()
            if not ok or list(f.shape[1::-1])!=cal['size']:
                raise ValueError("Check StreamCam and repeat 1")
            return f[y:y+h,x:x+w].copy()
        bg=None
        cv.namedWindow(WIN,cv.WINDOW_AUTOSIZE)
        while True:
            view=read()
            if bg is not None:
                cv.drawMarker(view,tuple(map(round,m.uv)),GREEN,cv.MARKER_CROSS,20,2)
            label(view,"B: empty pad, laser OFF" if bg is None else "P: Tello OFF centred on H",10,38,YELLOW,.67,2)
            label(view,"Camera only | Q cancel | B redo empty",10,71)
            key=show(view)
            if key in (27,ord('q')):
                return
            if key==ord('b'):
                bg=np.rint(np.mean([read() for _ in range(25)],axis=0)).astype('uint8')
                c_tmp=Course(cfg,cal['calibration'],bg)
                m=c_tmp.refined_marker
                if not m and cal['calibration'].get('camera_pose'):
                    c_tmp.apply_camera_pose(cal['calibration']['camera_pose'],cfg,bg)
                    m=c_tmp.refined_marker
                if not m:
                    print('H NOT FOUND. Clear pad and press B.')
                    bg=None
            if key==ord('p') and bg is not None:
                samples=[read() for _ in range(45)]
                try:
                    data=build(cfg,cal,bg,samples,folder.name)
                except ValueError as exc:
                    print(exc)
                    continue
                cv.imwrite(str(folder/'empty.png'),bg)
                cv.imwrite(str(folder/'centre.png'),samples[len(samples)//2])
                write_reference(*data,path=folder/'reference.npz',empty=bg)
                write_reference(*data,empty=bg)
                return
    finally:
        cap.release()
        cv.destroyAllWindows()


if __name__=='__main__':
    survey()
