"""HUD overlay. White/red path on board, cyan projected flight commands."""
import cv2 as cv
import numpy as np

WIN="R423 | Laser race"
WHITE=(246,246,246)
YELLOW=(0,224,255)
GREEN=(77,255,125)
CYAN=(255,235,66)


def show(img):
    cv.imshow(WIN,img)
    key=cv.waitKey(1)&255
    try:
        if cv.getWindowProperty(WIN,cv.WND_PROP_VISIBLE)<1:
            return 27
    except cv.error:
        return 27
    return key+32 if 65<=key<=90 else key


def label(img,msg,x,y,color=WHITE,k=.58,weight=1):
    cv.putText(img,msg,(x,y),cv.FONT_HERSHEY_SIMPLEX,k,color,weight,cv.LINE_AA)


def feedback(r):
    if r.phase=="WAIT":
        return "SPACE once to launch"
    if r.phase=="LIGHT B":
        return "GREEN ON  |  HOLD B"
    if r.phase=="GUIDE":
        if r.guide.finished:
            return "C SEEN  |  LASER OFF"
        if not r.guide.path:
            return "LIGHT B FIRST"
        if r.guide.status!="FOLLOW":
            return "RETURN TO LAST DOT"
        return "GO  |  Trace to C"
    if r.phase in ("ALIGN","LAND"):
        return "LASER OFF  |  D"
    return "LASER OFF"


def render(frame,r,m,mode,t,state,started,hz,notice=None):
    c=r.c
    px,span,valid,spot,peak=m
    view=frame.copy()
    def pt(q):
        return tuple(np.rint(q).astype(int))
    def path(q,col,depth=None):
        if len(q)>1:
            cv.polylines(view,[np.rint(c.pixels(q,depth)).astype(np.int32)],False,col,1,cv.LINE_AA)
    path(c.red,(225,230,255),c.board_cm)
    path(r.guide.raw[-400:],GREEN,c.board_cm)
    path(r.guide.path[-400:],CYAN)
    if r.guide.raw:
        cv.circle(view,pt(c.pixels(r.guide.raw[-1],c.board_cm)),7,YELLOW,1)
    for name,q in (("B",c.B),("C",c.C)):
        u,v=pt(c.pixels(q,c.board_cm))
        label(view,name,u+28,v+6,YELLOW,.65,2)
        cv.drawMarker(view,pt(c.pixels(q)),CYAN,cv.MARKER_CROSS,15,2)
    if not started:
        u,v=pt(c.floor_target)
        cv.drawMarker(view,(u,v),YELLOW,cv.MARKER_CROSS,32,2)
        label(view,"A",u+20,v,YELLOW,.65,2)
        cv.line(view,(u,v-55),(u,len(view)-1),YELLOW,1)
        if r.placement is not None:
            cv.drawMarker(view,pt(r.placement),CYAN,cv.MARKER_TILTED_CROSS,16,2)
    if spot is not None:
        cv.circle(view,pt(c.pixels(spot,c.board_cm)),10,GREEN,2)
    if px is not None:
        cv.circle(view,pt(px),6,(0,0,255) if valid else YELLOW,2)
    if r.started:
        cv.drawMarker(view,pt(c.pixels(r.goal)),CYAN,cv.MARKER_TILTED_CROSS,18,2)
    out=np.full((720,1100,3),(33,26,19),np.uint8)
    size=min(704/view.shape[1],720/view.shape[0])
    view=cv.resize(view,None,fx=size,fy=size,interpolation=cv.INTER_AREA)
    out[:view.shape[0],:view.shape[1]]=view
    x=720
    label(out,f"{mode}   {r.code}    {t:05.1f}s",x,40,YELLOW if mode=="LIVE" else CYAN,.82,2)
    phase="TAKEOFF" if started and not r.started else r.phase
    label(out,phase,x,95,WHITE,.93,2)
    msg=notice or ("LASER OFF" if phase=="TAKEOFF" else feedback(r))
    label(out,msg,x,146,GREEN,.69,2)
    p=r.pos
    info=[f"BAT {state.get('bat','?')}%    ToF {state.get('tof','?')} cm   {hz:.1f} fps",
          f"B top {c.margin:.0f}px    Floor {c.floor_margin:.0f}px",
          f"X {p[0]:+.1f}    H {-p[1]:.1f} cm" if p is not None and valid else "No fresh drone position",
          f"Depth est. {c.board_cm-c.distance:.1f} cm to board",
          (f"Span {span:.1f}   D target {r.deck_ref:.1f} px" if r.deck_ref else
           f"Body width {span:.1f} px") if span else "Width --",
          f"Spot X {spot[0]:+.1f}   H {-spot[1]:.1f}" if spot is not None else "Green --",
          f"Trail {r.guide.index} / {len(r.guide.path)}    Score {peak:.0f}",
          f"RC {r.rc}",
          f"Guard gap est. {c.gap(p):.1f} cm" if valid and p is not None else ""]
    for i,line in enumerate(info):
        label(out,line,x,208+i*35)
    if r.phase in ("GUIDE","ALIGN") and r.depth.depth_w_ema and r.deck_ref:
        diff=r.depth.depth_w_ema-r.deck_ref
        label(out,f"D width error {diff:+.1f} px",x,519,YELLOW)
    if not started and mode=="LIVE":
        text="Check A manually"
        if r.placement is not None:
            dx=round(r.placement[0]-c.floor_target[0])
            cue="LEFT" if dx>4 else "RIGHT" if dx< -4 else "CENTER"
            text=f"A {dx:+.0f}px   {cue} (image)"
        label(out,text,x,519,YELLOW)
    label(out,"Yellow +  launch / last light",x,557,YELLOW)
    label(out,"Cyan x   predicted aim",x,590,CYAN)
    label(out,"L land   Q / ESC land & exit",x,648,YELLOW)
    label(out,"E emergency motor cut",x,683,(104,116,255))
    return out
