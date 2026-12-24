"""Register a small, common translation once per empty background.

Do not warp the image, move the H independently, or modify the stored alignment.
"""
from copy import deepcopy
import json
from pathlib import Path

import cv2 as cv
import numpy as np


def reference(path,cal):
    if not path.is_file():
        return None,"NO PAD REF | use 2"
    try:
        with np.load(path,allow_pickle=False) as data:
            meta=json.loads(str(data['meta']))
            if meta["alignment"]!=cal:
                return None,"ALIGN CHANGED | redo 2"
            if 'board_gray' in data:
                return data['board_gray'],"saved board"
        # Original T > 2 references stored the empty image alongside the capture.
        source=meta['source']
        if source and Path(source).name==source and source not in (".",".."):
            for root in (path.parent/source,path.parent):
                empty=root/'empty.png'
                if root.name==source and empty.is_file():
                    img=cv.imread(str(empty))
                    if img is not None:
                        return cv.cvtColor(img,cv.COLOR_BGR2GRAY),"survey image"
    except (OSError,KeyError,TypeError,ValueError,cv.error):
        return None,"BAD PAD REF | redo 2"
    return None,"NO BOARD IMAGE | redo 2"


def estimate(gray,bg,cal):
    """Use distributed, stationary board features. Never include H or the floor."""
    if gray.shape!=bg.shape[:2] or gray.dtype!=np.uint8:
        return dict(reason="SIZE CHANGED | redo 1+2")
    geom=cal["calibration"]
    board=np.array(geom['board_pixels'])-geom['roi'][:2]
    mask=np.zeros_like(gray)
    cv.fillConvexPoly(mask,np.int32(board),255)
    mask[round(np.min(board[2:,1])-.1*np.ptp(board[:,1])):]=0
    # Remove local brightness differences between the survey and live exposure.
    def detail(img):
        return cv.addWeighted(img,1.,cv.GaussianBlur(img,(0,0),5.),-1.,128.)
    pts=cv.goodFeaturesToTrack(gray,400,.001,12,mask=mask)
    bad=dict(reason="BOARD UNCLEAR | clear + B")
    if pts is None or len(pts)<10:
        return bad
    new=cv.cvtColor(bg,cv.COLOR_BGR2GRAY)
    pts2,ok,err=cv.calcOpticalFlowPyrLK(detail(gray),detail(new),pts,None)
    if pts2 is None:
        return bad
    good=(ok.ravel()>0)&(err.ravel()<12)
    p=pts[good,0,:]
    motion=pts2[good,0,:]-p
    if len(p)<10:
        return bad
    keep=np.linalg.norm(motion-np.median(motion,axis=0),axis=1)<1.15
    if keep.sum()<max(10,.65*len(p)) or np.any(np.ptp(p[keep],axis=0)<np.ptp(board,axis=0)*.36):
        return dict(reason="VIEW CHANGED | redo 1+2")
    dx,dy=np.median(motion[keep],axis=0).astype(float)
    info=dict(dx=float(dx),dy=float(dy),points=int(keep.sum()),matched=int(len(p)))
    if max(abs(dx),abs(dy))>10:
        return dict(info,reason="VIEW CHANGED | redo 1+2")
    return info


def register(cal,bg,path):
    ref,source=reference(path,cal)
    if ref is None:
        return cal,dict(applied=False,reason=source)
    try:
        info=estimate(ref,bg,cal)
    except (TypeError,KeyError,ValueError,cv.error):
        info=dict(reason="BOARD REF ERROR | redo 1+2")
    if "reason" in info:
        return cal,dict(info,applied=False,source=source)
    dx,dy=info['dx'],info['dy']
    if max(abs(dx),abs(dy))<.2:
        return cal,dict(info,applied=False,source=source)
    aligned=deepcopy(cal)
    g=aligned['calibration']
    transform=np.array([[1.,0.,dx],[0.,1.,dy],[0.,0.,1.]])
    g['board_cm_to_full_px']=(transform@g['board_cm_to_full_px']).tolist()
    for k in ('board_pixels','plane_outline_px'):
        if k in g:
            g[k]=(np.asarray(g[k])+[dx,dy]).tolist()
    if 'top_margin_px' in g:
        g['top_margin_px']+=round(dy)
    if 'floor_margin_px' in g:
        g['floor_margin_px']-=round(dy)
    return aligned,dict(info,applied=True,source=source)
