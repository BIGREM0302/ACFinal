"""Estimate the centre of the horizontal landing pad from its printed H ring."""
from dataclasses import dataclass
import math

import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class Marker:
    uv: tuple
    right_cm: float
    depth_cm: float
    votes: int


def locate(c, bg, *, dense=False, diagnostic=None, wide=False):
    # All coordinates belong to the cropped camera. Search only on the
    # platform, near its expected location. Ignore LEDs on the sides.
    info={} if diagnostic is None else diagnostic
    info.update(reason="H NOT VISIBLE | clear + B", votes=0)
    u0, v0 = c.pixels(c.D, c.deck_depth)
    scale = np.linalg.norm(c.pixels(c.D+[1,0], c.deck_depth)-[u0,v0])
    rx, ry = (48, 28) if wide else (34, 13)
    x0, y0 = max(0, round(u0-rx*scale)), max(0, round(v0-ry*scale))
    x1, y1 = round(u0+rx*scale), round(v0+ry*scale)
    patch = bg[y0:y1, x0:x1]
    if min(patch.shape[:2])<10:
        return None
    gray = patch.max(axis=2)
    votes = []
    # Background only. A small change of exposure in session 162610 left
    # three pads with only a single successful coarse threshold.
    levels = range(68,171,3) if dense else (80, 95, 110, 120, 134, 148, 164)
    min_maj, max_maj = (11*scale, 32*scale) if wide else (15*scale, 25*scale)
    for threshold in levels:
        contours, tree = cv.findContours((gray<threshold).astype("uint8"),cv.RETR_TREE,cv.CHAIN_APPROX_NONE)
        candidates = []
        for i, outer in enumerate(contours):
            child = tree[0,i,2]
            if child<0 or len(outer)<26 or len(contours[child])<20:
                continue
            (x,y),(minor,major),angle = cv.fitEllipse(outer)
            if not (min_maj<major<max_maj and .14*major<minor<.43*major and abs(angle-90)<14):
                continue
            area = math.pi*major*minor/4
            if not (.82 < cv.contourArea(outer)/area < 1.15 and
                    .48 < cv.contourArea(contours[child])/area < .97):
                continue
            inner = cv.fitEllipse(contours[child])[0]
            if math.hypot(x-inner[0],y-inner[1])>2.:
                continue
            # H ink inside the ring, on a light face. An empty ellipse, a
            # solid object or a silhouette on the landing pad is insufficient.
            xx,yy = round(x),round(y)
            a,b = round(.21*major), max(2,round(.28*minor))
            if xx<a or yy<b or yy+b>=len(gray) or xx+a>=gray.shape[1]:
                continue
            inside = gray[yy-b:yy+b+1,xx-a:xx+a+1]
            if not .04<np.mean(inside<threshold)<.78:
                continue
            candidates.append((x+x0,y+y0))
        if len(candidates)==1:
            votes.append(candidates[0])
    info.update(votes=len(votes),reason="H UNCLEAR | clear + B")
    if len(votes)<(4 if dense else 2):
        return None
    uv = np.median(votes,axis=0)
    if np.max(np.linalg.norm(votes-uv,axis=1))>2.:
        return None
    # Intersect the ray with the horizontal plane at the measured pad height.
    # Depth is sensitive to pitch, floor reference and deck height. Suppress
    # sub-1.5 cm adjustments, and reject implausibly large displacements.
    height_ray = c.ray(uv)[1]-c.foot[1]
    if height_ray<1:
        return None
    depth = c.board_cm*(c.D[1]-c.foot[1])/height_ray
    shift = depth-c.deck_depth
    right = c.position(uv,depth)[0]
    info.update(uv=uv.tolist(),raw_shift_cm=float(shift),dx_cm=float(right-c.D[0]),
                reason="H OUT OF RANGE | check 1+2")
    if wide:
        from_board = c.board_cm - depth
        if not (30. <= from_board <= 115.) or abs(shift)>45 or abs(right-c.D[0])>30:
            return None
    elif abs(shift)>17 or abs(right-c.D[0])>16:
        return None
    info["reason"]="H LOCK"
    estimated = c.deck_depth+math.copysign(max(0.,abs(shift)-1.5),shift)
    return Marker(tuple(map(float,uv)),float(right),float(estimated),len(votes))


class PadLight:
    """Passive lighting cue, never a motor or landing decision."""
    def __init__(self):
        self.start = self.first = self.flash = None
        self.confirmed = None
        self.dark_since = None
        self.count = 0

    def observe(self, t, image, marker):
        if not marker or self.confirmed is not None:
            return
        u,v = map(round,marker.uv)
        patch = image[v+14:v+57,max(0,u-65):u+65,0]
        if not patch.size:
            return
        if self.start is None:
            self.start = t
        if np.count_nonzero(patch>226)<30:
            if self.dark_since is None:
                self.dark_since = t
            self.first = None
            self.count = 0
            return
        if self.dark_since is None or t-self.dark_since<.25:
            self.dark_since = None
            return
        if self.first is None:
            self.first = t
        if self.flash is None:
            self.flash = t
        self.count += 1
        if self.count>=4 and t-self.first>=.18:
            self.confirmed = self.first
