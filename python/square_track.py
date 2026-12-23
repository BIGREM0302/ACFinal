"""Detect a square red band and intersect its four measured centrelines."""
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class SceneReference:
    waypoints_px: np.ndarray
    corners_px: np.ndarray   # BR, TR, TL, BL in travel order
    red_mask: np.ndarray
    notes: list
    closed_loop: bool = True


def normalize_mode(mode):
    if mode not in ("theme1", "square", "synthetic", "synthetic_square"):
        raise ValueError("Expected a square track")
    return "theme1"


def square_band(mask):
    """Choose a hollow quadrilateral even if a larger circle is in frame."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < 1500:
            break
        hull = cv2.convexHull(contour)
        quad = cv2.approxPolyDP(hull, .021 * cv2.arcLength(hull, True), True)
        if len(quad) != 4:
            continue
        q = quad[:, 0].astype(float)
        top, bottom = np.split(q[q[:, 1].argsort()], 2)
        tl, tr = top[top[:, 0].argsort()]
        bl, br = bottom[bottom[:, 0].argsort()]
        q = np.array([tl, tr, br, bl])
        edges = np.roll(q, -1, axis=0) - q
        lengths = np.linalg.norm(edges, axis=1)
        if min(lengths) < .73 * max(lengths) or min(lengths) < 80:
            continue
        unit = edges / lengths[:, None]
        if np.abs((unit * np.roll(unit, 1, axis=0)).sum(axis=1)).max() > .32:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        region = np.zeros_like(mask)
        cv2.drawContours(region, [contour], -1, 255, -1)
        selected = cv2.bitwise_and(region, mask)
        fill = cv2.countNonZero(selected) / cv2.contourArea(contour)
        if .22 < fill < .62:
            return selected, (x, y, w, h), q
    return None, None, None


def _fit_edge(mask, a, b):
    # Sample across both red strips away from the corners. Prefer the white
    # separator when resolved, otherwise use the halfway point of the strip.
    length = np.linalg.norm(b-a)
    normal = np.array([a[1]-b[1], b[0]-a[0]]) / length
    base = a + np.linspace(.16, .84, 90)[:, None] * (b-a)
    offsets = np.arange(-.035*length, .195*length, .5)
    xy = np.rint(base[:, None] + offsets[None, :, None]*normal).astype(int)
    x, y = xy.transpose(2, 0, 1)
    h, w = mask.shape
    hits = mask[y.clip(0,h-1), x.clip(0,w-1)] > 0
    centres = []
    for point, row in zip(base, hits):
        red = np.flatnonzero(row)
        if len(red) < .12*length:
            continue
        lo, hi = offsets[red[[0,-1]]]
        if not .07*length < hi-lo < .18*length:
            continue
        mid = .5*(lo+hi)
        gap = offsets[(~row) & (np.abs(offsets-mid) < .16*(hi-lo))]
        centres.append(point + (np.median(gap) if len(gap) else mid)*normal)
    if len(centres) < len(base)*.65:
        raise ValueError("Incomplete red edge. Include the full band and check HSV.")
    vx, vy, x0, y0 = cv2.fitLine(np.float32(centres), cv2.DIST_HUBER, 0, .01, .01).ravel()
    return np.array([-vy, vx, vy*x0-vx*y0], dtype=float)


def extract_scene_reference(bg_bgr, cfg):
    vt = cfg["vision_track"]
    hsv = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2HSV)
    raw = np.zeros(hsv.shape[:2], np.uint8)
    for i in (1, 2):
        raw |= cv2.inRange(hsv, tuple(vt[f"red_hsv_low{i}"]), tuple(vt[f"red_hsv_high{i}"]))
    mask, box, q = square_band(raw)
    if q is None:
        raise ValueError("No complete square. Check framing, ROI and red HSV.")
    x, y, w, h = box
    if min(x, y, raw.shape[1]-x-w, raw.shape[0]-y-h) < 1:
        raise ValueError("Red band touches image boundary. Widen the ROI or reframe.")
    lines = [_fit_edge(mask, a, b) for a, b in zip(q, np.roll(q, -1, axis=0))]
    intersections = np.cross(np.roll(lines, 1, axis=0), lines)
    corners = (intersections[:, :2] / intersections[:, 2:3])[[2,1,0,3]]
    vectors = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(lengths).all() or lengths.min() < .75*lengths.max():
        raise ValueError("Square distorted. Point the camera straight at the board.")
    n = 2*max(8, round(75 / vt["waypoint_spacing_cm"]))
    points = corners[:,None] + vectors[:,None] * (np.arange(n)/n)[:,None]
    waypoints = np.roll(points.reshape(-1,2), n//2, axis=0)
    notes = [f"Square sides px (right, top, left, bottom) {lengths.round(1)}"]
    return SceneReference(waypoints, corners, mask, notes)


def generate_synthetic_wall(mode, width=1280, height=720, *, flight=False):
    normalize_mode(mode)
    img = np.full((height,width,3), 185, np.uint8)
    r = int(min(width*.34, height*(.267 if flight else .315)))
    x, y = width//2, round((.395 if flight else .43)*height)
    for color, thick in [((32,28,160), round(.2667*r)), ((230,230,230), 2)]:
        cv2.rectangle(img, (x-r,y-r), (x+r,y+r), color, thick)
    cv2.drawMarker(img, (x,y), (30,30,30), cv2.MARKER_CROSS, 38, 5)
    return img
