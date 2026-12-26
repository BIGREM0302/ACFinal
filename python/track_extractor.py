"""Wall map reference extraction (Unified Closed-Loop Theme 1 & Open-Path Theme 2 + Blue Zones + Laser Spot).

Design:
- Theme 1 (`mode="theme1"`): Topology-driven closed-loop centerline extraction for ANY closed
  red track (circle, square, perspective-tilted board, ellipse, polygon, etc.).
  Uses the medial zero-level-set (`d_out == d_in`) of the red band, optionally snapped directly
  onto the internal white centerline when present. Zero hardcoded geometry, zero BFS.
- Theme 2 (`mode="theme2_race"`): Open-path centerline extraction via Zhang-Suen thinning +
  iterative spur pruning + heading-guided chain walk (zero BFS) + optional white-line snap.
- Both modes share the same resampling and band-constrained corner-smoothing (filleting) stage,
  rounding sharp 90-degree turns into faster racing-line arcs guaranteed to remain inside the
  red track band.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Tuple, List
import cv2
import numpy as np


@dataclass
class SceneReference:
    waypoints_px: np.ndarray  # (N, 2) ordered path points (x, y) in pixels
    closed_loop: bool
    red_mask: np.ndarray
    zone_b_px: Optional[Tuple[float, float]] = None
    zone_c_px: Optional[Tuple[float, float]] = None
    zone_b_bbox: Optional[Tuple[int, int, int, int]] = None
    zone_c_bbox: Optional[Tuple[int, int, int, int]] = None
    obstacle_bbox: Optional[Tuple[int, int, int, int]] = None
    circle_params: Optional[Tuple[float, float, float]] = None  # optional (cx, cy, r_px) if circular
    notes: List[str] = field(default_factory=list)
    sharp_px: Optional[np.ndarray] = None  # the line as it is on the board: way points before the corners were rounded
    found: bool = True  # False = no closed red line in the picture, the way points are only a stand-in: never fly them


def normalize_mode(mode: str) -> str:
    """Normalize mode aliases to canonical 'theme1' (closed loop) or 'theme2_race' (open track)."""
    m = str(mode).strip().lower()
    if m in ("theme2", "theme2_race", "race", "open"):
        return "theme2_race"
    return "theme1"


def _polyline_length_px(pts: np.ndarray, closed: bool) -> float:
    """Return total arc length (in pixels) of a 2D polyline."""
    if len(pts) < 2:
        return 0.0
    pts_ext = np.vstack([pts, pts[0:1]]) if closed else pts
    return float(np.sum(np.linalg.norm(np.diff(pts_ext, axis=0), axis=1)))


def _resample_polyline(pts: np.ndarray, num_points: int, closed: bool) -> np.ndarray:
    """Resample a 2D polyline to evenly spaced waypoints."""
    if len(pts) < 2:
        return pts
    pts_ext = np.vstack([pts, pts[0:1]]) if closed else pts
    diffs = np.diff(pts_ext, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = cum[-1]
    if total_len < 1e-3:
        return pts[:num_points]
    target_d = np.linspace(0.0, total_len, num_points, endpoint=not closed)
    x_new = np.interp(target_d, cum, pts_ext[:, 0])
    y_new = np.interp(target_d, cum, pts_ext[:, 1])
    return np.column_stack([x_new, y_new])


def _resample_by_spacing(
    pts: np.ndarray,
    px2cm: float,
    spacing_cm: float,
    closed: bool,
    fallback_num_points: int = 180,
) -> np.ndarray:
    """Resample polyline to uniform physical spacing (cm); falls back to fixed count if spacing_cm <= 0."""
    if len(pts) < 2:
        return pts
    if spacing_cm > 0.0:
        total_cm = _polyline_length_px(pts, closed=closed) * max(1e-6, px2cm)
        n_segs = max(24, min(600, int(round(total_cm / spacing_cm))))
        num_points = n_segs if closed else (n_segs + 1)
    else:
        num_points = max(12, int(fallback_num_points))
    return _resample_polyline(pts, num_points, closed=closed)


def _zhang_suen_thinning(binary_img: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy Zhang-Suen morphological thinning on a 0/1 uint8 mask."""
    img = (binary_img > 0).astype(np.uint8)
    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            P2 = img[:-2, 1:-1]
            P3 = img[:-2, 2:]
            P4 = img[1:-1, 2:]
            P5 = img[2:, 2:]
            P6 = img[2:, 1:-1]
            P7 = img[2:, :-2]
            P8 = img[1:-1, :-2]
            P9 = img[:-2, :-2]
            center = img[1:-1, 1:-1]

            B = P2 + P3 + P4 + P5 + P6 + P7 + P8 + P9
            A = (
                ((P2 == 0) & (P3 == 1)).astype(np.uint8)
                + ((P3 == 0) & (P4 == 1)).astype(np.uint8)
                + ((P4 == 0) & (P5 == 1)).astype(np.uint8)
                + ((P5 == 0) & (P6 == 1)).astype(np.uint8)
                + ((P6 == 0) & (P7 == 1)).astype(np.uint8)
                + ((P7 == 0) & (P8 == 1)).astype(np.uint8)
                + ((P8 == 0) & (P9 == 1)).astype(np.uint8)
                + ((P9 == 0) & (P2 == 1)).astype(np.uint8)
            )
            if step == 0:
                cond = (
                    (center == 1)
                    & (B >= 2)
                    & (B <= 6)
                    & (A == 1)
                    & ((P2 * P4 * P6) == 0)
                    & ((P4 * P6 * P8) == 0)
                )
            else:
                cond = (
                    (center == 1)
                    & (B >= 2)
                    & (B <= 6)
                    & (A == 1)
                    & ((P2 * P4 * P8) == 0)
                    & ((P2 * P6 * P8) == 0)
                )
            if np.any(cond):
                center[cond] = 0
                changed = True
    return (img * 255).astype(np.uint8)


def extract_red_masks(frame_bgr: np.ndarray, tcfg: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Return (closed_red_mask, raw_red_mask).

    - `raw_red_mask` preserves any thin white centerline printed inside the red band.
    - `closed_red_mask` bridges the thin white centerline into one solid red track band.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array(tcfg["red_hsv_low1"], np.uint8), np.array(tcfg["red_hsv_high1"], np.uint8))
    m2 = cv2.inRange(hsv, np.array(tcfg["red_hsv_low2"], np.uint8), np.array(tcfg["red_hsv_high2"], np.uint8))
    raw_mask = cv2.bitwise_or(m1, m2)

    h, w = raw_mask.shape[:2]
    # Adaptive close kernel to reliably seal thin internal white line across resolutions
    k_close = min(15, max(9, int(round(min(h, w) * 0.016)) | 1))
    closed_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, np.ones((k_close, k_close), np.uint8))
    closed_mask = cv2.morphologyEx(closed_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return closed_mask, raw_mask


def extract_red_mask(frame_bgr: np.ndarray, tcfg: Dict[str, Any]) -> np.ndarray:
    """Backward-compatible wrapper returning the solid closed red mask."""
    closed_mask, _ = extract_red_masks(frame_bgr, tcfg)
    return closed_mask


def _snap_path_to_white_line(
    pts: np.ndarray, band_mask: np.ndarray, raw_red_mask: np.ndarray, closed: bool
) -> Tuple[np.ndarray, int]:
    """Refine centerline waypoints onto an internal white line inside the red band when present."""
    if len(pts) < 4:
        return pts, 0
    eroded = cv2.erode(band_mask, np.ones((7, 7), np.uint8))
    white_gap = cv2.bitwise_and(eroded, cv2.bitwise_not(raw_red_mask))
    if int(np.count_nonzero(white_gap)) < 80:
        return pts, 0

    h, w = band_mask.shape
    dist_map = cv2.distanceTransform(band_mask, cv2.DIST_L2, 5)
    n = len(pts)
    snapped = pts.copy()
    hit_count = 0

    for i in range(n):
        p_prev = pts[(i - 2) % n] if closed else pts[max(0, i - 2)]
        p_next = pts[(i + 2) % n] if closed else pts[min(n - 1, i + 2)]
        tan = p_next - p_prev
        tn = float(np.linalg.norm(tan))
        if tn < 1e-6:
            continue
        nx, ny = -tan[1] / tn, tan[0] / tn
        px, py = pts[i]
        ix, iy = int(round(px)), int(round(py))
        if not (0 <= ix < w and 0 <= iy < h):
            continue
        half_w = float(dist_map[iy, ix])
        search_r = max(3, int(round(min(14.0, 0.45 * half_w))))
        hits = []
        for s in range(-search_r, search_r + 1):
            qx = int(round(px + s * nx))
            qy = int(round(py + s * ny))
            if 0 <= qx < w and 0 <= qy < h and white_gap[qy, qx] > 0:
                hits.append(s)
        # Accept only a clean thin line (reject huge missing red regions)
        if hits and len(hits) <= max(7, int(round(0.55 * half_w))):
            s_med = float(np.median(hits))
            snapped[i, 0] = px + s_med * nx
            snapped[i, 1] = py + s_med * ny
            hit_count += 1

    # Light 3-point smoothing to remove 1-pixel quantization jitter after snapping
    if hit_count > 0 and n >= 5:
        k = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        pad_mode = "wrap" if closed else "edge"
        sx = np.convolve(np.pad(snapped[:, 0], 1, mode=pad_mode), k, mode="valid")
        sy = np.convolve(np.pad(snapped[:, 1], 1, mode=pad_mode), k, mode="valid")
        snapped = np.column_stack([sx, sy])

    return snapped, hit_count


def _smooth_corners_within_band(
    pts: np.ndarray,
    band_mask: np.ndarray,
    px2cm: float,
    closed: bool,
    smooth_cm: float,
    max_offset_cm: float,
    spacing_cm: float = 0.0,
) -> np.ndarray:
    """Round sharp corners into smooth racing-line arcs guaranteed to stay inside the red band."""
    if smooth_cm <= 0.1 or max_offset_cm <= 0.05 or len(pts) < 10:
        return pts

    n = len(pts)
    pts_ext = np.vstack([pts, pts[0:1]]) if closed else pts
    ds_px = float(np.mean(np.linalg.norm(np.diff(pts_ext, axis=0), axis=1)))
    ds_cm = max(1e-3, ds_px * max(1e-6, px2cm))
    sigma_steps = smooth_cm / ds_cm
    radius = max(2, min(n // 3, int(round(2.5 * sigma_steps))))
    k_idx = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (k_idx / max(0.5, sigma_steps)) ** 2)
    kernel /= np.sum(kernel)

    if closed:
        px = np.convolve(np.pad(pts[:, 0], radius, mode="wrap"), kernel, mode="valid")
        py = np.convolve(np.pad(pts[:, 1], radius, mode="wrap"), kernel, mode="valid")
        smoothed = np.column_stack([px, py])
    else:
        px = np.convolve(np.pad(pts[:, 0], radius, mode="edge"), kernel, mode="valid")
        py = np.convolve(np.pad(pts[:, 1], radius, mode="edge"), kernel, mode="valid")
        smoothed = np.column_stack([px, py])
        # Pin endpoints smoothly so START and END remain exact
        taper = np.ones(n, dtype=np.float64)
        k_end = min(n // 4, max(4, int(round(radius * 0.7))))
        ramp = np.linspace(0.0, 1.0, k_end)
        taper[:k_end] = ramp
        taper[-k_end:] = ramp[::-1]
        smoothed = pts + (smoothed - pts) * taper[:, None]

    h, w = band_mask.shape
    dist_map = cv2.distanceTransform(band_mask, cv2.DIST_L2, 5)
    max_off_px = max_offset_cm / max(1e-6, px2cm)
    out = pts.copy()

    for i in range(n):
        delta = smoothed[i] - pts[i]
        dnorm = float(np.linalg.norm(delta))
        if dnorm < 1e-6:
            continue
        ix = max(0, min(w - 1, int(round(pts[i, 0]))))
        iy = max(0, min(h - 1, int(round(pts[i, 1]))))
        hw = float(dist_map[iy, ix])
        allowed = min(max_off_px, max(0.0, 0.55 * hw))
        if dnorm > allowed:
            delta = delta * (allowed / dnorm)
        cand = pts[i] + delta
        cx = max(0, min(w - 1, int(round(cand[0]))))
        cy = max(0, min(h - 1, int(round(cand[1]))))
        if dist_map[cy, cx] >= 0.30 * hw:
            out[i] = cand
        else:
            lo, hi = 0.0, 1.0
            for _ in range(5):
                mid = 0.5 * (lo + hi)
                c = pts[i] + mid * delta
                mx = max(0, min(w - 1, int(round(c[0]))))
                my = max(0, min(h - 1, int(round(c[1]))))
                if dist_map[my, mx] >= 0.30 * hw:
                    lo = mid
                else:
                    hi = mid
            out[i] = pts[i] + lo * delta

    return _resample_by_spacing(out, px2cm, spacing_cm, closed=closed, fallback_num_points=n)


def _orient_and_roll_closed_loop(
    pts: np.ndarray, direction: str = "ccw", start_position: str = "bottom"
) -> np.ndarray:
    """Ensure canonical winding direction ('ccw' or 'cw') and roll index 0 to start_position."""
    if len(pts) < 3:
        return pts

    # Signed area in image coords (y downward): negative = CCW, positive = CW
    x, y = pts[:, 0], pts[:, 1]
    signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    want_ccw = str(direction).lower() == "ccw"
    if (want_ccw and signed_area > 0) or (not want_ccw and signed_area < 0):
        pts = pts[::-1].copy()

    cx = float(np.mean(pts[:, 0]))
    cy = float(np.mean(pts[:, 1]))
    x_min, x_max = float(np.min(pts[:, 0])), float(np.max(pts[:, 0]))
    y_min, y_max = float(np.min(pts[:, 1])), float(np.max(pts[:, 1]))
    span_x = max(1.0, x_max - x_min)
    span_y = max(1.0, y_max - y_min)

    sp = str(start_position).lower()
    if sp == "top":
        band = np.where(pts[:, 1] <= y_min + 0.08 * span_y)[0]
        start_idx = int(band[np.argmin(np.abs(pts[band, 0] - cx))]) if len(band) else int(np.argmin(pts[:, 1]))
    elif sp == "left":
        band = np.where(pts[:, 0] <= x_min + 0.08 * span_x)[0]
        start_idx = int(band[np.argmin(np.abs(pts[band, 1] - cy))]) if len(band) else int(np.argmin(pts[:, 0]))
    elif sp == "right":
        band = np.where(pts[:, 0] >= x_max - 0.08 * span_x)[0]
        start_idx = int(band[np.argmin(np.abs(pts[band, 1] - cy))]) if len(band) else int(np.argmax(pts[:, 0]))
    elif sp == "bottom_right":
        start_idx = int(np.argmin((pts[:, 0] - x_max) ** 2 + (pts[:, 1] - y_max) ** 2))
    elif sp == "bottom_left":
        start_idx = int(np.argmin((pts[:, 0] - x_min) ** 2 + (pts[:, 1] - y_max) ** 2))
    else:  # "bottom" (default: bottom-center of any closed shape)
        band = np.where(pts[:, 1] >= y_max - 0.08 * span_y)[0]
        start_idx = int(band[np.argmin(np.abs(pts[band, 0] - cx))]) if len(band) else int(np.argmax(pts[:, 1]))

    return np.roll(pts, -start_idx, axis=0)


def _pick_largest_closed_band(
    contours: List[np.ndarray], hierarchy: Optional[np.ndarray], min_area: int
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Pick the largest top-level red contour that encloses an interior hole (any closed shape)."""
    if not contours or hierarchy is None:
        return None, None

    best_outer = None
    best_hole = None
    best_area = 0.0

    for i, c in enumerate(contours):
        if hierarchy[0][i][3] != -1:
            continue
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        # Find largest interior hole
        hole_c = None
        hole_area = 0.0
        child = hierarchy[0][i][2]
        while child != -1:
            ha = cv2.contourArea(contours[child])
            if ha > 400 and ha > hole_area:
                hole_area = ha
                hole_c = contours[child]
            child = hierarchy[0][child][0]
        if hole_c is not None and area > best_area:
            best_area = area
            best_outer = c
            best_hole = hole_c

    return best_outer, best_hole


def _extract_closed_band_centerline(
    outer_cnt: np.ndarray,
    hole_cnt: np.ndarray,
    shape_hw: Tuple[int, int],
    raw_red_mask: np.ndarray,
    px2cm: float,
    spacing_cm: float,
    fallback_num_points: int,
    direction: str,
    start_position: str,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Extract ordered centerline of ANY closed band via medial zero-level-set (d_out == d_in) + white-line snap."""
    h, w = shape_hw
    outer_filled = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(outer_filled, [outer_cnt], -1, 255, thickness=cv2.FILLED)
    hole_filled = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(hole_filled, [hole_cnt], -1, 255, thickness=cv2.FILLED)
    band_mask = cv2.bitwise_and(outer_filled, cv2.bitwise_not(hole_filled))

    # Medial zero-level-set: exact equidistance between outer and inner boundaries
    d_out = cv2.distanceTransform(outer_filled, cv2.DIST_L2, 5)
    d_in = cv2.distanceTransform(cv2.bitwise_not(hole_filled), cv2.DIST_L2, 5)
    inner_region = ((d_out >= d_in) & (outer_filled > 0)).astype(np.uint8) * 255

    mid_cnts, _ = cv2.findContours(inner_region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not mid_cnts:
        return np.empty((0, 2), dtype=np.float64), band_mask, 0

    mid_cnt = max(mid_cnts, key=cv2.contourArea)
    pts = mid_cnt.reshape(-1, 2).astype(np.float64)
    pts = _resample_by_spacing(pts, px2cm, spacing_cm, closed=True, fallback_num_points=fallback_num_points)
    pts = _orient_and_roll_closed_loop(pts, direction=direction, start_position=start_position)
    pts, white_hits = _snap_path_to_white_line(pts, band_mask, raw_red_mask, closed=True)
    return pts, band_mask, white_hits


def _extract_open_band_centerline(
    band_mask: np.ndarray,
    raw_red_mask: np.ndarray,
    start_hint_xy: Tuple[float, float],
    end_hint_xy: Optional[Tuple[float, float]],
    px2cm: float,
    spacing_cm: float,
    fallback_num_points: int,
) -> Tuple[np.ndarray, int]:
    """Extract ordered centerline of an open red band via thinning + spur pruning + chain walk (no BFS)."""
    h, w = band_mask.shape
    scale = 1.0
    work = band_mask
    if max(h, w) > 360:
        scale = 360.0 / max(h, w)
        work = cv2.resize(band_mask, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_NEAREST)

    work = cv2.morphologyEx(work, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    dt = cv2.distanceTransform(work, cv2.DIST_L2, 5)
    band_hw = float(np.percentile(dt[dt > 0], 80)) if np.any(dt > 0) else 8.0

    skel = _zhang_suen_thinning(work)
    ys, xs = np.where(skel > 0)
    if len(xs) < 10:
        return np.empty((0, 2), dtype=np.float64), 0

    pts = np.column_stack([xs, ys])
    coord_to_idx = {(int(x), int(y)): i for i, (x, y) in enumerate(pts)}
    adj: List[List[int]] = [[] for _ in range(len(pts))]
    neighbors = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
    for i, (x, y) in enumerate(pts):
        for dx, dy in neighbors:
            j = coord_to_idx.get((int(x + dx), int(y + dy)))
            if j is not None:
                adj[i].append(j)

    sx, sy = start_hint_xy[0] * scale, start_hint_xy[1] * scale
    start_idx = int(np.argmin(np.sum((pts - np.array([sx, sy])) ** 2, axis=1)))
    if end_hint_xy is not None:
        ex, ey = end_hint_xy[0] * scale, end_hint_xy[1] * scale
        end_idx = int(np.argmin(np.sum((pts - np.array([ex, ey])) ** 2, axis=1)))
    else:
        end_idx = -1

    # 1. Iterative spur pruning: remove short degree-1 corner/end spurs without touching start/end branches
    spur_max = max(8, int(round(2.2 * band_hw)))
    active = np.ones(len(pts), dtype=bool)
    for _ in range(8):
        removed_any = False
        leaves = [i for i in range(len(pts)) if active[i] and sum(1 for nb in adj[i] if active[nb]) == 1]
        for leaf in leaves:
            if not active[leaf] or leaf == start_idx or leaf == end_idx:
                continue
            chain = [leaf]
            prev = -1
            cur = leaf
            hit_junction = False
            protected = False
            while len(chain) <= spur_max:
                nbs = [nb for nb in adj[cur] if active[nb] and nb != prev]
                if len(nbs) == 0:
                    break
                if len(nbs) >= 2:
                    hit_junction = True
                    break
                nxt = nbs[0]
                if nxt == start_idx or nxt == end_idx:
                    protected = True
                    break
                chain.append(nxt)
                prev, cur = cur, nxt
            if hit_junction and not protected and len(chain) <= spur_max:
                for node in chain[:-1]:  # Keep the junction pixel itself
                    active[node] = False
                removed_any = True
        if not removed_any:
            break

    active_ids = np.where(active)[0]
    if len(active_ids) < 2:
        return np.empty((0, 2), dtype=np.float64), 0

    start_idx = int(active_ids[np.argmin(np.sum((pts[active_ids] - np.array([sx, sy])) ** 2, axis=1))])
    if end_hint_xy is not None:
        end_idx = int(active_ids[np.argmin(np.sum((pts[active_ids] - np.array([ex, ey])) ** 2, axis=1))])
    else:
        end_idx = -1

    # 2. Heading-guided chain walk (with DFS fallback if a stray branch ever blocks the greedy walk)
    def _walk_greedy(src: int, dst: int) -> List[int]:
        visited = {src}
        path = [src]
        cur = src
        while cur != dst:
            cands = [nb for nb in adj[cur] if active[nb] and nb not in visited]
            if not cands:
                break
            if len(cands) == 1:
                nxt = cands[0]
            else:
                if len(path) >= 4:
                    heading = pts[cur].astype(np.float64) - pts[path[-4]].astype(np.float64)
                    hn = float(np.linalg.norm(heading))
                    heading = heading / hn if hn > 1e-6 else np.zeros(2)
                else:
                    heading = np.zeros(2)

                def _score(nb: int) -> Tuple[int, float]:
                    cont = sum(1 for nb2 in adj[nb] if active[nb2] and nb2 not in visited and nb2 != cur)
                    v = pts[nb].astype(np.float64) - pts[cur].astype(np.float64)
                    vn = float(np.linalg.norm(v))
                    align = float(np.dot(v / max(1e-6, vn), heading)) if np.any(heading) else 0.0
                    is_4 = 1.0 if vn < 1.1 else 0.0
                    return (1 if cont > 0 or nb == dst else 0, align + 0.15 * is_4)

                nxt = max(cands, key=_score)
            visited.add(nxt)
            path.append(nxt)
            cur = nxt
        return path

    path_idx = _walk_greedy(start_idx, end_idx)

    # If end_idx was specified and greedy walk stopped far away due to an unpruned fork, backtrack via DFS
    if end_idx != -1 and path_idx[-1] != end_idx:
        dist_left = float(np.linalg.norm(pts[path_idx[-1]] - pts[end_idx]))
        if dist_left > 15.0:
            visited_dfs = {start_idx}
            stack: List[Tuple[int, List[int]]] = [(start_idx, [start_idx])]
            best_path = path_idx
            best_dist = dist_left
            while stack:
                u, p = stack.pop()
                if u == end_idx:
                    best_path = p
                    break
                du = float(np.linalg.norm(pts[u] - pts[end_idx]))
                if du < best_dist:
                    best_dist = du
                    best_path = p
                cands = [nb for nb in adj[u] if active[nb] and nb not in visited_dfs]
                # Push farther candidates first so closer/aligned candidates pop first
                cands.sort(key=lambda nb: float(np.linalg.norm(pts[nb] - pts[end_idx])), reverse=True)
                for nb in cands:
                    visited_dfs.add(nb)
                    stack.append((nb, p + [nb]))
            path_idx = best_path

    ordered = pts[path_idx].astype(np.float64) / scale
    if len(ordered) >= 7:
        win = 7
        kernel = np.ones(win) / win
        pad = win // 2
        px = np.convolve(np.pad(ordered[:, 0], pad, mode="edge"), kernel, mode="valid")
        py = np.convolve(np.pad(ordered[:, 1], pad, mode="edge"), kernel, mode="valid")
        ordered = np.column_stack([px, py])

    ordered = _resample_by_spacing(ordered, px2cm, spacing_cm, closed=False, fallback_num_points=fallback_num_points)
    ordered, white_hits = _snap_path_to_white_line(ordered, band_mask, raw_red_mask, closed=False)
    return ordered, white_hits


def _estimate_circle_params_if_circular(wps: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """Return (cx, cy, r_px) if the closed trajectory is geometrically close to a circle, else None."""
    if len(wps) < 12:
        return None
    cx, cy = float(np.mean(wps[:, 0])), float(np.mean(wps[:, 1]))
    radii = np.hypot(wps[:, 0] - cx, wps[:, 1] - cy)
    r_mean = float(np.mean(radii))
    if r_mean > 10.0 and float(np.std(radii)) / r_mean < 0.04:
        return (cx, cy, r_mean)
    return None


Box = Tuple[int, int, int, int]
# Theme 2 board: centre of each part relative to the bounding box of the red track (from the project hand-out)
BOARD_B, BOARD_C, BOARD_OBSTACLE = (-0.14, 0.05), (-0.58, 0.81), (-0.26, 0.22)


def pick_board_part(boxes: List[Box], red_bbox: Box, rel: Tuple[float, float]) -> Optional[Box]:
    """Box closest to the place where the hand-out puts this part next to the red track (None if nothing is near it)."""
    x, y, w, h = red_bbox
    ex, ey = x + rel[0] * w, y + rel[1] * h
    dist = lambda b: float(np.hypot(b[0] + 0.5 * b[2] - ex, b[1] + 0.5 * b[3] - ey))
    best = min(boxes, key=dist, default=None)
    return best if best is not None and dist(best) <= 0.20 * h else None


def parts_of_board(boxes: List[Box], red_bbox: Box) -> List[Box]:
    """Keep boxes left of the red track within one board width: R422 has two Theme 2 boards side by side."""
    x, _, w, _ = red_bbox
    return [b for b in boxes if -1.2 * w <= b[0] + 0.5 * b[2] - x <= 0.35 * w]


def track_choice_score(area: float, bbox: Box, frame_w: int) -> float:
    """Which red track is meant if several are visible: large, near the image centre and not cut off by the frame."""
    x, _, w, _ = bbox
    cut = x <= 2 or x + w >= frame_w - 2
    return area * (0.4 if cut else 1.0) * (1.0 - 0.35 * abs(x + 0.5 * w - 0.5 * frame_w) / max(1.0, 0.5 * frame_w))


def extract_scene_reference(bg_bgr: np.ndarray, cfg: Dict[str, Any]) -> SceneReference:
    """Extract reference trajectory and Theme 2 zones from background frame.

    - `theme1` (also accepts legacy `theme1_circle` / `theme1_square`):
      Extracts ANY closed red track shape directly from the camera image (medial centerline +
      internal white-line snap + band-safe corner rounding).
    - `theme2_race` (also accepts `theme2`):
      Extracts open S-track centerline (thinning + spur pruning + chain walk + band-safe corner
      rounding) plus Blue Zones B/C and black obstacle.
    """
    mode = normalize_mode(cfg["project"]["mode"])
    tcfg = cfg["vision_track"]
    px2cm = float(cfg.get("camera", {}).get("px2cm", 0.4))
    h_img, w_img = bg_bgr.shape[:2]
    spacing_cm = float(tcfg.get("waypoint_spacing_cm", 2.5))
    fallback_wp = int(tcfg.get("num_waypoints", 180))
    smooth_cm = float(tcfg.get("corner_smooth_cm", 8.0))
    max_offset_cm = float(tcfg.get("corner_smooth_max_offset_cm", 4.5))
    min_track_area = int(tcfg.get("track_min_area_px", 1500))
    notes: List[str] = []

    red_mask, raw_red_mask = extract_red_masks(bg_bgr, tcfg)
    contours, hierarchy = cv2.findContours(red_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

    if mode == "theme1":
        direction = str(
            tcfg.get("loop_direction", tcfg.get("circle_direction", tcfg.get("square_direction", "ccw")))
        ).lower()
        start_pos = str(tcfg.get("loop_start_position", tcfg.get("square_start_corner", "bottom"))).lower()

        outer_c, hole_c = _pick_largest_closed_band(contours, hierarchy, min_track_area)
        if outer_c is not None and hole_c is not None:
            raw_wps, band_mask, white_hits = _extract_closed_band_centerline(
                outer_c, hole_c, (h_img, w_img), raw_red_mask, px2cm, spacing_cm, fallback_wp, direction, start_pos
            )
            if len(raw_wps) >= 3:
                wps = _smooth_corners_within_band(
                    raw_wps,
                    band_mask,
                    px2cm,
                    closed=True,
                    smooth_cm=smooth_cm,
                    max_offset_cm=max_offset_cm,
                    spacing_cm=spacing_cm,
                )
                n_final = len(wps)
                actual_ds_cm = (_polyline_length_px(wps, closed=True) * px2cm) / max(1, n_final)
                circle_params = _estimate_circle_params_if_circular(wps)
                src_desc = f"white-line snap ({white_hits}/{len(raw_wps)})" if white_hits > 0 else "medial centerline"
                shape_desc = (
                    f"circular r≈{circle_params[2]:.1f}px" if circle_params is not None else "arbitrary closed loop"
                )
                notes.append(
                    f"Theme 1 loop extracted ({shape_desc}, {n_final} pts @ {actual_ds_cm:.2f}cm, "
                    f"{src_desc}, dir={direction}, corner_smooth={smooth_cm:.1f}cm)"
                )
                return SceneReference(
                    waypoints_px=wps,
                    closed_loop=True,
                    red_mask=red_mask,
                    circle_params=circle_params,
                    notes=notes,
                    sharp_px=raw_wps,
                )

        # Fallback if no closed red loop found
        cx, cy = w_img * 0.5, h_img * 0.48
        r_mid = min(w_img, h_img) * 0.32
        dir_sign = -1.0 if direction == "ccw" else 1.0
        circ_cm = 2.0 * np.pi * r_mid * px2cm
        n_fb = max(24, min(600, int(round(circ_cm / spacing_cm)))) if spacing_cm > 0 else fallback_wp
        angles = np.deg2rad(90.0) + dir_sign * np.linspace(0.0, 2.0 * np.pi, n_fb, endpoint=False)
        wps = np.column_stack([cx + r_mid * np.cos(angles), cy + r_mid * np.sin(angles)])
        notes.append("WARNING: 未偵測到封閉紅色軌跡，改用預設畫面中央圓形軌跡！請檢查 HSV 與 ROI。")
        return SceneReference(
            waypoints_px=wps,
            closed_loop=True,
            red_mask=red_mask,
            circle_params=(float(cx), float(cy), float(r_mid)),
            notes=notes,
            found=False,
        )

    # Theme 2: Open S-track + Blue squares (B & C) + Black obstacle
    hsv = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2HSV)
    blue_mask = cv2.inRange(hsv, np.array(tcfg["blue_hsv_low"], np.uint8), np.array(tcfg["blue_hsv_high"], np.uint8))
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    blue_cnts, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_blue = int(tcfg.get("blue_min_area_px", 200))
    blue_boxes = [cv2.boundingRect(c) for c in blue_cnts if cv2.contourArea(c) >= min_blue]

    # Red component of the open track; the blue squares and the obstacle must belong to the same board
    main_cnt = max(
        (c for c in contours if cv2.contourArea(c) >= min_track_area),
        key=lambda c: track_choice_score(cv2.contourArea(c), cv2.boundingRect(c), w_img),
        default=None,
    )
    red_box = cv2.boundingRect(main_cnt) if main_cnt is not None else None
    if red_box is not None:
        blue_boxes = parts_of_board(blue_boxes, red_box)
    blue_boxes.sort(key=lambda b: b[1] + 0.5 * b[3])  # top to bottom
    zone_b_bbox = blue_boxes[0] if len(blue_boxes) >= 1 else None
    zone_c_bbox = blue_boxes[-1] if len(blue_boxes) >= 2 else None
    if red_box is not None:
        zone_b_bbox = pick_board_part(blue_boxes, red_box, BOARD_B) or zone_b_bbox
        zone_c_bbox = pick_board_part(blue_boxes, red_box, BOARD_C) or zone_c_bbox
    centre = lambda b: None if b is None else (b[0] + b[2] * 0.5, b[1] + b[3] * 0.5)
    zone_b_px, zone_c_px = centre(zone_b_bbox), centre(zone_c_bbox)

    # Black obstacle detection (for visualization)
    black_mask = cv2.inRange(
        hsv,
        np.array([0, 0, 0], np.uint8),
        np.array([179, int(tcfg.get("black_s_max", 90)), int(tcfg.get("black_v_max", 65))], np.uint8),
    )
    black_cnts, _ = cv2.findContours(black_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    obs_bbox = None
    min_blk = int(tcfg.get("black_min_area_px", 500))
    blk_valid = [c for c in black_cnts if cv2.contourArea(c) >= min_blk]
    if red_box is not None:
        obs_bbox = pick_board_part([cv2.boundingRect(c) for c in blk_valid], red_box, BOARD_OBSTACLE)
    if obs_bbox is None and blk_valid:
        obs_bbox = cv2.boundingRect(max(blk_valid, key=cv2.contourArea))

    if main_cnt is not None:
        comp_mask = np.zeros_like(red_mask)
        cv2.drawContours(comp_mask, [main_cnt], -1, 255, thickness=cv2.FILLED)
        ry, rx = np.where(comp_mask > 0)
        y_max = float(np.max(ry))
        bottom_pts = np.column_stack([rx[ry > y_max - 25], ry[ry > y_max - 25]])
        start_hint = (float(np.mean(bottom_pts[:, 0])), float(np.max(bottom_pts[:, 1])))
        end_hint = zone_b_px if zone_b_px is not None else (float(np.min(rx)), float(np.min(ry)))

        raw_wps, white_hits = _extract_open_band_centerline(
            comp_mask, raw_red_mask, start_hint, end_hint, px2cm, spacing_cm, fallback_wp
        )
        if len(raw_wps) >= 2:
            wps = _smooth_corners_within_band(
                raw_wps,
                comp_mask,
                px2cm,
                closed=False,
                smooth_cm=smooth_cm,
                max_offset_cm=max_offset_cm,
                spacing_cm=spacing_cm,
            )
            n_final = len(wps)
            actual_ds_cm = (_polyline_length_px(wps, closed=False) * px2cm) / max(1, n_final - 1)
            src_desc = f"white-line snap ({white_hits}/{len(raw_wps)})" if white_hits > 0 else "pruned medial chain"
            notes.append(
                f"Theme 2 open track extracted ({n_final} pts @ {actual_ds_cm:.2f}cm, "
                f"{src_desc}, corner_smooth={smooth_cm:.1f}cm)"
            )
        else:
            wps = np.array([[w_img * 0.78, h_img * 0.85], [w_img * 0.65, h_img * 0.18]], dtype=np.float64)
            notes.append("WARNING: S軌跡中線提取失敗，使用預設路徑。")
    else:
        wps = np.array(
            [
                [w_img * 0.82, h_img * 0.86],
                [w_img * 0.82, h_img * 0.65],
                [w_img * 0.62, h_img * 0.65],
                [w_img * 0.62, h_img * 0.42],
                [w_img * 0.82, h_img * 0.42],
                [w_img * 0.78, h_img * 0.25],
                [w_img * 0.62, h_img * 0.16],
            ],
            dtype=np.float64,
        )
        wps = _resample_by_spacing(wps, px2cm, spacing_cm, closed=False, fallback_num_points=fallback_wp)
        notes.append("WARNING: 未偵測到 Theme 2 紅色軌跡，使用預設路徑。")

    if zone_b_px is None:
        zone_b_px = (float(wps[-1, 0]) - 40.0, float(wps[-1, 1]))
        notes.append("WARNING: 未偵測到上方藍方塊 B，使用路徑終點附近預設。")
    if zone_c_px is None:
        zone_c_px = (w_img * 0.48, h_img * 0.78)
        notes.append("WARNING: 未偵測到下方藍方塊 C，使用預設座標。")

    return SceneReference(
        waypoints_px=wps,
        closed_loop=False,
        red_mask=red_mask,
        zone_b_px=zone_b_px,
        zone_c_px=zone_c_px,
        zone_b_bbox=zone_b_bbox,
        zone_c_bbox=zone_c_bbox,
        obstacle_bbox=obs_bbox,
        notes=notes,
    )


class LaserSpotDetector:
    """Detects red or green laser pointer dot on the wall while rejecting drone body reflections."""

    def __init__(self, cfg: Dict[str, Any]):
        lcfg = cfg["vision_laser"]
        self.color = str(lcfg.get("color", "red")).lower()
        self.red_low1 = np.array(lcfg["red_hsv_low1"], np.uint8)
        self.red_high1 = np.array(lcfg["red_hsv_high1"], np.uint8)
        self.red_low2 = np.array(lcfg["red_hsv_low2"], np.uint8)
        self.red_high2 = np.array(lcfg["red_hsv_high2"], np.uint8)
        self.green_low = np.array(lcfg["green_hsv_low"], np.uint8)
        self.green_high = np.array(lcfg["green_hsv_high"], np.uint8)
        self.min_v = int(lcfg.get("min_brightness_v", 210))
        self.min_area = int(lcfg.get("min_area_px", 3))
        self.max_area = int(lcfg.get("max_area_px", 650))
        self.ema_alpha = float(lcfg.get("ema_alpha", 0.65))
        self.ignore_r = float(lcfg.get("ignore_drone_radius_px", 35.0))
        self.smooth_pos: Optional[np.ndarray] = None
        self.min_v_map: Optional[np.ndarray] = None  # brightness a spot needs at every pixel, see learn()

    def _color_mask(self, hsv: np.ndarray, widen: Tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
        """Pixels with the colour of the laser; widen = extra room for (hue, saturation, value)."""
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for low, high in (
            [(self.green_low, self.green_high)] if self.color == "green"
            else [(self.red_low1, self.red_high1), (self.red_low2, self.red_high2)]
        ):
            a = np.maximum(low.astype(int) - widen, 0).astype(np.uint8)
            b = np.minimum(high.astype(int) + (widen[0], 0, 0), 255).astype(np.uint8)
            mask |= cv2.inRange(hsv, a, b)
        return mask

    def learn(self, frames_bgr: List[np.ndarray]) -> None:
        """Remember what looks like a laser spot before take-off (red track, edges of the blue squares).

        A spot on such a place must be clearly brighter than the background; everywhere else nothing changes.
        """
        hsv = cv2.cvtColor(np.median(np.stack(frames_bgr[-15:]), axis=0).astype(np.uint8), cv2.COLOR_BGR2HSV)
        like = cv2.dilate(self._color_mask(hsv, (8, 14, 60)), np.ones((7, 7), np.uint8)) > 0
        v = cv2.dilate(hsv[:, :, 2], np.ones((5, 5), np.uint8)).astype(np.float32)
        self.min_v_map = np.where(like, np.clip(1.15 * v + 15.0, self.min_v + 25.0, 250.0), float(self.min_v))

    def detect(
        self, frame_bgr: np.ndarray, drone_px: Optional[Tuple[float, float]] = None
    ) -> Optional[Tuple[float, float]]:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask = self._color_mask(hsv)

        # Require bright spot core
        v_chan = hsv[:, :, 2]
        known = self.min_v_map is not None and self.min_v_map.shape == v_chan.shape
        mask[v_chan < (self.min_v_map if known else self.min_v)] = 0

        if drone_px is not None and self.ignore_r > 0:
            cv2.circle(mask, (int(round(drone_px[0])), int(round(drone_px[1]))), int(self.ignore_r), 0, -1)

        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        best_score = -1.0
        best_pt = None
        for idx in range(1, num_labels):
            area = float(stats[idx, cv2.CC_STAT_AREA])
            if self.min_area <= area <= self.max_area:
                cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
                ix = max(0, min(v_chan.shape[1] - 1, int(round(cx))))
                iy = max(0, min(v_chan.shape[0] - 1, int(round(cy))))
                score = float(v_chan[iy, ix]) + 0.1 * area
                if score > best_score:
                    best_score = score
                    best_pt = np.array([cx, cy], dtype=np.float64)

        if best_pt is None:
            return None

        if self.smooth_pos is None:
            self.smooth_pos = best_pt
        else:
            self.smooth_pos = self.ema_alpha * best_pt + (1.0 - self.ema_alpha) * self.smooth_pos
        return float(self.smooth_pos[0]), float(self.smooth_pos[1])


def generate_synthetic_wall(mode: str, width: int = 1280, height: int = 720) -> np.ndarray:
    """Create a realistic synthetic R422 wall board image for dry-run offline testing.

    Supported `mode` / synthetic shape names:
    - 'theme1' / 'theme1_circle' / 'synthetic_circle': Circle board
    - 'theme1_square' / 'synthetic_square': Slightly perspective-tilted Square board
    - 'synthetic_custom': Arbitrary closed polygon (rounded pentagon/tilted trapezoid)
    - 'theme2_race' / 'theme2': Theme 2 S-track + blue boxes B/C + black obstacle
    """
    m = str(mode).strip().lower()
    img = np.full((height, width, 3), (232, 234, 236), dtype=np.uint8)
    cv2.rectangle(img, (0, int(height * 0.93)), (width, height), (145, 165, 185), -1)

    red_bgr = (35, 35, 210)
    white_bgr = (242, 244, 245)
    black_bgr = (30, 30, 30)
    blue_bgr = (205, 130, 35)

    if m in ("theme1", "theme1_circle", "synthetic", "synthetic_circle"):
        center = (width // 2, int(height * 0.48))
        r = int(height * 0.34)
        cv2.circle(img, center, r, red_bgr, 46)
        cv2.circle(img, center, r, white_bgr, 6)
        cv2.drawMarker(img, center, black_bgr, cv2.MARKER_CROSS, 30, 4)
    elif m in ("theme1_square", "synthetic_square"):
        side = int(height * 0.64)
        x0, y0 = (width - side) // 2, int(height * 0.15)
        # Slightly tilted quadrilateral to test perspective invariance
        quad = np.array(
            [
                [x0 + 14, y0 + 6],
                [x0 + side - 6, y0 - 8],
                [x0 + side + 10, y0 + side + 4],
                [x0 - 8, y0 + side + 10],
            ],
            dtype=np.int32,
        )
        cv2.polylines(img, [quad], True, red_bgr, 46)
        cv2.polylines(img, [quad], True, white_bgr, 6)
        cv2.drawMarker(img, (width // 2, y0 + side // 2), black_bgr, cv2.MARKER_CROSS, 30, 4)
    elif m in ("synthetic_custom", "theme1_custom"):
        # Arbitrary closed pentagon loop (tests full shape-agnostic Theme 1)
        cx, cy = width // 2, int(height * 0.49)
        r = int(height * 0.34)
        angs = np.deg2rad([90, 18, -54, -126, -198])
        poly = np.column_stack([cx + r * np.cos(angs), cy - r * np.sin(angs)]).astype(np.int32)
        cv2.polylines(img, [poly], True, red_bgr, 46)
        cv2.polylines(img, [poly], True, white_bgr, 6)
        cv2.drawMarker(img, (cx, cy), black_bgr, cv2.MARKER_CROSS, 30, 4)
    else:
        # Theme 2 S-track on right half + blue boxes B/C + black obstacle
        pts = np.array(
            [
                [int(width * 0.80), int(height * 0.84)],
                [int(width * 0.80), int(height * 0.66)],
                [int(width * 0.62), int(height * 0.66)],
                [int(width * 0.62), int(height * 0.44)],
                [int(width * 0.80), int(height * 0.44)],
            ],
            dtype=np.int32,
        )
        cv2.polylines(img, [pts], False, red_bgr, 44)
        cx, cy = int(width * 0.62), int(height * 0.44)
        rx, ry = int(width * 0.18), int(height * 0.27)
        cv2.ellipse(img, (cx, cy), (rx, ry), 0, 270, 360, red_bgr, 44)
        cv2.rectangle(
            img,
            (int(width * 0.54), int(height * 0.13)),
            (int(width * 0.60), int(height * 0.21)),
            blue_bgr,
            -1,
        )
        cv2.rectangle(
            img,
            (int(width * 0.43), int(height * 0.26)),
            (int(width * 0.58), int(height * 0.33)),
            black_bgr,
            -1,
        )
        cv2.rectangle(
            img,
            (int(width * 0.43), int(height * 0.74)),
            (int(width * 0.49), int(height * 0.82)),
            blue_bgr,
            -1,
        )
    return img


def line_problem(frame: np.ndarray, cfg: Dict[str, Any], line_px: Optional[np.ndarray], tol_px: float = 6.0) -> Optional[str]:
    """Is the calibrated line really on the line of this picture? None = yes, "covered" = line not completely visible, "moved"."""
    ref = extract_scene_reference(frame, cfg)
    if not ref.found:
        return "covered"
    if line_px is None:
        return None
    a, b = np.asarray(ref.waypoints_px, float), np.asarray(line_px, float)
    d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    return "moved" if max(d.min(1).mean(), d.min(0).mean()) > tol_px else None
