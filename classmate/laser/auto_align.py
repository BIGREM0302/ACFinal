"""Automatic third-course board detection and 6-DoF camera pose estimation.

Detects the high-contrast red track, blue squares (B and C), and black obstacle
from a single camera frame, builds an initial homography from their known board
coordinates in ``laser.yaml``, refines the 6-DoF camera pose (``camera_right``,
``camera_height``, ``camera_board``, pitch, yaw, roll) against the full red
track contour + B/C/black silhouettes, and checks projection residuals and IoU.

Board coordinates in this module follow ``laser.yaml`` / ``capture.py``:
x = right from board centre [cm], h = height above the floor [cm].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares

FOCAL_PX_1280 = 968.0


@dataclass
class BoardModel:
    board_width: float
    board_height: float
    red_poly_cm: np.ndarray        # (N, 2) closed polygon (x, h) in cm
    b_box_cm: np.ndarray           # (4, 2) TL, TR, BR, BL
    c_box_cm: np.ndarray           # (4, 2) TL, TR, BR, BL
    black_box_cm: np.ndarray       # (4, 2) TL, TR, BR, BL
    b_center: np.ndarray           # (2,)
    c_center: np.ndarray           # (2,)
    black_center: np.ndarray       # (2,)
    a_bottom: np.ndarray           # (2,)
    board_corners_cm: np.ndarray   # (4, 2) TL, TR, BR, BL
    ref_points_cm: np.ndarray      # (K, 2) sample points around red + B + C + black edges
    ref_kind: np.ndarray           # (K,) 0=red, 1=blue, 2=black
    coarse_corners_cm: np.ndarray  # (M, 2) sharp outer corners for initial PnP/H


@dataclass
class AlignResult:
    ok: bool
    reason: str
    matrix: Optional[np.ndarray] = None           # (3, 3) board (x, h) -> full px
    camera_pose: Optional[Dict[str, Any]] = None  # camera_right, camera_height, camera_board, ...
    board_pixels: Optional[np.ndarray] = None     # (4, 2) TL, TR, BR, BL white board corners
    red_iou: float = 0.0
    blue_iou: float = 0.0
    black_iou: float = 0.0
    rmse_px: float = 999.0
    info: Optional[Dict[str, Any]] = None         # same schema as capture.geometry()


def _rect_corners(cx: float, cy: float, w: float, h: float) -> np.ndarray:
    hw, hh = 0.5 * w, 0.5 * h
    return np.array([[cx - hw, cy + hh], [cx + hw, cy + hh], [cx + hw, cy - hh], [cx - hw, cy - hh]], float)


def _sample_poly(poly: np.ndarray, step_cm: float = 4.0) -> np.ndarray:
    pts: List[np.ndarray] = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        dist = float(np.linalg.norm(b - a))
        m = max(1, int(round(dist / step_cm)))
        t = np.linspace(0.0, 1.0, m, endpoint=False)[:, None]
        pts.append(a + t * (b - a))
    return np.vstack(pts)


def board_model(cfg: Dict[str, Any]) -> BoardModel:
    g, s = cfg["geometry"], cfg["survey"]
    bw, bh = float(g["board_width"]), float(g["board_height"])
    rw = 0.5 * float(g["red_width"])
    ax = float(s["A_x"])
    bx, bh_c = float(s["B_x"]), float(g["B_height"])
    cx, ch_c = float(s["C_x"]), float(g["C_height"])
    b_half = 0.5 * float(g["blue_side"])
    ow, oh = float(g["obstacle_width"]), float(g["obstacle_height"])
    ox_l = float(s["obstacle_left_x"])
    obs_top = bh_c - b_half - float(g["B_bottom_to_obstacle_top"])
    obs_cy = obs_top - 0.5 * oh
    obs_cx = ox_l + 0.5 * ow

    a_bot = float(g["A_lower_edge"])
    z1 = float(g["first_turn_height"])
    xm = ax - float(g["left_length"])
    z2 = z1 + float(g["up_length"])
    xr = xm + float(g["right_length"])
    pre_y = z2 + float(g["pre_arc_up_length"])
    rad = float(g["arc_radius"])
    arc_c = np.array([xr - rad, pre_y], float)
    b_right = bx + b_half

    ang_out = np.linspace(0.0, 0.5 * np.pi, 48)
    ang_in = np.linspace(0.5 * np.pi, 0.0, 48)
    arc_outer = arc_c + (rad + rw) * np.c_[np.cos(ang_out), np.sin(ang_out)]
    arc_inner = arc_c + (rad - rw) * np.c_[np.cos(ang_in), np.sin(ang_in)]

    # Exact closed red polygon in counter-clockwise / consistent order around the track
    outer = [
        [ax + rw, a_bot],
        [ax + rw, z1 + rw],
        [xm + rw, z1 + rw],
        [xm + rw, z2 - rw],
        [xr + rw, z2 - rw],
        *arc_outer.tolist(),
        *arc_inner.tolist(),
        [xr - rw, z2 + rw],
        [xm - rw, z2 + rw],
        [xm - rw, z1 - rw],
        [ax - rw, z1 - rw],
        [ax - rw, a_bot],
    ]
    red_poly = np.asarray(outer, float)
    b_box = _rect_corners(bx, bh_c, 2 * b_half, 2 * b_half)
    c_box = _rect_corners(cx, ch_c, 2 * b_half, 2 * b_half)
    black_box = _rect_corners(obs_cx, obs_cy, ow, oh)
    board_corners = np.array([[-0.5 * bw, bh], [0.5 * bw, bh], [0.5 * bw, 0.0], [-0.5 * bw, 0.0]], float)

    # Sample straight edges + arc (skip the short end-cap right at B where a white seam can exist)
    red_edge = _sample_poly(red_poly, 4.0)
    b_edge = _sample_poly(b_box, 3.0)
    c_edge = _sample_poly(c_box, 3.0)
    k_edge = _sample_poly(black_box, 3.5)
    # Exclude the red end cap touching B (near x = arc_c[0]) so white seams cannot skew the fit
    keep_red = ~(np.abs(red_edge[:, 0] - arc_c[0]) < 2.5) | (red_edge[:, 1] < bh_c - rw - 2.0)
    red_edge = red_edge[keep_red]
    ref_pts = np.vstack([red_edge, b_edge, c_edge, k_edge])
    ref_kind = np.concatenate([
        np.zeros(len(red_edge), int),
        np.ones(len(b_edge) + len(c_edge), int),
        np.full(len(k_edge), 2, int),
    ])
    coarse = np.array([
        [ax + rw, z1 + rw],
        [xm - rw, z1 - rw],
        [xm - rw, z2 + rw],
        [xr + rw, z2 - rw],
        [ax, a_bot],
        [bx, bh_c],
        [cx, ch_c],
        [obs_cx, obs_cy],
    ], float)
    return BoardModel(
        board_width=bw,
        board_height=bh,
        red_poly_cm=red_poly,
        b_box_cm=b_box,
        c_box_cm=c_box,
        black_box_cm=black_box,
        b_center=np.array([bx, bh_c], float),
        c_center=np.array([cx, ch_c], float),
        black_center=np.array([obs_cx, obs_cy], float),
        a_bottom=np.array([ax, a_bot], float),
        board_corners_cm=board_corners,
        ref_points_cm=ref_pts,
        ref_kind=ref_kind,
        coarse_corners_cm=coarse,
    )


def focal_for_size(w: int, focal_1280: float = FOCAL_PX_1280) -> float:
    return float(focal_1280) * float(w) / 1280.0


def camera_matrix(w: int, h: int, focal_px: Optional[float] = None) -> np.ndarray:
    f = focal_for_size(w) if focal_px is None else float(focal_px)
    return np.array([[f, 0.0, 0.5 * w], [0.0, f, 0.5 * h], [0.0, 0.0, 1.0]], float)


def pose_from_matrix(M: np.ndarray, w: int, h: int, focal_px: Optional[float] = None) -> Dict[str, Any]:
    """Decompose board (x, h) -> full px homography M into lens position in board coords [cm]."""
    K = camera_matrix(w, h, focal_px)
    f = float(K[0, 0])
    # H = K [r1, r2, t], with board normal pointing toward the camera (z > 0).
    H = np.linalg.inv(K) @ np.asarray(M, float)
    norm1 = float(np.linalg.norm(H[:, 0]))
    norm2 = float(np.linalg.norm(H[:, 1]))
    scale = 2.0 / max(1e-9, norm1 + norm2)
    r1 = H[:, 0] * scale
    r2 = H[:, 1] * scale
    t = H[:, 2] * scale
    if t[2] < 0:
        r1, r2, t = -r1, -r2, -t
    # Closest orthonormal basis R = [r1, r2, r3]
    r3 = np.cross(r1, r2)
    R_raw = np.column_stack([r1, r2, r3])
    U, _, Vt = np.linalg.svd(R_raw)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, 2] *= -1.0
        R = U @ Vt
    lens = -R.T @ t
    # Make sure distance to board is positive
    dist = float(abs(lens[2]))
    rvec, _ = cv.Rodrigues(R)
    return {
        "camera_right": round(float(lens[0]), 2),
        "camera_height": round(float(lens[1]), 2),
        "camera_board": round(dist, 2),
        "focal_px": round(f, 2),
        "rvec": [round(float(v), 6) for v in rvec.ravel()],
        "tvec": [round(float(v), 3) for v in t.ravel()],
        "source": "homography",
    }


def _largest_component(mask: np.ndarray, min_area: int = 300) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]], float]:
    n, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype(np.uint8))
    if n <= 1:
        return None, None, 0.0
    areas = stats[1:, cv.CC_STAT_AREA]
    idx = int(np.argmax(areas)) + 1
    area = float(stats[idx, cv.CC_STAT_AREA])
    if area < min_area:
        return None, None, 0.0
    x, y, bw, bh, _ = (int(stats[idx, k]) for k in (cv.CC_STAT_LEFT, cv.CC_STAT_TOP, cv.CC_STAT_WIDTH, cv.CC_STAT_HEIGHT, cv.CC_STAT_AREA))
    return (labels == idx).astype(np.uint8), (x, y, bw, bh), area


def _color_masks(frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    b, g, r = cv.split(frame.astype(np.int16))
    kernel = np.ones((3, 3), np.uint8)
    red = ((r > g + 35) & (r > b + 27) & (r > 90)).astype(np.uint8)
    blue = ((b > r + 32) & (b > g + 13) & (b > 80)).astype(np.uint8)
    black = (np.maximum(np.maximum(b, g), r) < 75).astype(np.uint8)
    red = cv.morphologyEx(cv.morphologyEx(red, cv.MORPH_OPEN, kernel), cv.MORPH_CLOSE, kernel)
    blue = cv.morphologyEx(cv.morphologyEx(blue, cv.MORPH_OPEN, kernel), cv.MORPH_CLOSE, kernel)
    black = cv.morphologyEx(cv.morphologyEx(black, cv.MORPH_OPEN, kernel), cv.MORPH_CLOSE, kernel)
    return red, blue, black


def _blue_candidates(blue_mask: np.ndarray) -> List[Tuple[float, np.ndarray, Tuple[int, int, int, int]]]:
    n, _, stats, centers = cv.connectedComponentsWithStats(blue_mask)
    cands: List[Tuple[float, np.ndarray, Tuple[int, int, int, int]]] = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(stats[i, k]) for k in range(5))
        if area < 400 or bw < 15 or bh < 15:
            continue
        aspect = bw / float(bh)
        fill = area / float(bw * bh)
        if 0.65 <= aspect <= 1.55 and fill >= 0.72:
            cands.append((float(area), centers[i], (x, y, bw, bh)))
    cands.sort(key=lambda t: t[0], reverse=True)
    return cands


def _find_blue_pair(blue_mask: np.ndarray) -> Optional[Tuple[Tuple[np.ndarray, Tuple[int, int, int, int]], Tuple[np.ndarray, Tuple[int, int, int, int]]]]:
    top = _blue_candidates(blue_mask)[:6]
    if len(top) < 2:
        return None
    best = None
    best_score = -1.0
    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            a1, c1, b1 = top[i]
            a2, c2, b2 = top[j]
            ratio = min(a1, a2) / float(max(a1, a2))
            if ratio < 0.55:
                continue
            dy = abs(c1[1] - c2[1])
            if dy < 2.5 * max(b1[3], b2[3]):
                continue
            score = (a1 + a2) * ratio
            if score > best_score:
                best_score = score
                pair = [(c1, b1), (c2, b2)]
                pair.sort(key=lambda t: t[0][1])
                best = (pair[0], pair[1])
    return best


def _red_components(red_mask: np.ndarray, min_area: int = 1500) -> List[Tuple[np.ndarray, Tuple[int, int, int, int], float]]:
    n, labels, stats, _ = cv.connectedComponentsWithStats(red_mask.astype(np.uint8))
    comps: List[Tuple[np.ndarray, Tuple[int, int, int, int], float]] = []
    for i in range(1, n):
        area = float(stats[i, cv.CC_STAT_AREA])
        if area < min_area:
            continue
        x, y, bw, bh, _ = (int(stats[i, k]) for k in (cv.CC_STAT_LEFT, cv.CC_STAT_TOP, cv.CC_STAT_WIDTH, cv.CC_STAT_HEIGHT, cv.CC_STAT_AREA))
        comps.append(((labels == i).astype(np.uint8), (x, y, bw, bh), area))
    comps.sort(key=lambda t: t[2], reverse=True)
    return comps


def _find_black_obstacle(black_mask: np.ndarray, b_info: Tuple[np.ndarray, Tuple[int, int, int, int]], c_info: Tuple[np.ndarray, Tuple[int, int, int, int]]) -> Optional[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
    bc, bb = b_info
    cc, cb = c_info
    b_size = 0.5 * (bb[2] + bb[3])
    # Expected vertical zone: strictly below B and strictly above C (avoids the landing pad base on the floor!)
    y_min = float(bb[1] + bb[3])
    y_max = float(cb[1])
    x_min = float(min(cc[0] - b_size, bc[0] - 3.5 * b_size))
    x_max = float(max(bc[0] + 2.5 * b_size, cc[0] + 5.0 * b_size))

    n, _, stats, centers = cv.connectedComponentsWithStats(black_mask)
    best = None
    best_score = 1e9
    for i in range(1, n):
        x, y, bw, bh, area = (int(stats[i, k]) for k in range(5))
        if area < 400 or bw < 25 or bh < 10:
            continue
        cx_i, cy_i = float(centers[i][0]), float(centers[i][1])
        if not (y_min <= cy_i <= y_max and x_min <= cx_i <= x_max):
            continue
        aspect = bw / float(bh)
        fill = area / float(bw * bh)
        if not (1.6 <= aspect <= 3.6 and fill >= 0.72):
            continue
        # Size should be close to 2.5 * 1.0 of a blue square (area ~ 2.5x blue area)
        w_ratio = bw / max(1.0, b_size)
        h_ratio = bh / max(1.0, b_size)
        if not (1.7 <= w_ratio <= 3.4 and 0.65 <= h_ratio <= 1.45):
            continue
        err = abs(w_ratio - 2.5) + abs(h_ratio - 1.0)
        if err < best_score:
            best_score = err
            best = (centers[i], (x, y, bw, bh))
    return best


def _find_red_anchors(red_mask: np.ndarray, b_info: Tuple[np.ndarray, Tuple[int, int, int, int]], c_info: Tuple[np.ndarray, Tuple[int, int, int, int]]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Find two well-separated red corners: A bottom-right and first-turn top-right (non-collinear with B, C)."""
    _, bb = b_info
    b_size = 0.5 * (bb[2] + bb[3])
    mask, bbox, _ = _largest_component(red_mask, min_area=int(max(1500, 4.0 * b_size * b_size)))
    if mask is None:
        return None
    x, y, bw, bh = bbox
    # 1) A bottom-right corner: lowest rows on the rightmost leg
    y_bot = y + bh - 1
    band_h = max(4, int(0.15 * b_size))
    sub = mask[max(y, y_bot - band_h):y_bot + 1, x + int(0.6 * bw):x + bw]
    ys, xs = np.nonzero(sub)
    if len(xs) < 15:
        return None
    xs = xs + x + int(0.6 * bw)
    ys = ys + max(y, y_bot - band_h)
    y_edge = float(np.percentile(ys, 95))
    x_mid = float(np.median(xs[ys >= y_edge - 4.0]))
    a_bot = np.array([x_mid, y_edge], float)

    # 2) First-turn outer top-right corner: highest row near the right edge of the red mask (above A bottom)
    right_band = mask[y + int(0.45 * bh):y_bot - int(0.08 * bh), x + int(0.85 * bw):x + bw]
    rys, rxs = np.nonzero(right_band)
    if len(rxs) < 15:
        return None
    rxs = rxs + x + int(0.85 * bw)
    rys = rys + y + int(0.45 * bh)
    y_top = float(np.percentile(rys, 2))
    x_right = float(np.percentile(rxs[rys <= y_top + 6.0], 98))
    turn_tr = np.array([x_right, y_top], float)
    return a_bot, turn_tr


def _refine_pose_from_masks(
    model: BoardModel,
    red_mask: np.ndarray,
    blue_mask: np.ndarray,
    black_mask: np.ndarray,
    M0: np.ndarray,
    w: int,
    h: int,
    focal_px: float,
) -> Tuple[np.ndarray, Dict[str, Any], float]:
    """Refine 6-DoF camera pose (R, t) so projected red/blue/black edges hug image edges."""
    K = camera_matrix(w, h, focal_px)
    H0 = np.linalg.inv(K) @ M0
    s = 2.0 / max(1e-9, np.linalg.norm(H0[:, 0]) + np.linalg.norm(H0[:, 1]))
    r1, r2, t0 = H0[:, 0] * s, H0[:, 1] * s, H0[:, 2] * s
    if t0[2] < 0:
        r1, r2, t0 = -r1, -r2, -t0
    U, _, Vt = np.linalg.svd(np.column_stack([r1, r2, np.cross(r1, r2)]))
    R0 = U @ Vt
    if np.linalg.det(R0) < 0:
        U[:, 2] *= -1.0
        R0 = U @ Vt
    rvec0, _ = cv.Rodrigues(R0)

    def edge_dist(mask: np.ndarray) -> np.ndarray:
        edge = cv.morphologyEx(mask, cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        return cv.distanceTransform((edge == 0).astype(np.uint8), cv.DIST_L2, 5).astype(np.float32)

    dt_red = edge_dist(red_mask)
    dt_blue = edge_dist(blue_mask)
    dt_black = edge_dist(black_mask)
    # Restrict black distance field inside the board region so floor shadows don't pull the fit
    dts = (dt_red, dt_blue, dt_black)
    pts3 = np.column_stack([model.ref_points_cm, np.zeros(len(model.ref_points_cm))]).astype(float)
    kinds = model.ref_kind
    # Weight red edges most, blue/black strongly
    weights = np.where(kinds == 0, 1.0, np.where(kinds == 1, 1.2, 1.0))

    # Build a small lookup table to sample distance transform smoothly
    def sample_dt(dt: np.ndarray, uv: np.ndarray) -> np.ndarray:
        u = np.clip(uv[:, 0], 0.0, w - 1.001)
        v = np.clip(uv[:, 1], 0.0, h - 1.001)
        u0 = u.astype(np.int32)
        v0 = v.astype(np.int32)
        du = u - u0
        dv = v - v0
        return (
            dt[v0, u0] * (1 - du) * (1 - dv)
            + dt[v0, u0 + 1] * du * (1 - dv)
            + dt[v0 + 1, u0] * (1 - du) * dv
            + dt[v0 + 1, u0 + 1] * du * dv
        )

    p0 = np.concatenate([rvec0.ravel(), t0.ravel()])

    def residuals(p: np.ndarray) -> np.ndarray:
        R, _ = cv.Rodrigues(p[:3])
        t = p[3:6]
        cam = pts3 @ R.T + t
        z = np.maximum(cam[:, 2], 1.0)
        uv = np.column_stack([
            K[0, 0] * cam[:, 0] / z + K[0, 2],
            K[1, 1] * cam[:, 1] / z + K[1, 2],
        ])
        out = np.empty(len(pts3), float)
        for k in (0, 1, 2):
            m = kinds == k
            if m.any():
                out[m] = sample_dt(dts[k], uv[m]) * weights[m]
        # Penalize points drifting off-image gently
        off = np.maximum(0.0, -uv[:, 0]) + np.maximum(0.0, uv[:, 0] - (w - 1)) + np.maximum(0.0, -uv[:, 1]) + np.maximum(0.0, uv[:, 1] - (h - 1))
        return out + 0.5 * off

    sol = least_squares(residuals, p0, loss="soft_l1", f_scale=1.5, max_nfev=120, x_scale="jac")
    R_opt, _ = cv.Rodrigues(sol.x[:3])
    t_opt = sol.x[3:6]
    # Reprojection homography: board (x, h) -> full px
    M_opt = K @ np.column_stack([R_opt[:, 0], R_opt[:, 1], t_opt])
    M_opt = M_opt / M_opt[2, 2]

    # Measure edge RMSE (unweighted, pixels)
    cam = pts3 @ R_opt.T + t_opt
    uv = np.column_stack([K[0, 0] * cam[:, 0] / cam[:, 2] + K[0, 2], K[1, 1] * cam[:, 1] / cam[:, 2] + K[1, 2]])
    raw_err = np.empty(len(pts3), float)
    for k in (0, 1, 2):
        m = kinds == k
        raw_err[m] = sample_dt(dts[k], uv[m])
    rmse = float(np.sqrt(np.mean(np.minimum(raw_err, 25.0) ** 2)))

    pose = pose_from_matrix(M_opt, w, h, focal_px)
    pose["reprojection_rmse_px"] = round(rmse, 3)
    pose["source"] = "auto"
    return M_opt, pose, rmse


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = float(np.logical_and(a > 0, b > 0).sum())
    union = float(np.logical_or(a > 0, b > 0).sum())
    return inter / union if union > 0 else 0.0


def build_alignment_info(cfg: Dict[str, Any], M: np.ndarray, w: int, h: int, pose: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Same output schema as capture.geometry(), plus decomposed camera_pose."""
    g = cfg["geometry"]
    a, b = 0.5 * float(g["board_width"]), float(g["board_height"])
    board_cm = np.float32([[-a, b], [a, b], [a, 0.0], [-a, 0.0]])
    p = cv.perspectiveTransform(board_cm[None], np.asarray(M, float))[0]
    p_pose = pose_from_matrix(M, w, h) if pose is None else pose
    eye = np.array([p_pose["camera_right"], p_pose["camera_height"]], float)
    dist = float(p_pose["camera_board"])
    gap = float(g["body_board"])
    scale = dist / max(50.0, dist - gap)
    plane = np.float32([[-a, float(g["B_height"])], [a, float(g["B_height"])], [a, 0.0], [-a, 0.0]])
    corners = cv.perspectiveTransform(np.float32([eye + (plane - eye) * scale]), np.asarray(M, float))[0]
    pad = 0.30 * float(np.ptp(p[:, 0]))
    x0 = max(0, 2 * int(np.floor((float(p[:, 0].min()) - pad) / 2.0)))
    x1 = min(w, 2 * int(np.ceil((float(p[:, 0].max()) + pad) / 2.0)))
    return {
        "roi": [x0, 0, x1 - x0, h],
        "board_pixels": p.tolist(),
        "board_cm_to_full_px": np.asarray(M, float).tolist(),
        "plane_outline_px": corners.tolist(),
        "top_margin_px": round(float(corners[:2, 1].min())),
        "floor_margin_px": round(float(h - 1 - corners[2:, 1].max())),
        "camera_pose": p_pose,
    }


def _eval_candidate(
    model: BoardModel,
    cfg: Dict[str, Any],
    red_main: np.ndarray,
    red_bbox: Tuple[int, int, int, int],
    blue_mask: np.ndarray,
    black_mask: np.ndarray,
    b_info: Tuple[np.ndarray, Tuple[int, int, int, int]],
    c_info: Tuple[np.ndarray, Tuple[int, int, int, int]],
    w: int,
    h: int,
    f: float,
) -> Optional[AlignResult]:
    anchors = _find_red_anchors(red_main, b_info, c_info)
    if anchors is None:
        return None
    a_bot_px, turn_tr_px = anchors

    src = np.float32([model.b_center, model.coarse_corners_cm[0], model.a_bottom, model.c_center])
    dst = np.float32([b_info[0], turn_tr_px, a_bot_px, c_info[0]])
    try:
        M0 = cv.getPerspectiveTransform(src, dst)
        if not np.isfinite(M0).all():
            return None
    except cv.error:
        return None

    board_px0 = cv.perspectiveTransform(model.board_corners_cm[None], M0)[0]
    if not cv.isContourConvex(np.float32(board_px0)):
        return None
    board_roi = np.zeros((h, w), np.uint8)
    cv.fillConvexPoly(board_roi, np.int32(np.round(board_px0)), 1)
    # Keep only landmarks belonging to THIS board (prevents neighbouring boards pulling the fit)
    dil = np.ones((21, 21), np.uint8)
    black_clean = cv.bitwise_and(black_mask, board_roi)
    blue_clean = cv.bitwise_and(blue_mask, cv.dilate(board_roi, dil))
    red_clean = cv.bitwise_and(red_main, cv.dilate(board_roi, dil))

    try:
        M_opt, pose, rmse = _refine_pose_from_masks(model, red_clean, blue_clean, black_clean, M0, w, h, f)
    except (np.linalg.LinAlgError, ValueError, cv.error):
        return None

    def render_poly(polys: List[np.ndarray]) -> np.ndarray:
        canvas = np.zeros((h, w), np.uint8)
        for poly in polys:
            px = cv.perspectiveTransform(poly[None].astype(np.float32), M_opt)[0]
            cv.fillPoly(canvas, [np.int32(np.round(px))], 1)
        return canvas

    red_pred = render_poly([model.red_poly_cm])
    blue_pred = render_poly([model.b_box_cm, model.c_box_cm])
    black_pred = render_poly([model.black_box_cm])
    red_iou = _iou(red_pred, red_clean)
    blue_iou = _iou(blue_pred, blue_clean)
    black_iou = _iou(black_pred, black_clean)

    info = build_alignment_info(cfg, M_opt, w, h, pose)
    p = np.asarray(info["board_pixels"], float)
    pose_ok = (200.0 <= pose["camera_board"] <= 800.0
               and 30.0 <= pose["camera_height"] <= 220.0
               and abs(pose["camera_right"]) <= 120.0)
    in_frame = (p[:, 0].min() >= -5 and p[:, 0].max() <= w + 5 and p[:, 1].min() >= -5 and p[:, 1].max() <= h + 5)
    ok = (red_iou >= 0.88 and blue_iou >= 0.78 and black_iou >= 0.78
          and rmse <= 4.0 and pose_ok and in_frame and cv.isContourConvex(np.float32(p)))
    reason = "OK" if ok else f"Low fit (red={red_iou:.2f} blue={blue_iou:.2f} blk={black_iou:.2f} err={rmse:.1f}px)"
    return AlignResult(
        ok=ok,
        reason=reason,
        matrix=M_opt,
        camera_pose=pose,
        board_pixels=p,
        red_iou=red_iou,
        blue_iou=blue_iou,
        black_iou=black_iou,
        rmse_px=rmse,
        info=info,
    )


def detect_board(frame: np.ndarray, cfg: Dict[str, Any], focal_px: Optional[float] = None) -> AlignResult:
    """Detect the third-course board automatically from a single BGR frame (handles multiple boards in view)."""
    h, w = frame.shape[:2]
    f = focal_for_size(w) if focal_px is None else float(focal_px)
    model = board_model(cfg)
    red_mask, blue_mask, black_mask = _color_masks(frame)

    red_comps = _red_components(red_mask, min_area=1500)
    if not red_comps:
        return AlignResult(False, "Red track not found")

    blues = _blue_candidates(blue_mask)[:10]
    if len(blues) < 2:
        return AlignResult(False, "Blue squares B/C not found")

    # Pair each red track candidate ONLY with its own matching B (top-left of red) and C (below B, left of red)
    best: Optional[AlignResult] = None
    best_score = -1e9
    for red_main, rbb, _ in red_comps[:4]:
        rx, ry, rw, rh = rbb
        b_cands = []
        c_cands = []
        for area, ctr, bb in blues:
            cx_b, cy_b = float(ctr[0]), float(ctr[1])
            bs = 0.5 * (bb[2] + bb[3])
            # B sits immediately left of the TOP of the red track (top 25% of red height)
            if (rx - 1.8 * bs <= cx_b <= rx + 0.3 * rw
                    and ry - 0.6 * bs <= cy_b <= ry + 0.28 * rh):
                b_cands.append((area, ctr, bb))
            # C sits left of the red track, near its bottom (65%..105% of red height)
            if (rx - 4.2 * bs <= cx_b <= rx + 0.25 * rw
                    and ry + 0.60 * rh <= cy_b <= ry + 1.05 * rh):
                c_cands.append((area, ctr, bb))
        for _, bc, bb in b_cands:
            for _, cc, cb in c_cands:
                # B and C must have comparable size and B must be right of C (B_x=-30, C_x=-72.5)
                if min(bb[2] * bb[3], cb[2] * cb[3]) / max(1.0, max(bb[2] * bb[3], cb[2] * cb[3])) < 0.55:
                    continue
                if cc[0] >= bc[0]:
                    continue
                res = _eval_candidate(model, cfg, red_main, rbb, blue_mask, black_mask, (bc, bb), (cc, cb), w, h, f)
                if res is None:
                    continue
                # Strongly prefer a complete board well inside the frame with high IoU and low RMSE
                cx_board = float(res.board_pixels[:, 0].mean()) if res.board_pixels is not None else 0.0
                center_bonus = -0.05 * abs(cx_board - 0.5 * w) / w
                score = (10.0 if res.ok else 0.0) + res.red_iou + res.blue_iou + res.black_iou - 0.08 * res.rmse_px + center_bonus
                if score > best_score:
                    best_score = score
                    best = res

    if best is None:
        return AlignResult(False, "No matching B/C pair for red track")
    return best


def draw_overlay(view: np.ndarray, res: AlignResult, model: BoardModel, sx: float, sy: float) -> None:
    """Draw the detected board, red track skeleton, B/C/black boxes onto a resized preview."""
    if res.matrix is None:
        return

    def proj(pts: np.ndarray) -> np.ndarray:
        px = cv.perspectiveTransform(pts[None].astype(np.float32), res.matrix)[0]
        px[:, 0] *= sx
        px[:, 1] *= sy
        return np.int32(np.round(px))

    if res.board_pixels is not None:
        bp = res.board_pixels.copy()
        bp[:, 0] *= sx
        bp[:, 1] *= sy
        cv.polylines(view, [np.int32(np.round(bp))], True, (90, 245, 110), 2, cv.LINE_AA)
    cv.polylines(view, [proj(model.red_poly_cm)], True, (255, 255, 0), 2, cv.LINE_AA)
    for box in (model.b_box_cm, model.c_box_cm):
        cv.polylines(view, [proj(box)], True, (0, 235, 255), 2, cv.LINE_AA)
    cv.polylines(view, [proj(model.black_box_cm)], True, (255, 160, 40), 2, cv.LINE_AA)
    if res.info and res.info.get("plane_outline_px"):
        pl = np.asarray(res.info["plane_outline_px"], float)
        pl[:, 0] *= sx
        pl[:, 1] *= sy
        cv.polylines(view, [np.int32(np.round(pl))], True, (255, 80, 230), 1, cv.LINE_AA)
