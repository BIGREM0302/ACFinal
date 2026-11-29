"""Wall map reference extraction (Circle / Square / Theme 2 S-track + Blue Zones + Laser Spot)."""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Tuple, List
from collections import deque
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
    circle_params: Optional[Tuple[float, float, float]] = None  # cx, cy, r_px
    notes: List[str] = field(default_factory=list)


def _resample_polyline(pts: np.ndarray, num_points: int, closed: bool) -> np.ndarray:
    """Resample a 2D polyline to evenly spaced waypoints."""
    if len(pts) < 2:
        return pts
    if closed:
        pts_ext = np.vstack([pts, pts[0:1]])
    else:
        pts_ext = pts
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


def _zhang_suen_thinning(binary_img: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy Zhang-Suen morphological thinning on a 0/1 uint8 mask."""
    img = (binary_img > 0).astype(np.uint8)
    # Downsample slightly if huge for speed, then restore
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
                cond = (center == 1) & (B >= 2) & (B <= 6) & (A == 1) & ((P2 * P4 * P6) == 0) & ((P4 * P6 * P8) == 0)
            else:
                cond = (center == 1) & (B >= 2) & (B <= 6) & (A == 1) & ((P2 * P4 * P8) == 0) & ((P2 * P6 * P8) == 0)
            if np.any(cond):
                center[cond] = 0
                changed = True
    return (img * 255).astype(np.uint8)


def _extract_ordered_skeleton_path(
    mask: np.ndarray, start_hint_xy: Tuple[float, float], end_hint_xy: Optional[Tuple[float, float]] = None
) -> np.ndarray:
    """Skeletonize a binary track mask and find longest/guided path from start_hint to end_hint."""
    h, w = mask.shape
    scale = 1.0
    work = mask
    if max(h, w) > 360:
        scale = 360.0 / max(h, w)
        work = cv2.resize(mask, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_NEAREST)

    work = cv2.morphologyEx(work, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    skel = _zhang_suen_thinning(work)
    ys, xs = np.where(skel > 0)
    if len(xs) < 10:
        return np.empty((0, 2), dtype=np.float64)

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

    def bfs_farthest(src: int) -> Tuple[int, List[int]]:
        parent = [-1] * len(pts)
        dist = [-1] * len(pts)
        dist[src] = 0
        q = deque([src])
        far = src
        while q:
            u = q.popleft()
            if dist[u] > dist[far]:
                far = u
            for v in adj[u]:
                if dist[v] == -1:
                    dist[v] = dist[u] + 1
                    parent[v] = u
                    q.append(v)
        return far, parent

    far1, parent1 = bfs_farthest(start_idx)
    if end_hint_xy is not None:
        ex, ey = end_hint_xy[0] * scale, end_hint_xy[1] * scale
        # Pick reachable node closest to end_hint_xy
        reachable = [i for i, p in enumerate(parent1) if p != -1 or i == start_idx]
        target_idx = min(reachable, key=lambda i: (pts[i, 0] - ex) ** 2 + (pts[i, 1] - ey) ** 2)
    else:
        target_idx = far1

    path_idx = []
    cur = target_idx
    while cur != -1:
        path_idx.append(cur)
        cur = parent1[cur]
    path_idx.reverse()

    ordered = pts[path_idx].astype(np.float64) / scale
    # Light smoothing to remove pixel staircase
    if len(ordered) >= 7:
        win = 7
        kernel = np.ones(win) / win
        pad = win // 2
        px = np.convolve(np.pad(ordered[:, 0], pad, mode="edge"), kernel, mode="valid")
        py = np.convolve(np.pad(ordered[:, 1], pad, mode="edge"), kernel, mode="valid")
        ordered = np.column_stack([px, py])
    return ordered


def extract_red_mask(frame_bgr: np.ndarray, tcfg: Dict[str, Any]) -> np.ndarray:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array(tcfg["red_hsv_low1"], np.uint8), np.array(tcfg["red_hsv_high1"], np.uint8))
    m2 = cv2.inRange(hsv, np.array(tcfg["red_hsv_low2"], np.uint8), np.array(tcfg["red_hsv_high2"], np.uint8))
    mask = cv2.bitwise_or(m1, m2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return mask


def _pick_shape_contour(
    contours: List[np.ndarray], hierarchy: Optional[np.ndarray], target_shape: str, min_area: int
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Select outer+inner contour matching 'circle' or 'square' even when both appear in frame."""
    if not contours or hierarchy is None:
        return None, None

    # Only inspect top-level (outer) contours (parent == -1)
    candidates = []
    for i, c in enumerate(contours):
        if hierarchy[0][i][3] != -1:
            continue
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        # Filled area inside outer boundary gives true geometric shape (circle vs square)
        hull = cv2.convexHull(c)
        hull_area = max(1.0, cv2.contourArea(hull))
        (_, _), r_enc = cv2.minEnclosingCircle(c)
        circle_fill = hull_area / max(1.0, np.pi * r_enc * r_enc)
        x, y, bw, bh = cv2.boundingRect(c)
        rect_fill = hull_area / max(1.0, float(bw * bh))

        # Find largest child hole inside this outer contour
        best_hole = None
        best_hole_area = 0.0
        child = hierarchy[0][i][2]
        while child != -1:
            ha = cv2.contourArea(contours[child])
            if ha > 400 and ha > best_hole_area:
                best_hole_area = ha
                best_hole = contours[child]
            child = hierarchy[0][child][0]

        candidates.append((circle_fill, rect_fill, area, c, best_hole))

    if not candidates:
        return None, None

    if target_shape == "circle":
        best = max(candidates, key=lambda item: (item[0] - 0.3 * item[1], item[2]))
    else:
        best = max(candidates, key=lambda item: (item[1] - 0.5 * item[0], item[2]))
    return best[3], best[4]


def extract_scene_reference(bg_bgr: np.ndarray, cfg: Dict[str, Any]) -> SceneReference:
    """Extract reference trajectory (standard input) and Theme 2 zones from background frame."""
    mode = str(cfg["project"]["mode"]).lower()
    tcfg = cfg["vision_track"]
    h_img, w_img = bg_bgr.shape[:2]
    num_wp = int(tcfg.get("num_waypoints", 180))
    notes: List[str] = []

    red_mask = extract_red_mask(bg_bgr, tcfg)
    contours, hierarchy = cv2.findContours(red_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    min_track_area = int(tcfg.get("track_min_area_px", 1500))

    # Largest red component (fallback for Theme 2)
    main_cnt = None
    if contours:
        valid = [c for c in contours if cv2.contourArea(c) >= min_track_area]
        if valid:
            main_cnt = max(valid, key=cv2.contourArea)

    if mode == "theme1_circle":
        outer_c, hole_c = _pick_shape_contour(contours, hierarchy, "circle", min_track_area)
        if outer_c is not None:
            (cx, cy), r_outer = cv2.minEnclosingCircle(outer_c)
            if hole_c is not None:
                (cx_in, cy_in), r_in = cv2.minEnclosingCircle(hole_c)
                cx = 0.5 * (cx + cx_in)
                cy = 0.5 * (cy + cy_in)
                r_mid = 0.5 * (r_outer + r_in)
                notes.append(f"Circle fitted from ring outer={r_outer:.1f}px, inner={r_in:.1f}px")
            else:
                r_mid = r_outer * 0.87
                notes.append(f"Circle fitted from outer contour r={r_outer:.1f}px (center={r_mid:.1f}px)")
        else:
            cx, cy = w_img * 0.5, h_img * 0.48
            r_mid = min(w_img, h_img) * 0.32
            notes.append("WARNING: 未偵測到紅色圓環，改用預設畫面中央圓形軌跡！請檢查 HSV。")

        start_deg = float(tcfg.get("circle_start_deg", 90.0))
        direction = -1.0 if str(tcfg.get("circle_direction", "ccw")).lower() == "ccw" else 1.0
        angles = np.deg2rad(start_deg) + direction * np.linspace(0.0, 2.0 * np.pi, num_wp, endpoint=False)
        wps = np.column_stack([cx + r_mid * np.cos(angles), cy + r_mid * np.sin(angles)])
        return SceneReference(
            waypoints_px=wps,
            closed_loop=True,
            red_mask=red_mask,
            circle_params=(float(cx), float(cy), float(r_mid)),
            notes=notes,
        )

    if mode == "theme1_square":
        outer_c, hole_c = _pick_shape_contour(contours, hierarchy, "square", min_track_area)
        if outer_c is not None:
            x, y, bw, bh = cv2.boundingRect(outer_c)
            if hole_c is not None:
                ix, iy, ibw, ibh = cv2.boundingRect(hole_c)
                x0 = 0.5 * (x + ix)
                y0 = 0.5 * (y + iy)
                x1 = 0.5 * ((x + bw) + (ix + ibw))
                y1 = 0.5 * ((y + bh) + (iy + ibh))
            else:
                inset = 0.08 * min(bw, bh)
                x0, y0, x1, y1 = x + inset, y + inset, x + bw - inset, y + bh - inset
            notes.append(f"Square fitted: ({x0:.0f},{y0:.0f}) -> ({x1:.0f},{y1:.0f})")
        else:
            side = min(w_img, h_img) * 0.62
            x0, y0 = (w_img - side) / 2.0, (h_img - side) / 2.0
            x1, y1 = x0 + side, y0 + side
            notes.append("WARNING: 未偵測到紅色方形，改用預設畫面中央方形軌跡！請檢查 HSV。")

        # Bottom-center start, CCW in image coords: bottom-mid -> bottom-right -> top-right -> top-left -> bottom-left
        bm = np.array([(x0 + x1) * 0.5, y1])
        br = np.array([x1, y1])
        tr = np.array([x1, y0])
        tl = np.array([x0, y0])
        bl = np.array([x0, y1])
        if str(tcfg.get("square_direction", "ccw")).lower() == "ccw":
            corners = np.vstack([bm, br, tr, tl, bl])
        else:
            corners = np.vstack([bm, bl, tl, tr, br])
        wps = _resample_polyline(corners, num_wp, closed=True)
        return SceneReference(waypoints_px=wps, closed_loop=True, red_mask=red_mask, notes=notes)

    # Theme 2: S-track + Blue squares (B & C) + Black obstacle
    hsv = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2HSV)
    blue_mask = cv2.inRange(hsv, np.array(tcfg["blue_hsv_low"], np.uint8), np.array(tcfg["blue_hsv_high"], np.uint8))
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    blue_cnts, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blue_boxes = []
    min_blue = int(tcfg.get("blue_min_area_px", 200))
    for c in blue_cnts:
        if cv2.contourArea(c) >= min_blue:
            bx, by, bw, bh = cv2.boundingRect(c)
            blue_boxes.append(((bx + bw * 0.5, by + bh * 0.5), (bx, by, bw, bh)))

    blue_boxes.sort(key=lambda item: item[0][1])  # top to bottom
    zone_b_px = blue_boxes[0][0] if len(blue_boxes) >= 1 else None
    zone_b_bbox = blue_boxes[0][1] if len(blue_boxes) >= 1 else None
    zone_c_px = blue_boxes[-1][0] if len(blue_boxes) >= 2 else None
    zone_c_bbox = blue_boxes[-1][1] if len(blue_boxes) >= 2 else None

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
    if blk_valid:
        # Prefer horizontal bar near middle-top
        obs_cnt = max(blk_valid, key=cv2.contourArea)
        obs_bbox = cv2.boundingRect(obs_cnt)

    if main_cnt is not None:
        comp_mask = np.zeros_like(red_mask)
        cv2.drawContours(comp_mask, [main_cnt], -1, 255, thickness=cv2.FILLED)
        # Start A is bottom-right of red track
        ry, rx = np.where(comp_mask > 0)
        # Bottom-most region
        y_max = float(np.max(ry))
        bottom_pts = np.column_stack([rx[ry > y_max - 25], ry[ry > y_max - 25]])
        start_hint = (float(np.mean(bottom_pts[:, 0])), float(np.max(bottom_pts[:, 1])))
        end_hint = zone_b_px if zone_b_px is not None else (float(np.min(rx)), float(np.min(ry)))
        raw_path = _extract_ordered_skeleton_path(comp_mask, start_hint, end_hint)
        if len(raw_path) >= 2:
            wps = _resample_polyline(raw_path, num_wp, closed=False)
            notes.append(f"Theme 2 S-track extracted ({len(wps)} pts)")
        else:
            wps = np.array([[w_img * 0.78, h_img * 0.85], [w_img * 0.65, h_img * 0.18]], dtype=np.float64)
            notes.append("WARNING: S軌跡骨架提取失敗，使用預設路徑。")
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
        wps = _resample_polyline(wps, num_wp, closed=False)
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

    def detect(
        self, frame_bgr: np.ndarray, drone_px: Optional[Tuple[float, float]] = None
    ) -> Optional[Tuple[float, float]]:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        if self.color == "green":
            mask = cv2.inRange(hsv, self.green_low, self.green_high)
        else:
            m1 = cv2.inRange(hsv, self.red_low1, self.red_high1)
            m2 = cv2.inRange(hsv, self.red_low2, self.red_high2)
            mask = cv2.bitwise_or(m1, m2)

        # Require bright spot core
        v_chan = hsv[:, :, 2]
        mask[v_chan < self.min_v] = 0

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
    """Create a realistic synthetic R422 wall board image for dry-run offline testing."""
    img = np.full((height, width, 3), (232, 234, 236), dtype=np.uint8)
    # Subtle wall shading
    cv2.rectangle(img, (0, int(height * 0.93)), (width, height), (145, 165, 185), -1)

    red_bgr = (35, 35, 210)
    white_bgr = (242, 244, 245)
    blue_bgr = (205, 130, 35)
    black_bgr = (30, 30, 30)

    if mode == "theme1_circle":
        center = (width // 2, int(height * 0.48))
        r = int(height * 0.34)
        cv2.circle(img, center, r, red_bgr, 46)
        cv2.circle(img, center, r, white_bgr, 6)
        cv2.drawMarker(img, center, black_bgr, cv2.MARKER_CROSS, 30, 4)
    elif mode == "theme1_square":
        side = int(height * 0.66)
        x0, y0 = (width - side) // 2, int(height * 0.15)
        cv2.rectangle(img, (x0, y0), (x0 + side, y0 + side), red_bgr, 46)
        cv2.rectangle(img, (x0, y0), (x0 + side, y0 + side), white_bgr, 6)
        cv2.drawMarker(img, (width // 2, y0 + side // 2), black_bgr, cv2.MARKER_CROSS, 30, 4)
    else:
        # Theme 2 S-track on right half + blue boxes B/C + black obstacle + landing pad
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
        # Quarter-circle arc from (0.80w, 0.44h) up-left to (0.62w, 0.17h)
        cx, cy = int(width * 0.62), int(height * 0.44)
        rx, ry = int(width * 0.18), int(height * 0.27)
        cv2.ellipse(img, (cx, cy), (rx, ry), 0, 270, 360, red_bgr, 44)
        # Blue box B (top)
        cv2.rectangle(
            img,
            (int(width * 0.54), int(height * 0.13)),
            (int(width * 0.60), int(height * 0.21)),
            blue_bgr,
            -1,
        )
        # Black obstacle
        cv2.rectangle(
            img,
            (int(width * 0.43), int(height * 0.26)),
            (int(width * 0.58), int(height * 0.33)),
            black_bgr,
            -1,
        )
        # Blue box C (bottom)
        cv2.rectangle(
            img,
            (int(width * 0.43), int(height * 0.74)),
            (int(width * 0.49), int(height * 0.82)),
            blue_bgr,
            -1,
        )
    return img
