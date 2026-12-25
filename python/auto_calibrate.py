"""One-Click Automatic Pre-Flight Calibration (ROI + px2cm + Red/Blue HSV + Wall Lighting).

Automatically adapts camera ROI, pixel-to-cm scale (from known 150 cm circle/square track),
HSV color thresholds, and drone shadow/diff thresholds to the current venue lighting without
manual clicking or slider dragging.
"""

import argparse
import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config_loader import (
    IMAGE_EXTS,
    apply_camera_transforms,
    load_config,
    load_photo_resized,
    open_camera_capture,
    resolve_video_source,
    update_yaml_scalar,
)
from track_extractor import (
    BOARD_B,
    BOARD_C,
    SceneReference,
    extract_scene_reference,
    generate_synthetic_wall,
    normalize_mode,
    parts_of_board,
    pick_board_part,
    track_choice_score,
)


@dataclass
class AutoCalibResult:
    ok: bool
    roi: List[int]
    px2cm: float
    red_hsv_low1: List[int]
    red_hsv_high1: List[int]
    red_hsv_low2: List[int]
    red_hsv_high2: List[int]
    blue_hsv_low: Optional[List[int]]
    blue_hsv_high: Optional[List[int]]
    shadow_thresh: int
    shadow_dark_floor: int
    static_diff_thresh: int
    wall_median_v: float
    shape_desc: str
    ref: Optional[SceneReference] = None
    notes: List[str] = field(default_factory=list)


def _find_best_red_component(
    hsv: np.ndarray, mode: str = "theme1"
) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
    """Locate the main red track component while rejecting wooden floors and flat border strips."""
    fh, fw = hsv.shape[:2]
    eff_mode = normalize_mode(mode)
    max_aspect = 2.4 if eff_mode == "theme1" else 3.2
    img_area = float(fh * fw)

    # Try strict true-red seed first (excludes warm orange-brown wooden floor H=10..15, S=40..75!),
    # then relax slightly only if the venue is very dim.
    seed_tiers = [
        (9, 165, 85, 50),
        (10, 162, 68, 45),
    ]
    for h1_hi, h2_lo, s_lo, v_lo in seed_tiers:
        m1 = cv2.inRange(hsv, np.array([0, s_lo, v_lo], dtype=np.uint8), np.array([h1_hi, 255, 255], dtype=np.uint8))
        m2 = cv2.inRange(hsv, np.array([h2_lo, s_lo, v_lo], dtype=np.uint8), np.array([179, 255, 255], dtype=np.uint8))
        seed = cv2.bitwise_or(m1, m2)
        seed = cv2.morphologyEx(seed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        seed = cv2.morphologyEx(seed, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(seed, connectivity=8)
        best_lbl = -1
        best_score = -1.0
        for lbl in range(1, num_labels):
            area = float(stats[lbl, cv2.CC_STAT_AREA])
            if area < 900.0 or area > 0.45 * img_area:
                continue
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            if bw < 40 or bh < 40:
                continue
            aspect = max(bw / max(1.0, float(bh)), bh / max(1.0, float(bw)))
            if aspect > max_aspect:
                # Reject flat horizontal floor strips / thin wall moldings
                continue
            cx = float(centroids[lbl, 0])
            cy = float(centroids[lbl, 1])
            # Reject floor-zone artifacts (bottom strip of image)
            if cy > fh * 0.84 and bh < fh * 0.28:
                continue
            fill_ratio = area / max(1.0, float(bw * bh))
            # Theme 1 closed loop is a hollow ring (fill_ratio ~0.15..0.55), never a solid filled block
            if eff_mode == "theme1" and fill_ratio > 0.65:
                continue

            # Prefer true saturated red, near horizontal center, square-ish aspect
            comp_mask_tmp = labels == lbl
            mean_s = float(np.mean(hsv[:, :, 1][comp_mask_tmp])) / 255.0
            center_bonus = 1.0 - 0.35 * abs(cx - fw * 0.5) / max(1.0, fw * 0.5)
            shape_bonus = 1.0 / (0.6 + 0.4 * aspect)
            ring_bonus = 1.25 if (eff_mode == "theme1" and 0.10 <= fill_ratio <= 0.55) else 1.0
            score = area * (0.5 + mean_s) * center_bonus * shape_bonus * ring_bonus
            if eff_mode == "theme2_race":  # two boards side by side: same choice as in extract_scene_reference
                score = track_choice_score(area, (int(stats[lbl, cv2.CC_STAT_LEFT]), int(stats[lbl, cv2.CC_STAT_TOP]), bw, bh), fw)
            if score > best_score:
                best_score = score
                best_lbl = lbl

        if best_lbl >= 0:
            comp_mask = (labels == best_lbl).astype(np.uint8) * 255
            bbox = (
                int(stats[best_lbl, cv2.CC_STAT_LEFT]),
                int(stats[best_lbl, cv2.CC_STAT_TOP]),
                int(stats[best_lbl, cv2.CC_STAT_WIDTH]),
                int(stats[best_lbl, cv2.CC_STAT_HEIGHT]),
            )
            return comp_mask, bbox

    return None, None


def _adapt_red_hsv(hsv: np.ndarray, track_mask: np.ndarray, cfg: Dict[str, Any]) -> Tuple[List[int], List[int], List[int], List[int]]:
    """Derive clean room-adapted red HSV bounds from empirically sampled track pixels."""
    vt = cfg["vision_track"]
    pix = hsv[track_mask > 0]
    if len(pix) < 100:
        return (
            list(vt["red_hsv_low1"]),
            list(vt["red_hsv_high1"]),
            list(vt["red_hsv_low2"]),
            list(vt["red_hsv_high2"]),
        )

    h_vals = pix[:, 0]
    s_vals = pix[:, 1]
    v_vals = pix[:, 2]

    s_min = int(max(78, min(130, round(float(np.percentile(s_vals, 10)) - 26.0))))
    v_min = int(max(50, min(115, round(float(np.percentile(v_vals, 10)) - 26.0))))

    low_h = h_vals[h_vals <= 20]
    high_h = h_vals[h_vals >= 155]
    h1_max = int(max(8, min(10, round(float(np.percentile(low_h, 95)) + 2.0)))) if len(low_h) > 30 else 9
    h2_min = int(max(164, min(172, round(float(np.percentile(high_h, 5)) - 2.0)))) if len(high_h) > 30 else 166

    # Anti-bleed guard: if chosen s_min grabs too much background wall, tighten s_min
    fh, fw = hsv.shape[:2]
    for _ in range(5):
        m1 = cv2.inRange(hsv, np.array([0, s_min, v_min], dtype=np.uint8), np.array([h1_max, 255, 255], dtype=np.uint8))
        m2 = cv2.inRange(hsv, np.array([h2_min, s_min, v_min], dtype=np.uint8), np.array([179, 255, 255], dtype=np.uint8))
        cov = float(np.count_nonzero(cv2.bitwise_or(m1, m2))) / float(fh * fw)
        if cov <= 0.35:
            break
        s_min = min(155, s_min + 12)

    return [0, s_min, v_min], [h1_max, 255, 255], [h2_min, s_min, v_min], [179, 255, 255]


def _adapt_blue_hsv(
    hsv: np.ndarray, cfg: Dict[str, Any], red_bbox: Optional[Tuple[int, int, int, int]] = None
) -> Tuple[Optional[List[int]], Optional[List[int]], List[Tuple[int, int, int, int]]]:
    """Detect blue zones (Theme 2 B/C boxes) and return adapted HSV bounds + bboxes."""
    seed = cv2.inRange(hsv, np.array([88, 65, 50], dtype=np.uint8), np.array([136, 255, 255], dtype=np.uint8))
    seed = cv2.morphologyEx(seed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    seed = cv2.morphologyEx(seed, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(seed, connectivity=8)
    fh, fw = hsv.shape[:2]
    img_area = float(fh * fw)
    cands = []
    for lbl in range(1, num_labels):
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        if 180.0 <= area <= 0.12 * img_area:
            cands.append((area, lbl))
    cands.sort(reverse=True)
    if red_bbox is not None:  # blue squares of this board only (second board, window panes and clothes are ignored)
        box = {tuple(int(v) for v in stats[lbl, :4]): (area, lbl) for area, lbl in cands}
        near = parts_of_board(list(box), red_bbox)
        parts = [pick_board_part(near, red_bbox, rel) for rel in (BOARD_B, BOARD_C)]
        cands = [box[b] for b in dict.fromkeys(p for p in parts if p is not None)] or [box[b] for b in near]
    top = cands[:2]
    if not top:
        return None, None, []

    blue_pix = np.vstack([hsv[labels == lbl] for _, lbl in top])
    h_lo = int(max(85, min(105, round(float(np.percentile(blue_pix[:, 0], 5)) - 8.0))))
    h_hi = int(max(118, min(140, round(float(np.percentile(blue_pix[:, 0], 95)) + 8.0))))
    s_lo = int(max(55, min(130, round(float(np.percentile(blue_pix[:, 1], 10)) - 25.0))))
    v_lo = int(max(45, min(120, round(float(np.percentile(blue_pix[:, 2], 10)) - 25.0))))
    boxes = [
        (
            int(stats[lbl, cv2.CC_STAT_LEFT]),
            int(stats[lbl, cv2.CC_STAT_TOP]),
            int(stats[lbl, cv2.CC_STAT_WIDTH]),
            int(stats[lbl, cv2.CC_STAT_HEIGHT]),
        )
        for _, lbl in top
    ]
    return [h_lo, s_lo, v_lo], [h_hi, 255, 255], boxes


def _estimate_px2cm_theme2(
    ref: SceneReference, red_bbox: Optional[Tuple[int, int, int, int]], fallback_px2cm: float
) -> Tuple[float, str]:
    """Scale of the Theme 2 board from its dimensions in the project hand-out (red track 99 x 220 cm, B-C 175 cm, obstacle
    50 cm, blue squares 20 cm): median of all visible parts, accepted only if at least three of them agree within 8 %."""
    est: List[float] = []
    if red_bbox is not None and min(red_bbox[2:4]) > 20:
        est += [99.0 / red_bbox[2], 220.0 / red_bbox[3]]
    if ref.zone_b_px is not None and ref.zone_c_px is not None:
        est.append(175.0 / max(1.0, float(np.hypot(ref.zone_b_px[0] - ref.zone_c_px[0], ref.zone_b_px[1] - ref.zone_c_px[1]))))
    if ref.obstacle_bbox is not None:
        est.append(50.0 / max(1, ref.obstacle_bbox[2]))
    sides = [float(np.sqrt(b[2] * b[3])) for b in (ref.zone_b_bbox, ref.zone_c_bbox) if b is not None]
    if sides:
        est.append(20.0 / float(np.mean(sides)))
    if len(est) >= 3:
        med = float(np.median(est))
        agree = sum(abs(e / med - 1.0) <= 0.08 for e in est)
        if agree >= 3:
            return med, f"Theme 2 board ({agree}/{len(est)} dimensions agree)"
    return fallback_px2cm, "open-loop (WARNING: board dimensions not recognised, kept existing px2cm)"


def _estimate_px2cm_from_ref(ref: SceneReference, known_cm: float, fallback_px2cm: float) -> Tuple[float, str]:
    """Infer physical scale (cm/px) from extracted Theme 1 circle diameter or square side length."""
    if not ref.closed_loop or len(ref.waypoints_px) < 12:
        return fallback_px2cm, "open-loop (kept existing px2cm)"

    if ref.circle_params is not None and len(ref.circle_params) == 3 and float(ref.circle_params[2]) > 20.0:
        diam_px = 2.0 * float(ref.circle_params[2])
        est = float(known_cm) / diam_px
        if 0.10 <= est <= 1.20:
            return round(est, 5), f"Circle (d={diam_px:.1f}px -> {known_cm:.0f}cm)"

    # Square / tilted quadrilateral: use oriented minimum-area bounding rectangle
    pts = ref.waypoints_px.astype(np.float32)
    (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
    if rw > 25.0 and rh > 25.0:
        aspect = min(rw, rh) / max(rw, rh)
        side_px = 0.5 * (rw + rh)
        est = float(known_cm) / side_px
        if aspect >= 0.72 and 0.10 <= est <= 1.20:
            return round(est, 5), f"Square/Quad (side={side_px:.1f}px, aspect={aspect:.2f} -> {known_cm:.0f}cm)"

    return fallback_px2cm, "custom polygon (kept existing px2cm)"


def run_auto_calibration(
    frames: List[np.ndarray],
    cfg: Dict[str, Any],
    mode: Optional[str] = None,
    known_cm: float = 150.0,
    compute_roi: bool = True,
) -> AutoCalibResult:
    """Run full automatic calibration from one or more clean background frames (no drone in frame)."""
    if not frames:
        raise ValueError("Auto-calibration requires at least one frame.")

    eff_mode = normalize_mode(mode if mode is not None else cfg["project"]["mode"])
    notes: List[str] = []

    if len(frames) == 1:
        clean_bg = frames[0].copy()
        noise_std = 0.0
    else:
        stack = np.stack(frames, axis=0)
        clean_bg = np.median(stack, axis=0).astype(np.uint8)
        gray_stack = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames], axis=0)
        noise_std = float(np.median(np.std(gray_stack, axis=0)))

    fh, fw = clean_bg.shape[:2]
    hsv_full = cv2.cvtColor(clean_bg, cv2.COLOR_BGR2HSV)

    # 1. Locate red track & adapt Red HSV
    red_mask, red_bbox = _find_best_red_component(hsv_full, mode=eff_mode)
    vt = cfg["vision_track"]
    if red_mask is not None and red_bbox is not None:
        r_lo1, r_hi1, r_lo2, r_hi2 = _adapt_red_hsv(hsv_full, red_mask, cfg)
        notes.append(f"Red HSV adapted: low1={r_lo1}, high1={r_hi1}, low2={r_lo2}")
    else:
        r_lo1, r_hi1 = list(vt["red_hsv_low1"]), list(vt["red_hsv_high1"])
        r_lo2, r_hi2 = list(vt["red_hsv_low2"]), list(vt["red_hsv_high2"])
        notes.append("WARNING: Red track not found cleanly; kept existing Red HSV.")

    # 2. Adapt Blue HSV (primarily for Theme 2 B/C zones)
    b_lo, b_hi, blue_boxes = _adapt_blue_hsv(hsv_full, cfg, red_bbox if eff_mode == "theme2_race" else None)
    if b_lo is not None:
        notes.append(f"Blue HSV adapted ({len(blue_boxes)} zone(s)): low={b_lo}, high={b_hi}")

    # 3. Auto-compute Wall ROI around track (+ blue zones in Theme 2)
    existing_roi = list(cfg["camera"].get("roi", [0, 0, 0, 0]))
    if compute_roi and red_bbox is not None:
        x1, y1 = red_bbox[0], red_bbox[1]
        x2, y2 = red_bbox[0] + red_bbox[2], red_bbox[1] + red_bbox[3]
        if eff_mode == "theme2_race" and blue_boxes:
            for bx, by, bw, bh in blue_boxes:
                x1 = min(x1, bx)
                y1 = min(y1, by)
                x2 = max(x2, bx + bw)
                y2 = max(y2, by + bh)
        tw, th = max(1, x2 - x1), max(1, y2 - y1)
        pad_x = max(70, int(round(0.24 * tw)))
        pad_top = max(55, int(round(0.20 * th)))
        pad_bot = max(120, int(round((0.40 if eff_mode == "theme2_race" else 0.36) * th)))
        if eff_mode == "theme1":  # full height: the drone stands on the floor in front of the board and must be seen from there
            pad_x, pad_top, pad_bot = max(90, int(round(0.30 * tw))), fh, fh
        rx1 = max(0, x1 - pad_x)
        ry1 = max(0, y1 - pad_top)
        rx2 = min(fw, x2 + pad_x)
        ry2 = min(fh, y2 + pad_bot)
        rw, rh = rx2 - rx1, ry2 - ry1
        # If padded ROI covers almost the whole frame already, keep [0, 0, 0, 0] (full frame)
        if rw >= int(fw * 0.90) and rh >= int(fh * 0.90):
            new_roi = [0, 0, 0, 0]
            roi_bg = clean_bg
            notes.append(f"ROI: full frame [0, 0, 0, 0] (track already fills {fw}x{fh})")
        else:
            new_roi = [int(rx1), int(ry1), int(rw), int(rh)]
            roi_bg = clean_bg[ry1:ry2, rx1:rx2]
            notes.append(f"ROI auto-cropped: {new_roi} from {fw}x{fh}")
    else:
        new_roi = existing_roi
        roi_bg = clean_bg
        notes.append(f"ROI kept: {new_roi}")

    # 4. Extract track & auto-calibrate px2cm from known 150cm circle/square geometry
    tmp_cfg = copy.deepcopy(cfg)
    tmp_cfg["project"]["mode"] = eff_mode
    tmp_cfg["camera"]["roi"] = new_roi
    tmp_cfg["vision_track"]["red_hsv_low1"] = r_lo1
    tmp_cfg["vision_track"]["red_hsv_high1"] = r_hi1
    tmp_cfg["vision_track"]["red_hsv_low2"] = r_lo2
    tmp_cfg["vision_track"]["red_hsv_high2"] = r_hi2
    if b_lo is not None and b_hi is not None:
        tmp_cfg["vision_track"]["blue_hsv_low"] = b_lo
        tmp_cfg["vision_track"]["blue_hsv_high"] = b_hi

    old_px2cm = float(cfg["camera"]["px2cm"])
    ref_pass1 = extract_scene_reference(roi_bg, tmp_cfg)
    if eff_mode == "theme2_race":
        new_px2cm, shape_desc = _estimate_px2cm_theme2(ref_pass1, red_bbox, old_px2cm)
    else:
        new_px2cm, shape_desc = _estimate_px2cm_from_ref(ref_pass1, known_cm, old_px2cm)
    tmp_cfg["camera"]["px2cm"] = new_px2cm
    ref_final = extract_scene_reference(roi_bg, tmp_cfg)
    path_len_cm = (
        float(np.sum(np.linalg.norm(np.diff(ref_final.waypoints_px, axis=0), axis=1)) * new_px2cm)
        if len(ref_final.waypoints_px) >= 2
        else 0.0
    )
    notes.append(f"Scale: {shape_desc} -> px2cm={new_px2cm:.5f} (track={path_len_cm:.0f}cm, {len(ref_final.waypoints_px)} pts)")

    # 5. Auto-adapt wall lighting / shadow / static_diff thresholds
    rh_img, rw_img = roi_bg.shape[:2]
    gray_roi = cv2.cvtColor(roi_bg, cv2.COLOR_BGR2GRAY)
    hsv_roi = cv2.cvtColor(roi_bg, cv2.COLOR_BGR2HSV)
    rm1 = cv2.inRange(hsv_roi, np.array(r_lo1, dtype=np.uint8), np.array(r_hi1, dtype=np.uint8))
    rm2 = cv2.inRange(hsv_roi, np.array(r_lo2, dtype=np.uint8), np.array(r_hi2, dtype=np.uint8))
    red_dil = cv2.dilate(cv2.bitwise_or(rm1, rm2), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    wall_mask = np.ones((rh_img, rw_img), dtype=bool)
    wall_mask[red_dil > 0] = False
    wall_mask[int(rh_img * 0.90) :, :] = False
    wall_vals = gray_roi[wall_mask]
    wall_med = float(np.median(wall_vals)) if len(wall_vals) > 100 else 210.0

    shadow_thresh = int(max(95, min(195, round(wall_med * 0.72))))
    shadow_dark_floor = int(max(55, min(125, round(wall_med * 0.44))))
    if noise_std > 0.0:
        static_diff_thresh = int(max(15, min(32, round(6.0 * noise_std + 12.0))))
    else:
        static_diff_thresh = int(cfg["vision_drone"].get("static_diff_thresh", 18))
    notes.append(
        f"Lighting: wall_med={wall_med:.0f} (noise={noise_std:.2f}) -> "
        f"shadow_thresh={shadow_thresh}, dark_floor={shadow_dark_floor}, diff_thresh={static_diff_thresh}"
    )

    ok = red_mask is not None and len(ref_final.waypoints_px) >= 12 and ref_final.found
    if not ref_final.found:
        notes.append("WARNING: 看不到完整的紅色封閉線（有人擋住，或圖形沒有完全入鏡），這次校正不採用")
    return AutoCalibResult(
        ok=ok,
        roi=new_roi,
        px2cm=new_px2cm,
        red_hsv_low1=r_lo1,
        red_hsv_high1=r_hi1,
        red_hsv_low2=r_lo2,
        red_hsv_high2=r_hi2,
        blue_hsv_low=b_lo,
        blue_hsv_high=b_hi,
        shadow_thresh=shadow_thresh,
        shadow_dark_floor=shadow_dark_floor,
        static_diff_thresh=static_diff_thresh,
        wall_median_v=wall_med,
        shape_desc=shape_desc,
        ref=ref_final,
        notes=notes,
    )


def apply_auto_calibration_to_cfg(cfg: Dict[str, Any], res: AutoCalibResult, write_yaml: bool = True) -> None:
    """Apply AutoCalibResult to in-memory cfg and optionally persist to config.yaml."""
    cfg["camera"]["roi"] = list(res.roi)
    cfg["camera"]["px2cm"] = float(res.px2cm)
    cfg["vision_track"]["red_hsv_low1"] = list(res.red_hsv_low1)
    cfg["vision_track"]["red_hsv_high1"] = list(res.red_hsv_high1)
    cfg["vision_track"]["red_hsv_low2"] = list(res.red_hsv_low2)
    cfg["vision_track"]["red_hsv_high2"] = list(res.red_hsv_high2)
    if res.blue_hsv_low is not None and res.blue_hsv_high is not None:
        cfg["vision_track"]["blue_hsv_low"] = list(res.blue_hsv_low)
        cfg["vision_track"]["blue_hsv_high"] = list(res.blue_hsv_high)
    cfg["vision_drone"]["shadow_thresh"] = int(res.shadow_thresh)
    cfg["vision_drone"]["shadow_dark_floor"] = int(res.shadow_dark_floor)
    cfg["vision_drone"]["static_diff_thresh"] = int(res.static_diff_thresh)

    if write_yaml and "_meta" in cfg and "config_path" in cfg["_meta"]:
        path = cfg["_meta"]["config_path"]
        update_yaml_scalar(path, "camera", "roi", list(res.roi))
        update_yaml_scalar(path, "camera", "px2cm", round(float(res.px2cm), 5))
        update_yaml_scalar(path, "vision_track", "red_hsv_low1", list(res.red_hsv_low1))
        update_yaml_scalar(path, "vision_track", "red_hsv_high1", list(res.red_hsv_high1))
        update_yaml_scalar(path, "vision_track", "red_hsv_low2", list(res.red_hsv_low2))
        update_yaml_scalar(path, "vision_track", "red_hsv_high2", list(res.red_hsv_high2))
        if res.blue_hsv_low is not None and res.blue_hsv_high is not None:
            update_yaml_scalar(path, "vision_track", "blue_hsv_low", list(res.blue_hsv_low))
            update_yaml_scalar(path, "vision_track", "blue_hsv_high", list(res.blue_hsv_high))
        update_yaml_scalar(path, "vision_drone", "shadow_thresh", int(res.shadow_thresh))
        update_yaml_scalar(path, "vision_drone", "shadow_dark_floor", int(res.shadow_dark_floor))
        update_yaml_scalar(path, "vision_drone", "static_diff_thresh", int(res.static_diff_thresh))


def save_camera_pose(cfg: Dict[str, Any], frames: List[np.ndarray]) -> List[str]:
    """Camera pose from the circle or square just calibrated; a polygon keeps using it as long as the camera stands still."""
    import profiles
    from scene import BoardScene

    x, y, w, h = (int(v) for v in cfg["camera"]["roi"])
    cut = [f[y : y + h, x : x + w] if w > 0 and h > 0 else f for f in frames]
    profiles.load_pose(cfg)
    scene = BoardScene(cfg, extract_scene_reference(np.median(np.stack(cut), axis=0).astype(np.uint8), cfg), cut[:3])
    profiles.save_pose(scene.cam)
    return [*scene.cam.notes, f"鏡頭離板 {scene.cam.distance:.0f} cm｜起飛點：中線往{'右' if scene.launch_x >= 0 else '左'} {abs(scene.launch_x):.0f} cm、離板 {scene.gap_ref:.0f} cm"]


def _load_source_frames(cfg: Dict[str, Any], num_cam_frames: int = 15) -> Tuple[List[np.ndarray], Any]:
    """Capture uncropped frame(s) (with optional flip_horizontal) for one-click auto-calibration."""
    src = resolve_video_source(cfg)
    max_w = int(cfg["camera"]["width"])
    max_h = int(cfg["camera"]["height"])
    flip_h = bool(cfg["camera"].get("flip_horizontal", False))

    if isinstance(src, str) and src.lower().startswith("synthetic"):
        shape = src if src.lower() != "synthetic" else cfg["project"]["mode"]
        frm = generate_synthetic_wall(shape, max_w, max_h)
        if flip_h:
            frm = cv2.flip(frm, 1)
        return [frm], src

    if isinstance(src, str) and Path(src).suffix.lower() in IMAGE_EXTS:
        frm = load_photo_resized(src, max_w, max_h)
        if flip_h:
            frm = cv2.flip(frm, 1)
        return [frm], src

    cap = open_camera_capture(src, cfg, warmup_reads=10)
    frames: List[np.ndarray] = []
    for _ in range(num_cam_frames):
        ret, frm = cap.read()
        if ret and frm is not None:
            if flip_h:
                frm = cv2.flip(frm, 1)
            frames.append(frm)
    cap.release()
    if not frames:
        raise RuntimeError("無法從攝影機擷取畫面進行自動校正。")
    return frames, src


def _render_preview(full_bg: np.ndarray, res: AutoCalibResult, no_save: bool) -> np.ndarray:
    """Draw side-by-side preview of full frame + ROI box and calibrated extracted track."""
    left = full_bg.copy()
    rx, ry, rw, rh = res.roi
    if rw > 0 and rh > 0:
        cv2.rectangle(left, (rx, ry), (rx + rw, ry + rh), (0, 255, 0), 3)
        cv2.putText(left, f"Auto ROI [{rx},{ry},{rw},{rh}]", (rx + 6, max(24, ry - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        roi_vis = full_bg[ry : ry + rh, rx : rx + rw].copy()
    else:
        roi_vis = full_bg.copy()

    if res.ref is not None and len(res.ref.waypoints_px) >= 2:
        pts = np.round(res.ref.waypoints_px).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(roi_vis, [pts], res.ref.closed_loop, (255, 255, 0), 3)
        s0 = tuple(np.round(res.ref.waypoints_px[0]).astype(int))
        cv2.circle(roi_vis, s0, 7, (0, 255, 0), -1)
        cv2.putText(roi_vis, "START", (s0[0] + 8, s0[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    target_h = 540
    l_scale = target_h / max(1, left.shape[0])
    r_scale = target_h / max(1, roi_vis.shape[0])
    left_s = cv2.resize(left, (int(round(left.shape[1] * l_scale)), target_h))
    right_s = cv2.resize(roi_vis, (int(round(roi_vis.shape[1] * r_scale)), target_h))
    canvas = np.hstack([left_s, right_s])

    banner_h = 84
    out = np.full((target_h + banner_h, canvas.shape[1], 3), (24, 26, 30), dtype=np.uint8)
    out[:target_h, :] = canvas
    status = "PASS" if res.ok else "WARN"
    col = (0, 255, 140) if res.ok else (0, 180, 255)
    cv2.putText(
        out,
        f"[AUTO-CALIB {status}] {res.shape_desc} | px2cm={res.px2cm:.5f} | ROI={res.roi}",
        (12, target_h + 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        col,
        2,
    )
    cv2.putText(
        out,
        f"RedHSV={res.red_hsv_low1}..{res.red_hsv_high1} | WallV={res.wall_median_v:.0f} | Shadow={res.shadow_thresh}/{res.shadow_dark_floor} Diff={res.static_diff_thresh}",
        (12, target_h + 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (225, 225, 225),
        1,
    )
    hint = "Practice (--no-save): press any key to close" if no_save else "Press [ENTER/S/SPACE] to SAVE to config.yaml | [ESC/Q] Cancel"
    cv2.putText(out, hint, (12, target_h + 74), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 235, 255), 1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="One-Click Automatic Pre-Flight Calibration (ROI + px2cm + HSV + Lighting)")
    parser.add_argument("--config", default=None)
    parser.add_argument("--video", default=None, help="Source: camera / synthetic_circle / synthetic_square / photo path")
    parser.add_argument("--mode", default=None, choices=["theme1", "theme2_race", "theme2", "theme1_circle", "theme1_square"])
    parser.add_argument("--known-cm", type=float, default=150.0, help="Known Theme 1 circle diameter or square side in cm (default: 150)")
    parser.add_argument("--auto-save", action="store_true", help="Save immediately without waiting for GUI confirmation (one-click)")
    parser.add_argument("--no-save", action="store_true", help="Dry-run preview only; do not modify config.yaml")
    parser.add_argument("--headless", action="store_true", help="Disable GUI preview window")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.video is not None:
        cfg["project"]["video_source"] = args.video
    if args.mode is not None:
        cfg["project"]["mode"] = args.mode

    frames, src = _load_source_frames(cfg)
    print(f"[AutoCalib] 來源={src} | 擷取 {len(frames)} 幀進行一鍵自動校正 (known={args.known_cm:.0f}cm)...")
    res = run_auto_calibration(frames, cfg, mode=cfg["project"]["mode"], known_cm=args.known_cm, compute_roi=True)
    for n in res.notes:
        print(f"  - {n}")

    if args.auto_save and not args.no_save:
        if res.ok:
            apply_auto_calibration_to_cfg(cfg, res, write_yaml=True)
            print(f"[AutoCalib] 已自動寫入全部校正參數至 {cfg['_meta']['config_path']}！")
            if cfg["project"]["mode"] == "theme1":
                for n in save_camera_pose(cfg, frames):
                    print(f"  - {n}")
        else:
            print("[AutoCalib] 警告：未穩定偵測到紅色軌跡，為確保安全未覆寫 config.yaml。")

    if not args.headless:
        full_bg = np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8) if len(frames) > 1 else frames[0]
        vis = _render_preview(full_bg, res, no_save=(args.no_save or args.auto_save))
        win = "One-Click Auto Calibration Preview"
        cv2.imshow(win, vis)
        while True:
            key = cv2.waitKey(30) & 0xFF
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if args.no_save or args.auto_save:
                if key != 255:
                    break
            else:
                if key in (13, 32, ord("s"), ord("S")):
                    if res.ok:
                        apply_auto_calibration_to_cfg(cfg, res, write_yaml=True)
                        print(f"[AutoCalib] 已儲存全部校正參數至 {cfg['_meta']['config_path']}！")
                        if cfg["project"]["mode"] == "theme1":
                            for n in save_camera_pose(cfg, frames):
                                print(f"  - {n}")
                    else:
                        print("[AutoCalib] 偵測品質未達門檻，已取消儲存。")
                    break
                if key in (27, ord("q"), ord("Q")):
                    print("[AutoCalib] 已取消（未變更 config.yaml）。")
                    break
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
