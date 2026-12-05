"""Real-time HUD visualizer for synchronized control status & mask display (Grading item #4)."""

from typing import Dict, Any, List, Optional, Tuple
import cv2
import numpy as np

from mission_manager import MissionPhase, PHASE_NAMES
from track_extractor import SceneReference
from vision_tracker import DroneDetection


def _draw_rc_bar(canvas: np.ndarray, x: int, y: int, w: int, h: int, val: int, label: str) -> None:
    cv2.putText(canvas, f"{label}: {val:+4d}", (x, y + h - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
    bx = x + 95
    bw = w - 105
    mid = bx + bw // 2
    cv2.rectangle(canvas, (bx, y), (bx + bw, y + h), (70, 70, 70), 1)
    cv2.line(canvas, (mid, y), (mid, y + h), (130, 130, 130), 1)
    fill = int(round((max(-100, min(100, val)) / 100.0) * (bw // 2)))
    if fill >= 0:
        cv2.rectangle(canvas, (mid, y + 2), (mid + fill, y + h - 2), (60, 210, 80), -1)
    else:
        cv2.rectangle(canvas, (mid + fill, y + 2), (mid, y + h - 2), (60, 160, 255), -1)


def render_hud(
    frame_bgr: np.ndarray,
    det: DroneDetection,
    ref: SceneReference,
    step_out: Dict[str, Any],
    trail_px: List[Tuple[float, float]],
    laser_px: Optional[Tuple[float, float]],
    drone_state: Dict[str, Any],
    elapsed_s: float,
    fps: float,
    px2cm: float,
    dry_run: bool,
    mode: str,
    hud_scale: float = 1.0,
) -> np.ndarray:
    """Create side-by-side live HUD frame (Camera+Overlay | Foreground Mask + Telemetry Panel)."""
    h, w = frame_bgr.shape[:2]
    left = frame_bgr.copy()

    # 1. Draw Ideal Path (Reference Standard Input)
    wps_int = np.round(ref.waypoints_px).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(left, [wps_int], ref.closed_loop, (255, 255, 0), 2, cv2.LINE_AA)
    if len(ref.waypoints_px) > 0:
        sp = tuple(np.round(ref.waypoints_px[0]).astype(int))
        cv2.circle(left, sp, 7, (0, 255, 0), -1)
        if len(ref.waypoints_px) > 4:
            dp = tuple(np.round(ref.waypoints_px[4]).astype(int))
            cv2.arrowedLine(left, sp, dp, (0, 255, 255), 2, tipLength=0.35)
        cv2.putText(left, "START", (sp[0] + 8, sp[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    # Theme 2 overlays
    if ref.zone_b_bbox is not None:
        bx, by, bw, bh = ref.zone_b_bbox
        cv2.rectangle(left, (bx, by), (bx + bw, by + bh), (255, 180, 0), 2)
        cv2.putText(left, "ZONE B (Laser)", (bx, max(18, by - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 180, 0), 2)
    if ref.zone_c_bbox is not None:
        cx, cy, cw, ch = ref.zone_c_bbox
        cv2.rectangle(left, (cx, cy), (cx + cw, cy + ch), (255, 180, 0), 2)
        cv2.putText(left, "ZONE C (Land)", (cx, max(18, cy - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 180, 0), 2)
    if ref.obstacle_bbox is not None:
        ox, oy, ow, oh = ref.obstacle_bbox
        cv2.rectangle(left, (ox, oy), (ox + ow, oy + oh), (0, 140, 255), 2)
        cv2.putText(left, "OBSTACLE", (ox, max(18, oy - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 2)

    # 2. Trajectory trail
    if len(trail_px) >= 2:
        pts = np.round(np.array(trail_px)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(left, [pts], False, (0, 0, 255), 2, cv2.LINE_AA)

    # 3. Target lookahead & nearest point
    if step_out["nearest_px"] is not None:
        npx = tuple(np.round(step_out["nearest_px"]).astype(int))
        cv2.circle(left, npx, 5, (255, 255, 255), -1)
    if step_out["target_px"] is not None:
        tpx = tuple(np.round(step_out["target_px"]).astype(int))
        cv2.drawMarker(left, tpx, (0, 255, 255), cv2.MARKER_CROSS, 18, 2)

    # 4. Laser pointer
    if laser_px is not None:
        lpx = tuple(np.round(laser_px).astype(int))
        cv2.circle(left, lpx, 9, (255, 0, 255), 2)

    # 5. Drone detection box & error vector
    if det.found and det.centroid_px is not None and det.bbox_px is not None:
        x, y, bw, bh = [int(round(v)) for v in det.bbox_px]
        color = (0, 200, 255) if det.coasting else (0, 255, 0)
        cv2.rectangle(left, (x, y), (x + bw, y + bh), color, 2)
        dc = (int(round(det.centroid_px[0])), int(round(det.centroid_px[1])))
        cv2.circle(left, dc, 5, (0, 0, 255), -1)
        if step_out["target_px"] is not None:
            tpx = tuple(np.round(step_out["target_px"]).astype(int))
            cv2.line(left, dc, tpx, (0, 215, 255), 1, cv2.LINE_AA)

    # Banner
    tag = "DRY-RUN SIM" if dry_run else "LIVE TELLO"
    phase: MissionPhase = step_out["phase"]
    cv2.rectangle(left, (0, 0), (w, 34), (20, 20, 20), -1)
    cv2.putText(
        left,
        f"[{tag}] {mode} | Phase: {PHASE_NAMES[phase]} | t={elapsed_s:5.1f}s | FPS={fps:4.1f}",
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 180) if phase != MissionPhase.WAIT_START else (0, 220, 255),
        2,
    )

    # Right panel: top half Foreground Mask (scaled), bottom half Control Telemetry
    panel_w = max(440, int(w * 0.45))
    right = np.full((h, panel_w, 3), (24, 26, 30), dtype=np.uint8)
    mask_h = int(h * 0.48)
    mask_bgr = cv2.cvtColor(det.mask, cv2.COLOR_GRAY2BGR)
    if len(trail_px) >= 2:
        pts = np.round(np.array(trail_px)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(mask_bgr, [pts], False, (0, 0, 255), 2)
    if det.found and det.centroid_px is not None:
        dc = (int(round(det.centroid_px[0])), int(round(det.centroid_px[1])))
        cv2.circle(mask_bgr, dc, 6, (0, 255, 0), -1)
    mask_resized = cv2.resize(mask_bgr, (panel_w - 20, mask_h - 35))
    cv2.putText(right, "Foreground Mask & Tracking", (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)
    right[30 : 30 + mask_resized.shape[0], 10 : 10 + mask_resized.shape[1]] = mask_resized

    y0 = mask_h + 15
    pos_str = (
        f"({det.centroid_px[0]*px2cm:6.1f}, {det.centroid_px[1]*px2cm:6.1f}) cm"
        if det.centroid_px is not None
        else "NOT DETECTED"
    )
    spd_cm = float(np.hypot(det.velocity_px_s[0], det.velocity_px_s[1]) * px2cm)
    dw = step_out.get("depth_w_px")
    dref = step_out.get("depth_ref_w_px")
    sim_d = drone_state.get("depth_cm")
    sim_dref = drone_state.get("depth_ref_cm")
    if sim_d is not None and sim_dref is not None:
        w_str = f"{dw:4.1f}/{dref:4.1f}px" if (dw is not None and dref is not None) else "--/--px"
        d_err = float(sim_d) - float(sim_dref)
        depth_disp = f"W:{w_str} Y:{float(sim_d):3.0f}({d_err:+3.0f})cm"
    else:
        w_str = f"{dw:4.1f}/{dref:4.1f}px" if (dw is not None and dref is not None) else "--/-- px"
        depth_disp = f"Depth W: {w_str}"
    spd_pct = int(round(float(step_out.get("speed_scale", 1.0)) * 100))
    ffx_v = float(step_out.get("ff_x_rc", 0.0))
    ffz_v = float(step_out.get("ff_z_rc", 0.0))
    mxx_v = int(step_out.get("max_x_rc", 0))
    mxz_v = int(step_out.get("max_z_rc", 0))
    lines = [
        (f"Drone Pos : {pos_str}", (235, 235, 235)),
        (f"Speed     : {spd_cm:5.1f} cm/s  | Bat: {drone_state.get('bat', '--')}%  H: {drone_state.get('h', '--')}cm", (235, 235, 235)),
        (f"Error X/Z : ex={step_out['err_x_cm']:+6.2f} cm   ez={step_out['err_z_cm']:+6.2f} cm", (235, 235, 235)),
        (f"Path Err  : {step_out['err_radial_cm']:5.2f}cm | {depth_disp}", (235, 235, 235)),
        (
            f"Speed Cfg : {spd_pct:3d}% | ff={ffx_v:4.1f}/{ffz_v:4.1f}  max={mxx_v:2d}/{mxz_v:2d}",
            (0, 235, 255) if phase == MissionPhase.WAIT_START else (180, 240, 180),
        ),
    ]
    for i, (txt, col) in enumerate(lines):
        cv2.putText(right, txt, (14, y0 + i * 23), cv2.FONT_HERSHEY_SIMPLEX, 0.47, col, 1)

    rc = step_out["rc"]
    by = y0 + 122
    _draw_rc_bar(right, 14, by, panel_w - 28, 18, rc[0], "RC a (Roll)")
    _draw_rc_bar(right, 14, by + 26, panel_w - 28, 18, rc[1], "RC b (Ptch)")
    _draw_rc_bar(right, 14, by + 52, panel_w - 28, 18, rc[2], "RC c (Thrt)")
    _draw_rc_bar(right, 14, by + 78, panel_w - 28, 18, rc[3], "RC d (Yaw )")

    # Controls legend
    ky = h - 70
    cv2.line(right, (10, ky - 8), (panel_w - 10, ky - 8), (70, 70, 70), 1)
    cv2.putText(
        right,
        "Keys: [SPACE] Takeoff/Next | [C] Auto-Calib | [B] BG | [L] Land",
        (12, ky + 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (180, 220, 255),
        1,
    )
    cv2.putText(
        right,
        "      [ [ / ] ] Speed -10%/+10% (WAIT_START) | [0] Reset 100%",
        (12, ky + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (140, 245, 255),
        1,
    )
    cv2.putText(
        right,
        "      [E] Emergency Cut Motors   | [Q / ESC] Land & Exit",
        (12, ky + 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (180, 220, 255),
        1,
    )

    combined = np.hstack([left, right])
    if hud_scale != 1.0:
        combined = cv2.resize(combined, (0, 0), fx=hud_scale, fy=hud_scale)
    return combined
