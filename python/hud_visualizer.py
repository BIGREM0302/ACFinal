"""Real-time HUD visualizer for synchronized control status & mask display (Grading item #4)."""

import math
from typing import Dict, Any, List, Optional, Tuple
import cv2
import numpy as np

from mission_manager import MissionPhase, PHASE_NAMES
from track_extractor import SceneReference
from vision_tracker import DroneDetection


def _draw_rc_bar(canvas: np.ndarray, x: int, y: int, w: int, h: int, val: int, label: str) -> None:
    cv2.putText(canvas, f"{label}: {val:+4d}", (x, y + h - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
    bx = x + 112
    bw = w - 122
    mid = bx + bw // 2
    cv2.rectangle(canvas, (bx, y), (bx + bw, y + h), (70, 70, 70), 1)
    cv2.line(canvas, (mid, y), (mid, y + h), (130, 130, 130), 1)
    fill = int(round((max(-100, min(100, val)) / 100.0) * (bw // 2)))
    if fill >= 0:
        cv2.rectangle(canvas, (mid, y + 2), (mid + fill, y + h - 2), (60, 210, 80), -1)
    else:
        cv2.rectangle(canvas, (mid + fill, y + 2), (mid, y + h - 2), (60, 160, 255), -1)


def _draw_error_chart(canvas: np.ndarray, x: int, y: int, w: int, h: int, history: List[Dict[str, Any]]) -> None:
    """Live strip chart of the control errors (last 10 s) with the path RMSE / maximum of the tracking phase."""
    font, ink, muted = cv2.FONT_HERSHEY_SIMPLEX, (225, 225, 225), (150, 150, 150)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (70, 70, 70), 1)
    cv2.putText(canvas, "Error (cm), last 10 s", (x + 6, y + 14), font, 0.38, ink, 1)
    top, bottom = y + 38, y + h - 40
    now = history[-1]["time_s"] if history else 0.0
    recent = [r for r in history[-400:] if now - r["time_s"] <= 10.0 and math.isfinite(r["err_x_cm"] + r["err_z_cm"])]
    peak = max((max(abs(r["err_x_cm"]), abs(r["err_z_cm"])) for r in recent), default=0.0)
    span = next((s for s in (10.0, 20.0, 40.0) if peak <= s), 80.0)
    mid = 0.5 * (top + bottom)
    to_y = lambda e: int(round(mid - max(-span, min(span, e)) / span * 0.5 * (bottom - top)))
    for v in (-span, -0.5 * span, 0.0, 0.5 * span, span):
        cv2.line(canvas, (x + 30, to_y(v)), (x + w - 4, to_y(v)), (95, 95, 95) if v == 0.0 else (48, 50, 54), 1)
    for v in (-span, 0.0, span):
        cv2.putText(canvas, f"{v:+.0f}" if v else "0", (x + 4, to_y(v) + 4), font, 0.33, muted, 1)
    for i, (key, label, col) in enumerate((("err_x_cm", "x", (245, 157, 74)), ("err_z_cm", "z", (48, 114, 244)))):
        if len(recent) >= 2:
            pts = [(x + w - 4 - (now - r["time_s"]) / 10.0 * (w - 36), to_y(r[key])) for r in recent]
            cv2.polylines(canvas, [np.round(np.array(pts)).astype(np.int32).reshape(-1, 1, 2)], False, col, 2, cv2.LINE_AA)
        cv2.line(canvas, (x + 8 + 44 * i, y + 25), (x + 24 + 44 * i, y + 25), col, 2)
        cv2.putText(canvas, label, (x + 29 + 44 * i, y + 29), font, 0.38, ink, 1)
    path = [r["err_radial_cm"] for r in history if r["phase_id"] == int(MissionPhase.TRACKING)]
    if path:
        rmse = (sum(e * e for e in path) / len(path)) ** 0.5
        cv2.putText(canvas, f"Path RMSE {rmse:4.1f} cm", (x + 6, y + h - 21), font, 0.42, ink, 1)
        cv2.putText(canvas, f"Path max  {max(path):4.1f} cm", (x + 6, y + h - 6), font, 0.42, ink, 1)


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
    history: Optional[List[Dict[str, Any]]] = None,
    scene: Any = None,
    setup: str = "",
) -> np.ndarray:
    """Create side-by-side live HUD frame (Camera+Overlay | Foreground Mask + Telemetry Panel)."""
    h, w = frame_bgr.shape[:2]
    left = frame_bgr.copy()

    geo = scene is not None and scene.geometric
    if geo:  # white line (cyan) and, for the corrected view, where the drone has to appear at its present distance (gold)
        cv2.polylines(left, [np.round(ref.waypoints_px).astype(np.int32).reshape(-1, 1, 2)], True, (255, 255, 0), 2, cv2.LINE_AA)
        goal = np.round(scene.line_in_picture(scene.line)).astype(np.int32)
        if scene.view != "camera":
            cv2.polylines(left, [goal.reshape(-1, 1, 2)], True, (0, 190, 255), 2, cv2.LINE_AA)
        a, b = tuple(int(v) for v in goal[0]), tuple(int(v) for v in goal[min(6, len(goal) - 1)])
        cv2.arrowedLine(left, a, b, (0, 255, 0), 3, tipLength=0.5)
        if step_out["phase"] == MissionPhase.WAIT_START:
            q = tuple(int(round(v)) for v in scene.place_px)
            cv2.ellipse(left, q, (30, 9), 0, 0, 360, (255, 0, 255), 3, cv2.LINE_AA)
            text = f"DRONE HERE: {abs(scene.launch_x):.0f}cm {'RIGHT' if scene.launch_x >= 0 else 'LEFT'}, {scene.gap_ref:.0f}cm FROM BOARD"
            tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0][0]
            cv2.putText(left, text, (max(4, min(w - tw - 4, q[0] - tw // 2)), max(50, min(h - 8, q[1] - 16))), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2, cv2.LINE_AA)

    # 1. Draw Ideal Path (Reference Standard Input)
    wps_int = np.round(ref.waypoints_px).astype(np.int32).reshape(-1, 1, 2)
    if not geo:
        cv2.polylines(left, [wps_int], ref.closed_loop, (255, 255, 0), 2, cv2.LINE_AA)
    if len(ref.waypoints_px) > 0 and not geo:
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
    taking_off = bool(drone_state.get("takeoff_pending", False)) and phase == MissionPhase.WAIT_START
    landing = bool(drone_state.get("landing", False))
    phase_label = "TAKING OFF..." if taking_off else "LANDING - WAIT" if landing else PHASE_NAMES[phase]
    banner_col = (0, 180, 255) if taking_off else ((0, 255, 180) if phase != MissionPhase.WAIT_START else (0, 220, 255))
    slow = fps < 20.0  # the computer or the camera is too slow for a good flight
    if slow:
        banner_col = (60, 110, 255)
    cv2.rectangle(left, (0, 0), (w, 34), (20, 20, 20), -1)
    banner = f"[{tag}] {mode} | Phase: {phase_label} | t={elapsed_s:5.1f}s | FPS={fps:4.1f}{' TOO SLOW!' if slow else ''}"
    text_w = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0][0]
    fit = min(1.0, (w - 20) / max(1, text_w))  # narrow camera ROI: shrink the text instead of cutting it off
    cv2.putText(left, banner, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * fit, banner_col, 2 if fit > 0.85 else 1, cv2.LINE_AA)
    notice = drone_state.get("notice")
    if notice:  # what stops the flight, in large letters
        size = min(0.8, 0.8 * (w - 24) / max(1, cv2.getTextSize(notice, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0][0]))
        cv2.rectangle(left, (0, 34), (w, 76), (30, 30, 200), -1)
        cv2.putText(left, notice, (12, 63), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), 2, cv2.LINE_AA)

    # Right panel: scale mask height dynamically so telemetry & RC bars never overlap keys legend on cropped ROIs
    panel_w = max(440, int(w * 0.45))
    right = np.full((h, panel_w, 3), (24, 26, 30), dtype=np.uint8)
    mask_h = max(140, min(int(h * 0.48), h - 305))
    mask_bgr = cv2.cvtColor(det.mask, cv2.COLOR_GRAY2BGR)
    if len(trail_px) >= 2:
        pts = np.round(np.array(trail_px)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(mask_bgr, [pts], False, (0, 0, 255), 2)
    if det.found and det.centroid_px is not None:
        dc = (int(round(det.centroid_px[0])), int(round(det.centroid_px[1])))
        cv2.circle(mask_bgr, dc, 6, (0, 255, 0), -1)
    # Mask in its true proportions on the left, live error chart on the right
    box_h = mask_h - 35
    scale = min(box_h / h, (panel_w - 200) / w)
    mask_resized = cv2.resize(mask_bgr, (max(1, int(w * scale)), max(1, int(h * scale))))
    chart_x = 10 + mask_resized.shape[1] + 10
    _draw_error_chart(right, chart_x, 30, panel_w - 10 - chart_x, box_h, history or [])
    cv2.putText(right, setup or "Foreground Mask & Tracking", (12, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 235, 255), 1, cv2.LINE_AA)
    right[30 : 30 + mask_resized.shape[0], 10 : 10 + mask_resized.shape[1]] = mask_resized

    y0 = mask_h + 15
    if geo and det.centroid_px is not None:
        c_mu = scene.to_mission(det.centroid_px)
    pos_str = (
        f"x {c_mu[0]:+6.1f}  height {-c_mu[1]:6.1f} cm"
        if geo and det.centroid_px is not None
        else f"({det.centroid_px[0]*px2cm:6.1f}, {det.centroid_px[1]*px2cm:6.1f}) cm"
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
    wall_gap = step_out.get("wall_gap_cm")
    if wall_gap is not None:  # own shadow on the wall is near the drone
        depth_disp = f"WALL GAP {wall_gap:2.0f}cm  b={int(step_out['rc'][1]):+d}"
    if geo:
        depth_disp = f"Board gap {scene.gap_cm:3.0f} cm  b={int(step_out['rc'][1]):+d}" if scene.gap_cm is not None else "Board gap --"
    spd_pct = int(round(float(step_out.get("speed_scale", 1.0)) * 100))
    ffx_v = float(step_out.get("ff_x_rc", 0.0))
    ffzu_v = float(step_out.get("ff_z_up_rc", step_out.get("ff_z_rc", 0.0)))
    ffzd_v = float(step_out.get("ff_z_down_rc", ffzu_v))
    mxx_v = int(step_out.get("max_x_rc", 0))
    mxzu_v = int(step_out.get("max_z_up_rc", step_out.get("max_z_rc", 0)))
    mxzd_v = int(step_out.get("max_z_down_rc", mxzu_v))
    if step_out.get("predictive", False):
        speed_cfg = f"Speed Cfg : {spd_pct:3d}% | v={ffx_v:.0f}/{ffzu_v:.0f}/-{ffzd_v:.0f} cm/s "
        gains = step_out.get("dbg") or {}
        if "x_gain" in gains:  # in flight: thrust response identified on line (1.00 = model)
            speed_cfg += f"| K x{gains['x_gain']:.2f} z{gains['z_gain']:.2f}"
        else:
            speed_cfg += f"max={mxx_v}/{mxzu_v}/-{mxzd_v}"
    else:
        speed_cfg = f"Speed Cfg : {spd_pct:3d}% | ff={ffx_v:.0f}/{ffzu_v:.0f}/-{ffzd_v:.0f} max={mxx_v}/{mxzu_v}/-{mxzd_v}"
    lines = [
        (f"Drone Pos : {pos_str}", (235, 235, 235)),
        (f"Speed     : {spd_cm:5.1f} cm/s  | Bat: {drone_state.get('bat', '--')}%  H: {drone_state.get('h', '--')}cm", (235, 235, 235)),
        (f"Error X/Z : ex={step_out['err_x_cm']:+6.2f} cm   ez={step_out['err_z_cm']:+6.2f} cm", (235, 235, 235)),
        (f"Path Err  : {step_out['err_radial_cm']:5.2f}cm | {depth_disp}", (235, 235, 235) if wall_gap is None else (60, 170, 255)),
        (
            speed_cfg,
            (0, 235, 255) if phase == MissionPhase.WAIT_START else (180, 240, 180),
        ),
    ]
    for i, (txt, col) in enumerate(lines):
        cv2.putText(right, txt, (14, y0 + i * 23), cv2.FONT_HERSHEY_SIMPLEX, 0.47, col, 1)

    rc = step_out["rc"]
    by = y0 + 116
    _draw_rc_bar(right, 14, by, panel_w - 28, 17, rc[0], "RC a (Roll)")
    _draw_rc_bar(right, 14, by + 23, panel_w - 28, 17, rc[1], "RC b (Ptch)")
    _draw_rc_bar(right, 14, by + 46, panel_w - 28, 17, rc[2], "RC c (Thrt)")
    _draw_rc_bar(right, 14, by + 69, panel_w - 28, 17, rc[3], "RC d (Yaw )")

    # Controls legend
    ky = max(by + 96, h - 64)
    cv2.line(right, (10, ky - 8), (panel_w - 10, ky - 8), (70, 70, 70), 1)
    cv2.putText(
        right,
        "Keys: [SPACE] Takeoff (once) | [C] Calibrate | [B] Background",
        (12, ky + 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (180, 220, 255),
        1,
    )
    cv2.putText(
        right,
        "      [ [ / ] ] Speed -10% / +10% | [0] 100%" if phase == MissionPhase.WAIT_START
        else "      Flying automatically: do not press anything",
        (12, ky + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (140, 245, 255),
        1,
    )
    cv2.putText(
        right,
        "      Danger only: [L] Land | [E] Cut motors   [Q] Exit",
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
