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
    drone_state: Dict[str, Any],
    elapsed_s: float,
    fps: float,
    px2cm: float,
    dry_run: bool,
    mode: str,
    hud_scale: float = 1.0,
    geometry=None,
    board_ref=None,
) -> np.ndarray:
    """Create side-by-side live HUD frame (Camera+Overlay | Foreground Mask + Telemetry Panel)."""
    h, w = frame_bgr.shape[:2]
    left = frame_bgr.copy()

    square = hasattr(board_ref, "corners_px")
    shape = "SQUARE" if square else "CIRCLE"
    wps_int = np.round(ref.waypoints_px).astype(np.int32).reshape(-1, 1, 2)
    if geometry:
        step_out = dict(step_out)
        for key in ("target_px", "nearest_px"):
            if step_out[key] is not None:
                step_out[key] = tuple(geometry.pixels(step_out[key]))
        board = np.rint(board_ref.waypoints_px).astype(np.int32)
        cv2.polylines(left, [board], True, (255,255,0), 1, cv2.LINE_AA)
    cv2.polylines(left, [wps_int], ref.closed_loop,
                  (0,185,255) if geometry else (255,255,0), 2, cv2.LINE_AA)
    if len(ref.waypoints_px) > 0:
        index = step_out.get("entry_idx",0)
        sp = tuple(np.round(ref.waypoints_px[index]).astype(int))
        cv2.circle(left, sp, 7, (0, 255, 0), -1)
        if len(ref.waypoints_px) > 4:
            dp = tuple(np.round(ref.waypoints_px[(index+4)%len(ref.waypoints_px)]).astype(int))
            cv2.arrowedLine(left, sp, dp, (0, 255, 255), 2, tipLength=0.35)
        cv2.putText(left, "START", (sp[0] + 8, sp[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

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
    tag = "SIM" if dry_run else "LIVE"
    phase: MissionPhase = step_out["phase"]
    handoff = step_out.get("handoff")
    banner_y = h-34 if geometry and wps_int[:,:,1].min() < 45 else 0
    cv2.rectangle(left, (0, banner_y), (w, banner_y+34), (20, 20, 20), -1)
    cv2.putText(
        left,
        f"{tag} {step_out['profile']} | {handoff or shape} | {PHASE_NAMES[phase]}",
        (10, banner_y+23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 180) if phase != MissionPhase.WAIT_START else (0, 220, 255),
        2,
    )

    # Right panel: top half Foreground Mask (scaled), bottom half Control Telemetry
    panel_w = max(440, int(w * 0.45))
    right = np.full((h, panel_w, 3), (24, 26, 30), dtype=np.uint8)
    mask_h = max(70, min(int(h * .48), h-330))
    mask_bgr = cv2.cvtColor(det.mask, cv2.COLOR_GRAY2BGR)
    if len(trail_px) >= 2:
        pts = np.round(np.array(trail_px)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(mask_bgr, [pts], False, (0, 0, 255), 2)
    if det.found and det.centroid_px is not None:
        dc = (int(round(det.centroid_px[0])), int(round(det.centroid_px[1])))
        cv2.circle(mask_bgr, dc, 6, (0, 255, 0), -1)
    mask_resized = cv2.resize(mask_bgr, (panel_w - 20, mask_h - 35))
    title, tint = "Foreground Mask & Tracking", (220, 220, 220)
    if "fresh_hz" in step_out:
        hz = step_out["fresh_hz"]
        title = "Cam --" if hz is None else f"Cam {hz:.1f} fps"
        if hz is not None and hz < 25:
            tint = (65, 160, 255)
        span = step_out.get("observed_span_px")
        locked = step_out.get("depth_ref_w_px")
        if step_out.get("line_in_mask"):
            title += "  |  Check mask: long line"
            tint = (40, 110, 255)
        elif step_out.get("field_profile"):
            title += "  |  Width " + (f"{span:.0f}" if span else "--")
            title += "/" + (f"{locked:.1f}" if locked else "--") + " px"
        else:
            title += "  |  Mask & Tracking"
    cv2.putText(right, title, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, tint, 1, cv2.LINE_AA)
    right[30 : 30 + mask_resized.shape[0], 10 : 10 + mask_resized.shape[1]] = mask_resized

    y0 = mask_h + 15
    pos_str = (
        f"({det.centroid_px[0]*px2cm:6.1f}, {det.centroid_px[1]*px2cm:6.1f}) cm"
        if det.centroid_px is not None
        else "NOT DETECTED"
    )
    spd_cm = float(np.hypot(det.velocity_px_s[0], det.velocity_px_s[1]) * px2cm)
    if geometry and det.centroid_px is not None:
        xy = geometry.position(det.centroid_px)
        pos_str = f"X {xy[0]:+.1f} H {-xy[1]:.1f} cm"
        future = np.asarray(det.centroid_px) + np.asarray(det.velocity_px_s) * .01
        spd_cm = float(np.linalg.norm(geometry.position(future)-xy)*100.)
    dw = step_out.get("depth_w_px")
    dref = step_out.get("depth_ref_w_px")
    sim_d = drone_state.get("depth_cm")
    sim_dref = drone_state.get("depth_ref_cm")
    if step_out.get("field_profile"):
        widths = f"{dw:.1f}/{dref:.1f}" if dw and dref else "--/--"
        depth_disp = f"{step_out['field_profile']} W:{widths}"
        if sim_d is not None:
            depth_disp = f"Y:{sim_d:.0f} W:{widths}"
    elif not step_out["depth_enabled"]:
        depth_disp = "Depth hold OFF"
    elif sim_d is not None and sim_dref is not None:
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
        (f"Drone Pos : {pos_str}" + (f"  Trial {step_out['trial']}" if step_out.get("trial") else ""), (235, 235, 235)),
        (f"Speed     : {spd_cm:5.1f} cm/s  | Bat: {drone_state.get('bat', '--')}%  H: {drone_state.get('h', '--')}cm", (235, 235, 235)),
        (f"Error X/Z : ex={step_out['err_x_cm']:+6.2f} cm   ez={step_out['err_z_cm']:+6.2f} cm", (235, 235, 235)),
        (f"Path Err  : {step_out['err_radial_cm']:5.2f}cm | {depth_disp}", (235, 235, 235)),
        (
            f"Speed Cfg : {spd_pct:3d}% | ff={ffx_v:4.1f}/{ffz_v:4.1f}  max={mxx_v:2d}/{mxz_v:2d}",
            (0, 235, 255) if phase == MissionPhase.WAIT_START else (180, 240, 180),
        ),
    ]
    if phase == MissionPhase.WAIT_START and step_out.get("takeoff_unconfirmed"):
        lines[2] = ("TAKEOFF UNCONFIRMED - [L] Land", (40,90,255))
        lines[4] = ("No tracking RC. Do not retry SPACE.", (40,90,255))
    elif phase == MissionPhase.WAIT_START and step_out.get("trial"):
        start_x = step_out.get("launch_floor_px", ref.waypoints_px[index])[0]
        mark = step_out.get("placement_reference")
        if mark:
            cv2.circle(left, (round(mark[0]),round(mark[1])), 10, (255,225,0), 2)
        if step_out.get("takeoff_pending"):
            label = f"Waiting for takeoff reply   {elapsed_s:.1f}s"
        elif step_out.get("floor_hint"):
            x, y, clipped = step_out["floor_hint"]
            label = ("Floor cropped - check framing" if clipped else
                     f"Floor x/y: {x:.0f}/{y:.0f} px   Start x: {start_x:.0f}")
            cv2.drawMarker(left, (round(x),round(y)), (0,220,255), cv2.MARKER_CROSS, 10, 1)
            if mark and not clipped:
                label = (f"Start dx {x-start_x:+.0f}px   "
                         f"vs first {x-mark[0]:+.0f}/{y-mark[1]:+.0f} px")
        elif det.centroid_px and not det.coasting:
            x, y = det.centroid_px
            label = f"ROI x/y: {x:.0f}/{y:.0f} px   Start x: {start_x:.0f}"
        else:
            label = "No measured centre"
        lines[2] = (label, (0, 220, 255))
        if step_out.get("floor_hint"):
            lines[0] = (f"Placement preview only   Trial {step_out['trial']}", (235,235,235))
    else:
        lines[4] = (f"Lap {step_out.get('lap_deg',0.):.1f}  Assist {step_out.get('crest_assist_rc',0.):+.1f}  "
                    f"PD Z {step_out.get('path_z_rc',0.):+.1f}", (180,240,180))
    observation = step_out.get("descent_event") or step_out.get("diagnostic")
    if geometry and not step_out.get("takeoff_unconfirmed"):
        gap = geometry.board_cm - geometry.distance
        lines[4] = (f"Width gap ~{gap:.1f} cm   Cyan board / Gold aim", (0,210,255))
        lines[3] = (f"Est zone {step_out.get('zone_label','--')} | {depth_disp}",(235,235,235))
        if phase == MissionPhase.WAIT_START and not step_out.get("takeoff_pending"):
            markers = geometry.vertices if square else geometry.path(4)
            for p in geometry.pixels(markers):
                cv2.drawMarker(left, tuple(np.rint(p).astype(int)), (0,210,255),
                               cv2.MARKER_CROSS, 15, 2)
            if "inspect_cm" in step_out:
                p = step_out["inspect_cm"]
                deviation = geometry.error(p) if square else geometry.radial(p)
                lines[0] = (f"Cursor X {p[0]:+.1f}  H {-p[1]:.1f}  err {deviation:+.1f} cm",
                            (0,225,255))
            if "launch_floor_px" in step_out:
                floor = tuple(np.rint(step_out["launch_floor_px"]).astype(int))
                cv2.drawMarker(left, floor, (255,70,235), cv2.MARKER_TILTED_CROSS, 26, 2)
                lines[4] = (f"Pink X: body X {step_out['launch_x_cm']:+.0f} cm, gap {geometry.gap_cm:.0f} cm",
                            (255,110,235))
        elif square and phase == MissionPhase.TRACKING:
            pct = 100*step_out.get("lap_cm",0)/step_out.get("perimeter_cm",600)
            lines[4] = (f"Lap {pct:.0f}%  Turns {step_out.get('corners_passed',0)}/4  Gap ~{gap:.1f} cm",
                        (180,240,180))
    if observation:
        lines[4] = ("OBS: " + observation, (60,150,255))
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
        "Keys: [SPACE] Takeoff | [C] Auto-Calib | [B] BG | [L] Land",
        (12, ky + 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (180, 220, 255),
        1,
    )
    cv2.putText(
        right,
        (f"      EARLY | {step_out.get('handoff_result') or 'waiting for reply'} | [L] Land"
         if handoff == "EARLY" else
         ("      " + ((step_out.get("span_issue") if phase != MissionPhase.WAIT_START else "")
                       or "Fixed field profile"))),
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
