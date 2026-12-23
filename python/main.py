"""Shared R423 camera, control, telemetry and landing loop."""

import argparse
import csv
import math
import queue
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List

import cv2
import numpy as np
import yaml
from scipy.io import savemat

from auto_calibrate import apply_auto_calibration_to_cfg, run_auto_calibration
from camera_health import FrameRate, capture_details
from circle_geometry import CircleGeometry
from config_loader import FINAL_DIR, load_config, open_camera_capture
from field_monitor import DescentMonitor
from early_lap import EarlyLap
from square_geometry import SquareGeometry
from square_mission import MissionManager as SquareMission
import square_track
from field_profile import (CONFIGS, ROLES, PROFILES, apply_trial, apply_square_trial, draw_field_drone, field_span,
                           floor_hint, placement_reference)
from hud_visualizer import render_hud
from mission_manager import MissionManager, MissionPhase, PHASE_NAMES
from tello_driver import SimulatedTelloDriver, TelloUDPDriver
from track_extractor import extract_scene_reference, generate_synthetic_wall, normalize_mode
from vision_tracker import DroneVisionTracker, calibrated_tracker


def on_ground(state):
    return (state.get("state_age_ms",math.inf) <= 500
            and 0 < state.get("tof",0) <= 23 and state.get("h",100) <= 5)


class AsyncVideoWriter:
    """Non-blocking background video writer so MP4 encoding never delays the PID control loop."""

    def __init__(self, path: str, fps: float, frame_size: Tuple[int, int]):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(path, fourcc, fps, frame_size)
        self.accepted = 0
        self.q: "queue.Queue[Optional[np.ndarray]]" = queue.Queue(maxsize=60)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while True:
            item = self.q.get()
            if item is None:
                break
            self.writer.write(item)

    def write(self, frame: np.ndarray) -> int:
        try:
            self.q.put_nowait(frame)
            self.accepted += 1
            return self.accepted - 1
        except queue.Full:
            return -1

    def release(self) -> None:
        self.q.put(None)
        self.thread.join(timeout=3.0)
        self.writer.release()


class ThreadedCamera:
    """Low-latency threaded camera reader so control loop always gets the newest frame."""

    def __init__(self, cap: cv2.VideoCapture):
        self.cap = cap
        self.lock = threading.Lock()
        self.ret = False
        self.frame: Optional[np.ndarray] = None
        self.captured_at = 0.
        self.read_at = 0.
        self.stopped = False
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self) -> None:
        while not self.stopped:
            ret, frame = self.cap.read()
            with self.lock:
                self.ret = ret
                if ret:
                    self.frame = frame
                    self.captured_at = time.perf_counter()
            if not ret:
                time.sleep(0.01)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        with self.lock:
            self.read_at = self.captured_at
            return self.ret, None if self.frame is None else self.frame.copy()

    def release(self) -> None:
        self.stopped = True
        self.thread.join(timeout=1.0)
        self.cap.release()


def _apply_roi(frame: np.ndarray, roi: List[int]) -> np.ndarray:
    if len(roi) == 4 and roi[2] > 0 and roi[3] > 0:
        fh, fw = frame.shape[:2]
        x, y, w, h = [int(v) for v in roi]
        if 0 <= x < fw and 0 <= y < fh:
            x2 = min(fw, x + w)
            y2 = min(fh, y + h)
            if x2 - x >= 32 and y2 - y >= 32:
                return frame[y:y2, x:x2]
    return frame


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="R423 circle and square")
    parser.add_argument("--shape", choices=ROLES, default="circle")
    parser.add_argument("run", choices=("SIM", "LIVE"))
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--session-id", default="manual")
    parser.add_argument("--headless", action="store_true", help="Synthetic SIM for offline checks")
    parser.add_argument("--slow-start", action="store_true", help="SIM only: slower first response")
    args = parser.parse_args(argv)
    if args.headless and args.run != "SIM":
        parser.error("LIVE requires the interactive camera HUD")
    if args.slow_start and (args.run != "SIM" or args.shape != "circle"):
        parser.error("--slow-start requires a circle SIM")
    return args


def main() -> None:
    args = parse_args()
    square = args.shape == "square"
    cfg = load_config(FINAL_DIR / CONFIGS[args.shape])
    trial = ROLES[args.shape][args.profile]
    cfg["project"].update(shape=args.shape, role=args.profile)
    extract = square_track.extract_scene_reference if square else extract_scene_reference
    dry_run = args.run == "SIM"
    cfg["project"].update(mode="theme1", dry_run=dry_run, session_id=args.session_id,
                          video_source="synthetic" if args.headless else "camera")
    early = EarlyLap(trial)
    if square:
        apply_square_trial(cfg, trial)
        known_cm = cfg["square_geometry"]["side_cm"]
        tune = cfg["controller"]["square"]
        print(f"[{args.run}] Square {args.profile} ({trial}) | X/Z limits {tune['speed_cm_s']} cm/s")
    else:
        apply_trial(cfg, trial)
        g = cfg["circle_geometry"]
        known_cm = g["diameter_cm"]
        launch = cfg["project"]["launch"]
        print(f"[Launch] X={launch['x_cm']:+g} cm, body gap={g['body_board_cm']:g} cm")
        print("[Right entry]",cfg["controller"]["right_entry"])
        if dry_run:
            cfg["project"]["sim_start"] = "slow" if args.slow_start else "normal"
            print("[SIM] R field response:",cfg["project"]["sim_start"])
        vt_cfg = cfg["vision_track"]
        rc_cfg = cfg["drone"]["rc_limits"]
        print(f"[{args.run}] {args.profile} ({trial}) | full circle | automatic calibration")
        print(
            f"[Speed] Active config: ff_x={vt_cfg.get('tangent_feedforward_x_rc', vt_cfg.get('tangent_feedforward_rc'))}, "
            f"ff_z={vt_cfg.get('tangent_feedforward_z_rc', vt_cfg.get('tangent_feedforward_rc'))}, "
            f"max_x={rc_cfg['max_x']}, max_z={rc_cfg['max_z']}"
        )

    mode = (square_track.normalize_mode if square else normalize_mode)(cfg["project"]["mode"])
    px2cm = float(cfg["camera"]["px2cm"])
    roi = list(cfg["camera"].get("roi", [0, 0, 0, 0]))
    flip_h = bool(cfg["camera"].get("flip_horizontal", False))
    ctrl_rate = float(cfg["drone"].get("control_rate_hz", 25.0))
    loop_dt_target = 1.0 / max(1.0, ctrl_rate)
    out_dir = Path(cfg["_meta"]["output_dir"])

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_name = f"{timestamp}_{args.shape}_{args.profile}_{trial.lower()}_{args.run.lower()}"
    run_dir = out_dir / run_name

    # 1. Initialize video source
    threaded_cam = None
    cap = None
    is_live_cam = False
    if not args.headless:
        src = int(cfg["camera"]["index"])
        cap = open_camera_capture(src, cfg, warmup_reads=3, allow_fail=dry_run, preflight=True)
        if cap.isOpened():
            cfg["project"]["camera_readback"] = capture_details(cap)
            threaded_cam = ThreadedCamera(cap)
            is_live_cam = True
            time.sleep(0.4)
        else:
            cap.release()
            cap = None
            if not dry_run:
                raise RuntimeError("LIVE requires a camera")
    if not is_live_cam:
        print(f"[SIM] Using a synthetic {args.shape}. No camera or drone.")
        cfg["project"]["video_source"] = "synthetic"
        synthetic_base_frame = (square_track.generate_synthetic_wall(mode, 640, 640, flight=True)
                                if square else generate_synthetic_wall(mode, 640, 600, field=True))

    def read_base_frame() -> Tuple[bool, Optional[np.ndarray]]:
        if threaded_cam is None:
            return True, synthetic_base_frame.copy()
        ret, frm = threaded_cam.read()
        if not ret or frm is None:
            return False, None
        if flip_h:
            frm = cv2.flip(frm, 1)
        return True, _apply_roi(frm, roi)

    # 2. Learn clean background and extract standard input path
    tracker = DroneVisionTracker(cfg)
    bg_frames = int(cfg["vision_drone"].get("bg_learn_frames", 25))
    print(f"[Init] 正在學習乾淨背景 ({bg_frames} 幀)... 請讓人和無人機都離開畫面，等 WAIT_START 再擺機。")
    clean_bg = None
    learned_frames: List[np.ndarray] = []
    for _ in range(bg_frames):
        ok, frm = read_base_frame()
        if ok and frm is not None:
            tracker.learn_background_frame(frm)
            clean_bg = frm
            if len(learned_frames) == 12:
                learned_frames.pop(0)
            if len(learned_frames) < 12:
                learned_frames.append(frm.copy())
        if is_live_cam:
            time.sleep(0.03)
    if clean_bg is None:
        raise RuntimeError("無法讀取畫面來學習背景。")

    print(f"[AutoCalib] 執行起飛前自動校正 (known={known_cm:g}cm)...")
    try:
        cal_res = run_auto_calibration(learned_frames or [clean_bg], cfg, mode=mode,
                                       known_cm=known_cm, compute_roi=False)
    except ValueError as exc:
        if threaded_cam is not None:
            threaded_cam.release()
        print(f"[Calibration] {exc} Check framing or use setup 2/3/5 and retry.")
        return
    for note in cal_res.notes:
        print(f"[AutoCalib] {note}")
    if cal_res.ok:
        apply_auto_calibration_to_cfg(cfg, cal_res, write_yaml=(not dry_run))
        px2cm = float(cfg["camera"]["px2cm"])
        tracker = calibrated_tracker(cfg, learned_frames or [clean_bg], clean_bg, field=True)
        ref = cal_res.ref if cal_res.ref is not None else extract(clean_bg, cfg)
    else:
        ref = extract(clean_bg, cfg)
    for note in ref.notes:
        print(f"[Track] {note}")

    def setup_plane(scene, background):
        if square:
            geo = SquareGeometry(cfg, scene)
            control = geo.control_scene(scene)
            meta = geo.metadata(control, background.shape)
            cfg["project"]["projection_fit"] = meta
            print(f"[Geometry] Right X={geo.start_x:+.0f} cm | board gap {geo.gap_cm:.0f} cm | "
                  f"margins: path {meta['path_margin_px']:.0f}px, floor {meta['floor_margin_px']:.0f}px")
            if meta["path_margin_px"] < 38 or meta["floor_margin_px"] < 15:
                print("[Geometry] Check framing before takeoff. Widen ROI or re-centre camera.")
            return geo, control, 1.
        if (scene.circle_params is None or any("WARNING" in note for note in scene.notes)):
            raise ValueError("Field profile requires a detected circle. No fallback path allowed.")
        geo = CircleGeometry.calibrate(cfg, scene, background)
        control = geo.control_scene(scene, cfg)
        meta = geo.metadata(control, background.shape)
        cfg["project"]["projection_fit"] = meta
        print(f"[GEO] {geo.fit} | {cfg['project']['projection']} | "
              f"camera to body ~{geo.nominal:.0f} cm | body to board ~{geo.gap_cm:.0f} cm")
        print(f"[GEO] Image margins: circle {meta['path_margin_px']:.0f}px, "
              f"floor {meta['floor_margin_px']:.0f}px. Cyan board / gold flight image.")
        if meta["path_margin_px"] < 40 or meta["floor_margin_px"] < 12:
            print("[GEO] Check framing before takeoff. Re-centre the camera or widen the ROI.")
        return geo, control, 1.

    geometry, control_ref, control_scale = setup_plane(ref, clean_bg)

    # 3. Drone driver setup (create run_dir only after drone connection succeeds!)
    driver = SimulatedTelloDriver(cfg, slow=args.slow_start) if dry_run else TelloUDPDriver(cfg)
    driver.early_lap = early
    if not driver.connect():
        driver.close()
        if not dry_run:
            run_dir.mkdir(parents=True, exist_ok=True)
            driver.save_command_log(run_dir/"commands.csv", time.perf_counter())
            (run_dir/"outcome.txt").write_text("reason=handshake_failed\n", encoding="utf8")
        raise RuntimeError("無法連線至 Tello 無人機！請確認 Wi-Fi 是否連上 TELLO-xxxxxx。")

    run_dir.mkdir(parents=True, exist_ok=True)
    show_placement = not dry_run
    marker = (placement_reference(out_dir,args.session_id,cfg["camera"],shape=args.shape)
              if show_placement else None)
    bg_path = run_dir / "bg.jpg"

    def save_background():
        # Keep legacy JPG for analysis scripts and the exact pixels for R423 replay.
        for path in ([bg_path, run_dir / "bg.png"]):
            ok_enc, buf = cv2.imencode(path.suffix, clean_bg)
            if ok_enc:
                buf.tofile(str(path))

    save_background()

    def save_run_config() -> None:
        cfg_clean = {k: v for k, v in cfg.items() if k != "_meta"}
        cfg_out_path = run_dir / "config.yaml"
        with cfg_out_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg_clean, f, allow_unicode=True, sort_keys=False)

    state0 = driver.get_state()
    if not dry_run:
        print(f"[Drone] 連線成功！電量={state0.get('bat', '--')}% (dry_run={dry_run})")
    if not dry_run and int(state0.get("bat", 100)) < int(cfg["drone"].get("min_battery_pct", 20)):
        driver.close()
        save_run_config()
        driver.save_command_log(run_dir/"commands.csv", time.perf_counter())
        (run_dir / "outcome.txt").write_text(
            f"reason=preflight_low_battery\nbat={state0.get('bat')}\n",encoding="utf8")
        raise RuntimeError(f"電量過低 ({state0.get('bat')}%)，請更換電池後再試！")

    def reset_control():
        if isinstance(driver, SimulatedTelloDriver):
            driver.configure_projection(geometry)
            if square:
                cfg["project"]["sim_plant"] = driver.plant.label
            print(f"[SIM] camera to flight plane = {driver.depth_ref_cm:.1f} cm"
                  f", initial span ~{driver.projected_span_px():.1f} px")
        if square:
            return SquareMission(cfg, control_ref, 1.), DescentMonitor(-geometry.bottom, 1.)
        return (MissionManager(cfg, control_ref, control_scale),
                DescentMonitor(float(control_ref.waypoints_px[:,1].max()), control_scale))

    mission, descent = reset_control()
    save_run_config()

    win_name = f"{args.shape.title()} {trial} | NTUEE Final Control HUD"
    cursor = []
    if not args.headless:
        cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
        def inspect_position(event, x, y, flags, userdata):
            # Readout only. Cursor events never modify the path or calibration.
            scale = float(cfg["logging"].get("hud_scale", 1.))
            cursor[:] = [x/scale, y/scale]
        cv2.setMouseCallback(win_name, inspect_position)

    # Video writers
    raw_writer = None
    hud_writer = None
    save_raw = bool(cfg["logging"].get("save_video_raw", True))
    save_hud = bool(cfg["logging"].get("save_video_hud", True))

    if args.headless:
        up_cm = int(cfg["drone"].get("initial_up_cm", 0))
        driver.takeoff_async(initial_up_cm=up_cm)
        if driver.is_flying:
            mission.start_mission()

    records: List[Dict[str, Any]] = []
    timeline = []
    hud_actions = []
    previous_capture = 0.
    camera_rate = FrameRate()
    video_start = time.perf_counter()
    trail_px: List[Tuple[float, float]] = []
    t_start = time.perf_counter()
    last_t = t_start
    fps_smooth = ctrl_rate
    landing_rows = []
    landing_requested = False

    def request_landing(reason):
        """Keep recording while land waits for a reply. No further tracking RC."""
        nonlocal landing_requested
        landing_requested = True
        outcome_file = run_dir / "outcome.txt"
        result = {"reply":False}
        observed = "unverified"
        manual_retries = 0
        def send_land():
            result["reply"] = driver.land()

        if dry_run or not (driver.is_flying or driver.takeoff_attempted):
            send_land()
        else:
            worker = threading.Thread(target=send_land)
            worker.start()
            finished = None
            ground_since = None
            last_request = time.perf_counter()
            last_capture = previous_capture
            try:
                while True:
                    now = time.perf_counter()
                    state = driver.get_state()
                    if on_ground(state):
                        if ground_since is None:
                            ground_since = now
                    else:
                        ground_since = None
                    if not worker.is_alive():
                        if finished is None:
                            finished = now
                        grounded = ground_since is not None and now-ground_since >= .5
                        if now-finished > .8 and grounded:
                            observed = "ground_telemetry"
                            break
                    ok, tail = read_base_frame()
                    idx = raw_writer.write(tail) if ok and raw_writer is not None else -1
                    landing_rows.append((now-video_start,idx,"LANDING_OBSERVE",0,state.get("h"),
                                         state.get("tof"),state.get("state_age_ms"),state.get("time"),
                                         state.get("bat"),int(threaded_cam.read_at == last_capture)))
                    last_capture = threaded_cam.read_at
                    if not args.headless:
                        view = tail.copy() if ok else np.zeros_like(clean_bg)
                        cv2.putText(view,"LAND requested - verify touchdown",(6,24),
                                    cv2.FONT_HERSHEY_SIMPLEX,.55,(0,210,255),2)
                        msg = ("Sending land" if finished is None else
                               "Reply received" if result["reply"] else "NO LAND REPLY")
                        cv2.putText(view,f"{msg}   ToF {state.get('tof','?')} cm",(6,50),
                                    cv2.FONT_HERSHEY_SIMPLEX,.5,(0,210,255),2)
                        cv2.putText(view,"[L] Retry land    [E] Emergency",(6,76),
                                    cv2.FONT_HERSHEY_SIMPLEX,.5,(0,210,255),2)
                        if finished is not None:
                            cv2.putText(view,"[G] Only if landed and props stopped",(6,102),
                                        cv2.FONT_HERSHEY_SIMPLEX,.49,(0,210,255),2)
                        cv2.imshow(win_name,view)
                    key = cv2.waitKey(1) & 0xFF if not args.headless else 255
                    if key in (ord("E"),ord("e")):
                        driver.emergency()
                        reason = "emergency_during_land"
                        break
                    if key in (ord("g"),ord("G")) and finished is not None:
                        observed = "operator_confirmed"
                        break
                    if key in (ord("l"),ord("L")) and now-last_request >= 1.:
                        last_request = now
                        manual_retries += 1
                        if worker.is_alive():
                            driver.retry_pending_land()
                        else:
                            worker.join()
                            finished = None
                            result["reply"] = False
                            worker = threading.Thread(target=send_land)
                            worker.start()
                    time.sleep(max(0., loop_dt_target-(time.perf_counter()-now)))
            finally:
                worker.join()
        landed = result["reply"]
        outcome_file.write_text(f"reason={reason}\nland_reply_ok={landed}\n"
                                f"ground_check={observed}\nmanual_land_retries={manual_retries}\n",encoding="utf8")
        if not landed:
            print("[Mission] 未收到降落確認，請目視檢查實機。")

    try:
        while True:
            t_loop_start = time.perf_counter()
            dt = max(1e-3, t_loop_start - last_t)
            last_t = t_loop_start
            elapsed = t_loop_start - t_start
            fps_smooth = 0.9 * fps_smooth + 0.1 * (1.0 / dt)

            ok, frame = read_base_frame()
            if not ok or frame is None:
                print("[Video] 影像串流結束。")
                break

            if dry_run and (driver.is_flying or driver.takeoff_pending):
                sim_x_cm, sim_y_cm = driver.step_physics(leg=mission.square.leg if square else 0)
                # Only the renderer sees the plant's true depth.
                proj_x, proj_y = geometry.pixels([sim_x_cm, sim_y_cm], driver.depth_cm)
                draw_field_drone(frame, proj_x, proj_y, driver.projected_span_px())

            # Vision update
            det = tracker.update(frame, dt, launch=mission.phase in (
                MissionPhase.WAIT_START, MissionPhase.TAKEOFF_HOVER))

            if det.found and det.centroid_px is not None and mission.phase != MissionPhase.WAIT_START:
                trail_px.append(det.centroid_px)

            # Zero-latency handoff: start mission on the exact frame async takeoff finishes
            if mission.phase == MissionPhase.WAIT_START and driver.is_flying:
                mission.start_mission()

            # Control step (pass unsmoothed clean bbox size for depth-plane hold)
            raw_wh = det.raw_wh_px if (det.found and not det.coasting) else None
            captured = threaded_cam.read_at if threaded_cam else t_loop_start
            age_ms = (time.perf_counter()-captured)*1000
            duplicate = captured == previous_capture
            previous_capture = captured
            span, radius = None, 0
            if raw_wh and age_ms < 150:
                settings = cfg["controller"]["depth_hold"]
                span, radius = field_span(frame, clean_bg, det.centroid_px, settings)
            observed_span = span
            span = geometry.front_span(det.centroid_px, span)
            issue = ""
            if not dry_run and driver.get_state().get("state_age_ms", math.inf) > 500:
                issue = "telemetry_stale"
                span = None
            elif age_ms >= 150:
                issue = "camera_stale"
            elif not raw_wh:
                issue = "tracking_lost"
            elif span is None:
                issue = "width_lost"
            elif mission.depth_ref_w_px and not .80*mission.depth_ref_w_px <= span <= 1.20*mission.depth_ref_w_px:
                issue = "width_out_of_range"
            depth_fresh = (raw_wh is not None and age_ms < 150) if square else not issue
            depth_updated = geometry.update_depth(
                dt, mission.depth_w_ema, mission.depth_ref_w_px,
                mission.depth_valid and depth_fresh and not duplicate)
            position = tuple(geometry.position(det.centroid_px)) if det.centroid_px is not None else None
            if mission.phase == MissionPhase.WAIT_START and (square or mission.nearest_entry):
                mission.observe_ascent(span,driver.get_state().get("tof",0),
                                       not duplicate,getattr(driver,"takeoff_pending",False))
                if driver.takeoff_pending and not duplicate:
                    offset = None
                    if not issue and position is not None:
                        offset = (geometry.handoff_offset(position) if square else
                                  (position-control_ref.waypoints_px[0])*control_scale)
                    if driver.try_early_lap(captured,offset,span,mission.ascent_ref):
                        mission.start_mission()
                        print(f"[{trial}] EARLY handoff: {early.reason}")
            if square:
                width_confirmed = bool(raw_wh and observed_span and
                                       .80*observed_span <= raw_wh[0] <= 1.20*observed_span and
                                       1.4 <= raw_wh[0]/max(1,raw_wh[1]) <= 5.5)
                step_out = mission.step(dt, position, span_px=span, repeated=duplicate,
                                        span_issue=issue, width_confirmed=width_confirmed)
            else:
                step_out = mission.step(dt, position,
                                        span_px=span, repeated=duplicate and span is not None,
                                        span_issue=issue)
                if dry_run and mission.phase == MissionPhase.TRACKING:
                    driver.right_sim.start_tracking(driver._flight_elapsed_s)
            step_out["profile"] = args.profile
            step_out["takeoff_pending"] = getattr(driver, "takeoff_pending", False)
            if early.claimed_at is not None:
                handoff = "EARLY"
            elif driver.is_flying:
                handoff = "ACK"
            else:
                handoff = early.reason if not early.closed else "NO ACK"
            step_out["handoff"] = handoff
            step_out["handoff_result"] = driver.takeoff_result
            attempted = getattr(driver, "takeoff_attempted", False)
            step_out["takeoff_unconfirmed"] = attempted and not step_out["takeoff_pending"] and not driver.is_flying
            step_out["entry_idx"] = mission.entry_idx
            step_out["span_issue"] = issue
            if threaded_cam is not None:
                step_out["fresh_hz"] = camera_rate.observe(time.perf_counter(), captured)
                step_out["observed_span_px"] = observed_span
                if (tracker.seam_skipped or
                              (raw_wh and raw_wh[0] > 100 and raw_wh[0] > 8 * raw_wh[1])):
                    step_out["line_in_mask"] = True
            hint = None
            image_ref = geometry.image_scene(control_ref)
            if mission.phase == MissionPhase.WAIT_START and not attempted:
                x_cm = geometry.start_x if square else launch["x_cm"]
                step_out["launch_floor_px"] = geometry.pixels([x_cm, -2.5], geometry.nominal)
                step_out["launch_x_cm"] = x_cm
            if (not dry_run and mission.phase == MissionPhase.WAIT_START
                    and not step_out["takeoff_pending"] and not attempted):
                hint = floor_hint(frame, step_out.get("launch_floor_px",image_ref.waypoints_px[0])[0],
                                  include_board_edge=show_placement)
                step_out["floor_hint"] = hint
                step_out["placement_reference"] = marker
            rc = step_out["rc"]

            if driver.is_flying and mission.phase not in (MissionPhase.WAIT_START, MissionPhase.LANDED):
                driver.send_rc(*rc)

            drone_state = driver.get_state()
            # Observe after dispatch. A warning cannot replace RC or change phase.
            descent_event = ""
            if not dry_run and driver.is_flying and not step_out["should_land"]:
                descent_event = descent.check(elapsed, drone_state,
                                              position if raw_wh and age_ms < 150 else None, rc[2])
            step_out["descent_event"] = descent_event
            if position is not None and not det.coasting and age_ms < 150:
                error = abs(float(geometry.error(position) if square else geometry.radial(position)))
                limits = cfg[args.shape + "_zones"]
                zone = ("I" if error <= limits["inner_inclusive_cm"] else
                        "III" if error >= limits["far_inclusive_cm"] else "II")
                step_out["zone_label"] = f"{zone}  {error:.1f}cm"
            if (cursor and cursor[0] < frame.shape[1] and
                    mission.phase == MissionPhase.WAIT_START and not step_out["takeoff_pending"]):
                step_out["inspect_cm"] = geometry.position(cursor)
            hud = render_hud(
                frame,
                det,
                image_ref,
                step_out,
                trail_px,
                drone_state,
                elapsed,
                fps_smooth,
                px2cm,
                dry_run,
                mode,
                hud_scale=float(cfg["logging"].get("hud_scale", 1.0)),
                geometry=geometry,
                board_ref=ref,
            )

            raw_index = hud_index = -1
            if save_raw:
                if raw_writer is None:
                    raw_writer = AsyncVideoWriter(
                        str(run_dir / "raw.mp4"), ctrl_rate, (frame.shape[1], frame.shape[0])
                    )
                raw_index = raw_writer.write(frame)

            if save_hud:
                if hud_writer is None:
                    hud_writer = AsyncVideoWriter(
                        str(run_dir / "hud.mp4"), ctrl_rate, (hud.shape[1], hud.shape[0])
                    )
                hud_index = hud_writer.write(hud)
            video_s = t_loop_start - video_start
            timeline.append((video_s, raw_index, hud_index, PHASE_NAMES[mission.phase],
                             int(getattr(driver, "takeoff_pending", False)), drone_state.get("h"),
                             drone_state.get("tof"), drone_state.get("bat"), drone_state.get("time"),
                             drone_state.get("state_age_ms"), *(det.centroid_px or ("","")),
                             int(det.coasting), observed_span, radius, issue, int(duplicate),
                             round(age_ms, 2), drone_state.get("rc_send_errors"),
                             drone_state.get("last_rc_errno"), "",
                             *(hint or ("","","")), mission.ascent_ref, mission.depth_ref_w_px,
                             step_out["diagnostic"], descent_event, int(attempted),
                             getattr(driver, "takeoff_result", ""), drone_state.get("rc_packets_sent"),
                             drone_state.get("rc_gap_ms"), drone_state.get("yaw"),
                             drone_state.get("roll"), drone_state.get("pitch"),handoff,
                             step_out.get("fresh_hz"), *(raw_wh or ("","")),
                             int(step_out.get("line_in_mask", False)),
                             driver.x_cm if dry_run and attempted else None,
                             -driver.y_cm if dry_run and attempted else None,
                             *((geometry.board_cm-driver.depth_cm if dry_run and attempted else None,
                                geometry.board_cm-geometry.distance,
                                *(position if position is not None else ("","")),
                                mission.width_mode, int(width_confirmed), int(mission.pose_fresh)) if square else ())))

            # Log data while active
            if mission.phase != MissionPhase.WAIT_START:
                dx = det.centroid_px[0] if det.centroid_px else math.nan
                dy = det.centroid_px[1] if det.centroid_px else math.nan
                tx, ty = step_out["target_px"] or (math.nan, math.nan)
                nx, ny = step_out["nearest_px"] or (math.nan, math.nan)
                cx, cy = position if position is not None else (math.nan, math.nan)
                if square:
                    projection_fields = dict(
                        body_board_est_cm=geometry.board_cm-geometry.distance,
                        sim_x_cm=driver.x_cm if dry_run else math.nan,
                        sim_height_cm=-driver.y_cm if dry_run else math.nan,
                        width_confirmed=int(width_confirmed),
                        width_recovery=int(mission.width_mode=="recover"),
                        pose_fresh=int(mission.pose_fresh),
                        pose_only=int(mission.pose_fresh and not mission.depth_valid),
                        apex_handoff=int(early.apex_used),
                        bottom_advance_ratio=mission.bottom_advance,
                        **mission.square.metrics)
                else:
                    ray = geometry.ray([dx, dy])
                    projection_fields = dict(
                        board_x_cm=cx, height_est_cm=-cy,
                        ray_x_cm=ray[0], ray_height_cm=-ray[1],
                        camera_body_est_cm=geometry.distance,
                        body_board_est_cm=geometry.board_cm - geometry.distance,
                        depth_est_updated=int(depth_updated),
                        fixed_err_cm=geometry.radial(geometry.position([dx,dy],geometry.nominal)),
                        signed_err_cm=geometry.radial([cx,cy]),
                        sim_x_cm=driver.x_cm if dry_run else math.nan,
                        sim_height_cm=-driver.y_cm if dry_run else math.nan,
                        sim_signed_err_cm=geometry.radial([driver.x_cm,driver.y_cm]) if dry_run else math.nan)
                    projection_fields.update({
                        "right_up_reduction_rc": step_out.get("right_up_reduction_rc",0.),
                        **{key: step_out[key] if step_out.get(key) is not None else math.nan
                           for key in ("right_initial_up_cm_s",
                                       "right_initial_reduction","left_offset_x_rc","left_offset_z_rc",
                                       "right_roll_trim_rc")},
                        "progress_steps": mission.progress_steps,
                        "lap_deg": mission.lap_deg if mission.trial_circle else math.nan,
                        "down_rate_cm_s": step_out["down_rate_cm_s"] if step_out.get("down_rate_cm_s") is not None else math.nan,
                        "descent_correction_rc": step_out.get("descent_correction_rc",0.),
                        "finish_scale": step_out.get("finish_scale",1.),
                        "finish_z_scale": step_out.get("finish_z_scale",1.),
                        "finish_lead_delta_rc": step_out.get("finish_lead_delta_rc",0.),
                        "lead_x_rc": step_out.get("lead_x_rc",0.),
                        "arc_trim_rc": step_out.get("arc_trim_rc",0.),
                        "roll_before_preview_rc": step_out.get("roll_before_preview_rc",0.),
                        "descent_blend": step_out.get("descent_blend",0.),
                        "path_x_rc": step_out.get("path_x_rc",0.),
                        "path_z_rc": step_out.get("path_z_rc",0.),
                        "crest_vx_cm_s": step_out["crest_vx_cm_s"] if step_out.get("crest_vx_cm_s") is not None else np.nan,
                        "crest_assist_rc": step_out.get("crest_assist_rc",0.),
                        "error_speed_scale": step_out.get("error_speed_scale",1.),
                        "lead_z_rc": step_out.get("lead_z_rc",0.),
                    })
                records.append(
                    {
                        "time_s": elapsed,
                        "video_s": video_s,
                        "early_handoff": int(handoff=="EARLY"),
                        "takeoff_pending": int(step_out["takeoff_pending"]),
                        "raw_frame": raw_index,
                        "hud_frame": hud_index,
                        "dt_ms": dt*1000,
                        "capture_age_ms": age_ms,
                        "duplicate_frame": int(duplicate),
                        "coasting": int(det.coasting),
                        "span_px": span if span is not None else math.nan,
                        "observed_span_px": observed_span if observed_span is not None else math.nan,
                        "span_search_radius": radius,
                        "last_rc_errno": drone_state.get("last_rc_errno", 0),
                        "span_valid": int(mission.depth_valid),
                        "span_gap_s": mission.depth_gap,
                        "depth_bias_rc": mission.depth_bias,
                        "control_width_px": (mission.control_width if mission.depth_valid and
                                             mission.control_width is not None else math.nan),
                        "width_rate_px_s": mission.width_rate if mission.depth_valid else math.nan,
                        "depth_target_rc": mission.depth_target if mission.depth_valid else math.nan,
                        "depth_output_rc": mission.depth_output,
                        "depth_abort": 0,  # compatibility with older data.mat readers
                        "uncommanded_descent": int(descent_event == "uncommanded_descent"),
                        "unexpected_low_altitude": int(descent_event == "unexpected_low_altitude"),
                        "pitch_saturation_s": mission.saturation_s,
                        "scale_guard_score": mission.drift_s,
                        "entry_idx": mission.entry_idx,
                        "rc_packets_sent": drone_state.get("rc_packets_sent", math.nan),
                        "rc_gap_ms": drone_state.get("rc_gap_ms", math.nan),
                        "depth_ratio": (mission.depth_w_ema / mission.depth_ref_w_px - 1
                                        if mission.depth_w_ema and mission.depth_ref_w_px else math.nan),
                        "motor_time": drone_state.get("time", math.nan),
                        **{k: drone_state.get(k, math.nan) for k in
                           ("vgx", "vgy", "agx", "agy", "agz", "baro", "templ", "temph")},
                        "phase_id": int(mission.phase),
                        "phase": PHASE_NAMES[mission.phase],
                        "px_x": dx,
                        "px_y": dy,
                        **projection_fields,
                        "real_x_cm": cx * control_scale,
                        "real_y_cm": cy * control_scale,
                        "target_x_cm": tx * control_scale,
                        "target_y_cm": ty * control_scale,
                        "nearest_x_cm": nx * control_scale,
                        "nearest_y_cm": ny * control_scale,
                        "err_x_cm": step_out["err_x_cm"],
                        "err_z_cm": step_out["err_z_cm"],
                        "err_radial_cm": step_out["err_radial_cm"],
                        "rc_a": rc[0],
                        "rc_b": rc[1],
                        "rc_c": rc[2],
                        "rc_d": rc[3],
                        "bbox_w_px": det.bbox_px[2] if det.bbox_px else math.nan,
                        "bbox_h_px": det.bbox_px[3] if det.bbox_px else math.nan,
                        "raw_w_px": raw_wh[0] if raw_wh else math.nan,
                        "depth_w_px": step_out["depth_w_px"] if step_out["depth_w_px"] is not None else math.nan,
                        "depth_ref_w_px": step_out["depth_ref_w_px"] if step_out.get("depth_ref_w_px") else math.nan,
                        "depth_hold_enabled": int(step_out["depth_enabled"]),
                        "sim_depth_cm": drone_state.get("depth_cm", math.nan),
                        "sim_ref_cm": drone_state.get("depth_ref_cm", math.nan),
                        "bat": drone_state.get("bat", 0),
                        "h_cm": drone_state.get("h", 0),
                        "tof_cm": drone_state.get("tof", math.nan),
                        "vgz": drone_state.get("vgz", math.nan),
                        "pitch_deg": drone_state.get("pitch", math.nan),
                        "roll_deg": drone_state.get("roll", math.nan),
                        "yaw_deg": drone_state.get("yaw", math.nan),
                        "state_age_ms": drone_state.get("state_age_ms", math.nan),
                        "rc_send_errors": drone_state.get("rc_send_errors", math.nan),
                    }
                )

            if step_out["should_land"]:
                print("[Mission] path_end: requesting landing.")
                request_landing("path_end")
                if not dry_run:
                    print("[Mission] 已請求降落，請確認實機停槳。")
                break
            if not args.headless:
                cv2.imshow(win_name, hud)
                key = cv2.waitKey(1) & 0xFF
            else:
                key = 255

            if key in b" cCbBlLqQeE\x1b":
                action = {27:"ESC",32:"SPACE"}.get(key,chr(key).upper())
                hud_actions.append((time.perf_counter()-video_start, raw_index, hud_index,
                                    PHASE_NAMES[mission.phase], action))
            if key == 32:
                if mission.phase == MissionPhase.WAIT_START:
                    if not attempted and not getattr(driver, "takeoff_pending", False):
                        if show_placement:
                            marker = placement_reference(out_dir,args.session_id,cfg["camera"],hint,shape=args.shape)
                            cfg["project"]["placement_reference_px"] = list(marker) if marker else None
                        save_run_config()
                        up_cm = int(cfg["drone"].get("initial_up_cm", 0))
                        t_start = time.perf_counter()
                        driver.takeoff_async(initial_up_cm=up_cm)
                        if driver.is_flying:
                            mission.start_mission()
            elif key in (ord("c"), ord("C")) and mission.phase == MissionPhase.WAIT_START and not attempted and not getattr(driver, "takeoff_pending", False):
                print(f"[AutoCalib] 執行一鍵現場自動校正 (known={known_cm:g}cm)...")
                cal_frames = [frame.copy()]
                if is_live_cam:
                    for _ in range(8):
                        ok_c, frm_c = read_base_frame()
                        if ok_c and frm_c is not None:
                            cal_frames.append(frm_c.copy())
                        time.sleep(0.02)
                try:
                    cal_res = run_auto_calibration(cal_frames, cfg, mode=mode, known_cm=known_cm, compute_roi=False)
                except ValueError as exc:
                    print(f"[Calibration] {exc} Previous calibration unchanged.")
                    continue
                for note in cal_res.notes:
                    print(f"[AutoCalib] {note}")
                if cal_res.ok:
                    apply_auto_calibration_to_cfg(cfg, cal_res, write_yaml=(not dry_run))
                    px2cm = float(cfg["camera"]["px2cm"])
                    clean_bg = cal_frames[-1].copy()
                    tracker = calibrated_tracker(cfg, cal_frames, clean_bg, field=True)
                    ref = cal_res.ref if cal_res.ref is not None else extract(frame, cfg)
                    geometry, control_ref, control_scale = setup_plane(ref, clean_bg)
                    save_background()
                    mission, descent = reset_control()
                    save_run_config()
                    print(f"[AutoCalib] 完成！px2cm={px2cm:.5f}, shadow={cfg['vision_drone']['shadow_thresh']} (已更新並準備起飛)")
                else:
                    print("[AutoCalib] 警告：未偵測到完整紅線，維持原設定。")
            elif key in (ord("b"), ord("B")) and mission.phase == MissionPhase.WAIT_START and not attempted and not getattr(driver,"takeoff_pending",False):
                try:
                    ref = extract(frame, cfg)
                except ValueError as exc:
                    print(f"[Calibration] {exc} Previous background unchanged.")
                    continue
                tracker = calibrated_tracker(cfg, [frame], frame, field=True)
                clean_bg = frame.copy()
                geometry, control_ref, control_scale = setup_plane(ref, clean_bg)
                save_background()
                mission, descent = reset_control()
                save_run_config()
                print("[Init] 已重新學習背景並更新路徑參考。")
            elif key in (ord("l"), ord("L")):
                request_landing("manual_land")
                mission.trigger_land()
                break
            elif key in (ord("e"), ord("E")):
                driver.emergency()
                (run_dir / "outcome.txt").write_text("reason=emergency\n", encoding="utf-8")
                mission.trigger_land()
                break
            elif key in (ord("q"), ord("Q"), 27):
                if driver.is_flying or getattr(driver,"takeoff_pending",False):
                    request_landing("user_exit")
                elif getattr(driver,"takeoff_attempted",False):
                    request_landing("user_exit_unconfirmed_takeoff")
                else:
                    (run_dir / "outcome.txt").write_text("reason=preflight_exit\n",encoding="utf8")
                break

            # Maintain loop rate
            spent = time.perf_counter() - t_loop_start
            if spent < loop_dt_target:
                time.sleep(loop_dt_target - spent)

    except KeyboardInterrupt:
        print("\n[Main] 偵測到 Ctrl+C，執行安全降落...")
    finally:
        if not landing_requested and (driver.is_flying or getattr(driver,"takeoff_pending",False)):
            request_landing("interrupted")
        driver.close()
        if not dry_run:
            driver.save_command_log(run_dir/"commands.csv", video_start)
        if threaded_cam is not None:
            threaded_cam.release()
        elif cap is not None:
            cap.release()
        if raw_writer is not None:
            raw_writer.release()
        if hud_writer is not None:
            hud_writer.release()
        if not args.headless:
            cv2.destroyAllWindows()

    # Save telemetry logs (.csv & .mat for MATLAB analysis) + final effective config.yaml
    if hud_actions and cfg["logging"].get("save_csv", True):
        with (run_dir / "hud_actions.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(("video_s","raw_frame","hud_frame","phase","hud_action"))
            writer.writerows(hud_actions)
    if landing_rows:
        with (run_dir / "landing.csv").open("w",newline="",encoding="utf8") as f:
            writer = csv.writer(f)
            writer.writerow(("video_s","raw_frame","phase","takeoff_pending","h_cm",
                             "tof_cm","state_age_ms","motor_time","bat","duplicate_frame"))
            writer.writerows(landing_rows)
    if timeline and cfg["logging"].get("save_csv", True):
        with (run_dir / "timeline.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(("video_s","raw_frame","hud_frame","phase","takeoff_pending","h_cm",
                             "tof_cm","bat","motor_time","state_age_ms","px_x","px_y","coasting",
                             "observed_span_px","span_search_radius","span_issue","duplicate_frame",
                             "capture_age_ms","rc_send_errors","last_rc_errno","abort_reason",
                             "floor_x_px","floor_y_px","floor_clipped","ascent_ref_px","locked_ref_px",
                             "diagnostic","descent_event","takeoff_attempted","takeoff_result",
                             "rc_packets_sent","rc_gap_ms","yaw_deg","roll_deg","pitch_deg","handoff",
                             "fresh_hz","mask_w_px","mask_h_px","line_in_mask",
                             *(("sim_x_cm", "sim_height_cm", "sim_gap_cm", "body_board_est_cm",
                                "right_cm", "negative_height_cm", "width_mode", "width_confirmed", "pose_fresh")
                               if square else ("sim_launch_x_cm", "sim_launch_h_cm"))))
            writer.writerows(timeline)
    save_run_config()
    print(f"[Log] 已儲存當次設定：{run_dir / 'config.yaml'}")
    if records:
        if bool(cfg["logging"].get("save_csv", True)):
            csv_path = run_dir / "data.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
                writer.writeheader()
                writer.writerows(records)
            print(f"[Log] 已儲存 CSV：{csv_path}")

        if bool(cfg["logging"].get("save_mat", True)):
            mat_path = run_dir / "data.mat"
            mat_dict = {
                "mode": mode,
                "shape": args.shape,
                "trial": trial,
                "dry_run": int(dry_run),
                "px2cm": px2cm,
                "waypoints_px": ref.waypoints_px,
                "waypoints_cm": control_ref.waypoints_px * control_scale,
                "closed_loop": int(ref.closed_loop),
                "bg_image_path": str(bg_path),
                "kp_x": float(cfg["controller"]["track_pid"]["x"]["kp"]),
                "ki_x": float(cfg["controller"]["track_pid"]["x"]["ki"]),
                "kd_x": float(cfg["controller"]["track_pid"]["x"]["kd"]),
                "tf_x": float(cfg["controller"]["track_pid"]["x"]["tf"]),
                "kp_z": float(cfg["controller"]["track_pid"]["z"]["kp"]),
                "ki_z": float(cfg["controller"]["track_pid"]["z"]["ki"]),
                "kd_z": float(cfg["controller"]["track_pid"]["z"]["kd"]),
                "tf_z": float(cfg["controller"]["track_pid"]["z"]["tf"]),
            }
            if square:
                mat_dict.update(corners_px=ref.corners_px, corners_cm=control_ref.corners_px)
            mat_dict.update(board_to_roi=geometry.matrix,
                            nominal_aim_px=geometry.pixels(control_ref.waypoints_px,geometry.nominal))
            for k in records[0].keys():
                if k == "phase":
                    continue
                mat_dict[k] = np.array([r[k] for r in records], dtype=np.float64)
            savemat(str(mat_path), mat_dict)
            print(f"[Log] 已儲存 MAT：{mat_path}")


    # No video decoding or summaries in the control loop.
    try:
        if square:
            from square_report import report_run
        else:
            from flight_report import report_run
        report_run(run_dir, cfg)
    except (OSError, ValueError, KeyError, IndexError, cv2.error) as exc:
        print("[Report] Raw log saved, summary unavailable:", exc)


if __name__ == "__main__":
    main()
