"""Main unified runner for NTUEE Automatic Control Final Project (Theme 1 & Theme 2)."""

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
from config_loader import load_config, open_camera_capture, resolve_video_source
from hud_visualizer import render_hud
from mission_manager import MissionManager, MissionPhase, PHASE_NAMES
from tello_driver import SimulatedTelloDriver, TelloUDPDriver
from track_extractor import LaserSpotDetector, extract_scene_reference, generate_synthetic_wall, normalize_mode
from vision_tracker import DroneVisionTracker


class AsyncVideoWriter:
    """Non-blocking background video writer so MP4 encoding never delays the PID control loop."""

    def __init__(self, path: str, fps: float, frame_size: Tuple[int, int]):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(path, fourcc, fps, frame_size)
        self.q: "queue.Queue[Optional[np.ndarray]]" = queue.Queue(maxsize=60)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while True:
            item = self.q.get()
            if item is None:
                break
            self.writer.write(item)

    def write(self, frame: np.ndarray) -> None:
        try:
            self.q.put_nowait(frame)
        except queue.Full:
            pass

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
            if not ret:
                time.sleep(0.01)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        with self.lock:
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


def _draw_virtual_drone(frame: np.ndarray, x_px: float, y_px: float, scale: float = 1.0) -> None:
    """Draw a dark quadrotor silhouette scaled by 3D pinhole perspective factor (D_ref / D_now)."""
    s = max(0.55, min(1.65, float(scale)))
    cx, cy = int(round(x_px)), int(round(y_px))
    body_col = (28, 30, 34)
    ax = max(8, int(round(22 * s)))
    ay = max(6, int(round(14 * s)))
    pr = max(4, int(round(11 * s)))
    bx = max(4, int(round(10 * s)))
    by = max(5, int(round(12 * s)))
    arm_th = max(2, int(round(5 * s)))
    prop_th = max(1, int(round(2 * s)))
    led_r = max(2, int(round(4 * s)))

    cv2.line(frame, (cx - ax, cy - ay), (cx + ax, cy + ay), body_col, arm_th)
    cv2.line(frame, (cx - ax, cy + ay), (cx + ax, cy - ay), body_col, arm_th)
    for dx, dy in [(-ax, -ay), (ax, -ay), (-ax, ay), (ax, ay)]:
        cv2.circle(frame, (cx + dx, cy + dy), pr, (45, 45, 50), prop_th)
    cv2.rectangle(frame, (cx - bx, cy - by), (cx + bx, cy + by), (25, 25, 28), -1)
    cv2.circle(frame, (cx, cy - max(4, int(round(10 * s)))), led_r, (0, 220, 255), -1)


def _draw_virtual_laser(frame: np.ndarray, x_px: float, y_px: float, color: str) -> None:
    cx, cy = int(round(x_px)), int(round(y_px))
    if color == "green":
        cv2.circle(frame, (cx, cy), 8, (40, 255, 40), -1)
    else:
        cv2.circle(frame, (cx, cy), 8, (40, 40, 255), -1)
    cv2.circle(frame, (cx, cy), 3, (230, 255, 255), -1)


def _synthetic_laser_target(
    t_laser: float, ref, w: int, h: int
) -> Tuple[float, float]:
    """Scripted smooth path around the black obstacle from Zone B to Zone C in synthetic dry-run."""
    bx, by = ref.zone_b_px if ref.zone_b_px else (w * 0.57, h * 0.17)
    cx, cy = ref.zone_c_px if ref.zone_c_px else (w * 0.46, h * 0.78)
    # Detour left around obstacle: B -> top-left clear of obstacle -> mid-left -> C
    pts = np.array(
        [
            [bx, by],
            [w * 0.24, h * 0.24],
            [w * 0.23, h * 0.48],
            [w * 0.26, h * 0.68],
            [cx, cy],
        ],
        dtype=np.float64,
    )
    dur = 9.0
    u = min(1.0, max(0.0, t_laser / dur)) * (len(pts) - 1)
    idx = min(len(pts) - 2, int(u))
    frac = u - idx
    pt = (1.0 - frac) * pts[idx] + frac * pts[idx + 1]
    return float(pt[0]), float(pt[1])


def main() -> None:
    parser = argparse.ArgumentParser(description="NTUEE Automatic Control Final Project Runner")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument(
        "--mode",
        default=None,
        choices=["theme1", "theme2_race", "theme2", "theme1_circle", "theme1_square"],
        help="Mission mode: 'theme1' (any closed loop) or 'theme2_race' (open S-track + laser). Legacy aliases supported.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Override config dry_run=true")
    parser.add_argument("--live", action="store_true", help="Override config dry_run=false")
    parser.add_argument("--video", default=None, help="Override video_source (e.g. 'synthetic' or .mp4 path)")
    parser.add_argument("--headless", action="store_true", help="Disable GUI window (for automated testing)")
    parser.add_argument("--max-seconds", type=float, default=0.0, help="Auto-stop after N seconds (0=no limit)")
    parser.add_argument(
        "--speed-preset",
        choices=["fast", "safe", "conservative"],
        default=None,
        help="Runtime speed preset without editing config.yaml: fast (config default), safe (ff 16/26, max 45/55), conservative (ff 10/16, max 35/40)",
    )
    parser.add_argument("--speed-scale", type=float, default=None, help="Multiply ff_x/ff_z and max_x/max_z by scale (e.g. 0.75)")
    parser.add_argument("--ff-x", type=float, default=None, help="Override vision_track.tangent_feedforward_x_rc for this run")
    parser.add_argument("--ff-z", type=float, default=None, help="Override vision_track.tangent_feedforward_z_rc for this run")
    parser.add_argument("--max-x", type=int, default=None, help="Override drone.rc_limits.max_x for this run")
    parser.add_argument("--max-z", type=int, default=None, help="Override drone.rc_limits.max_z for this run")
    parser.add_argument(
        "--auto-calibrate",
        action="store_true",
        help="Run one-click auto-calibration (HSV + px2cm + wall lighting) automatically before flight",
    )
    parser.add_argument(
        "--known-cm",
        type=float,
        default=150.0,
        help="Known physical diameter/side length (cm) for Theme 1 auto-calibration (default: 150)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.mode:
        cfg["project"]["mode"] = args.mode
    if args.dry_run:
        cfg["project"]["dry_run"] = True
    elif args.live:
        cfg["project"]["dry_run"] = False
    if args.video:
        cfg["project"]["video_source"] = args.video

    # Runtime speed overrides (in-memory only; never modifies Final/config.yaml)
    vt_cfg = cfg["vision_track"]
    rc_cfg = cfg["drone"]["rc_limits"]
    if args.speed_preset == "safe":
        vt_cfg["tangent_feedforward_rc"] = 16.0
        vt_cfg["tangent_feedforward_x_rc"] = 16.0
        vt_cfg["tangent_feedforward_z_rc"] = 20.0
        rc_cfg["max_x"] = 45
        rc_cfg["max_z"] = 48
    elif args.speed_preset == "conservative":
        vt_cfg["tangent_feedforward_rc"] = 10.0
        vt_cfg["tangent_feedforward_x_rc"] = 10.0
        vt_cfg["tangent_feedforward_z_rc"] = 14.0
        rc_cfg["max_x"] = 35
        rc_cfg["max_z"] = 38

    if args.speed_scale is not None:
        sc = max(0.30, min(1.50, float(args.speed_scale)))
        base_ff = float(vt_cfg.get("tangent_feedforward_rc", 8.0))
        base_ffx = float(vt_cfg.get("tangent_feedforward_x_rc", base_ff))
        base_ffz = float(vt_cfg.get("tangent_feedforward_z_rc", base_ff))
        vt_cfg["tangent_feedforward_rc"] = round(base_ff * sc, 2)
        vt_cfg["tangent_feedforward_x_rc"] = round(base_ffx * sc, 2)
        vt_cfg["tangent_feedforward_z_rc"] = round(base_ffz * sc, 2)
        rc_cfg["max_x"] = int(max(15, min(100, round(float(rc_cfg["max_x"]) * sc))))
        rc_cfg["max_z"] = int(max(15, min(100, round(float(rc_cfg["max_z"]) * sc))))

    if args.ff_x is not None:
        vt_cfg["tangent_feedforward_x_rc"] = float(args.ff_x)
        vt_cfg["tangent_feedforward_rc"] = float(args.ff_x)
    if args.ff_z is not None:
        vt_cfg["tangent_feedforward_z_rc"] = float(args.ff_z)
    if args.max_x is not None:
        rc_cfg["max_x"] = int(max(10, min(100, args.max_x)))
    if args.max_z is not None:
        rc_cfg["max_z"] = int(max(10, min(100, args.max_z)))

    print(
        f"[Speed] Active config: ff_x={vt_cfg.get('tangent_feedforward_x_rc', vt_cfg.get('tangent_feedforward_rc'))}, "
        f"ff_z={vt_cfg.get('tangent_feedforward_z_rc', vt_cfg.get('tangent_feedforward_rc'))}, "
        f"max_x={rc_cfg['max_x']}, max_z={rc_cfg['max_z']}"
    )

    raw_mode = str(cfg["project"]["mode"]).lower()
    mode = normalize_mode(raw_mode)
    cfg["project"]["mode"] = mode
    dry_run = bool(cfg["project"]["dry_run"])
    px2cm = float(cfg["camera"]["px2cm"])
    roi = list(cfg["camera"].get("roi", [0, 0, 0, 0]))
    flip_h = bool(cfg["camera"].get("flip_horizontal", False))
    ctrl_rate = float(cfg["drone"].get("control_rate_hz", 25.0))
    loop_dt_target = 1.0 / max(1.0, ctrl_rate)
    out_dir = Path(cfg["_meta"]["output_dir"])

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{timestamp}_{mode}{'_sim' if dry_run else '_live'}"
    run_dir = out_dir / run_name

    # 1. Initialize video source
    src = resolve_video_source(cfg)
    use_synthetic = isinstance(src, str) and src.lower().startswith("synthetic")
    synthetic_shape = src.lower() if (use_synthetic and src.lower() != "synthetic") else raw_mode
    static_photo_frame: Optional[np.ndarray] = None
    cap = None
    threaded_cam = None
    is_live_cam = False

    if not use_synthetic:
        if isinstance(src, int):
            is_live_cam = True
            cap = open_camera_capture(src, cfg, warmup_reads=3, allow_fail=dry_run)
            if not cap.isOpened():
                cap.release()
                if dry_run:
                    print(f"[Video] 找不到攝影機 #{src}，dry_run 自動切換為合成 R422 牆面場景。")
                    use_synthetic = True
                    cap = None
                else:
                    raise RuntimeError(f"無法開啟 USB 攝影機 #{src}，請檢查 camera.index 設定。")
            else:
                threaded_cam = ThreadedCamera(cap)
                time.sleep(0.4)
        elif Path(str(src)).suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
            raw_bytes = np.fromfile(str(src), dtype=np.uint8)
            img_loaded = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
            if img_loaded is None:
                raise RuntimeError(f"無法讀取照片檔案：{src}")
            # Fit inside target camera height/width while preserving aspect ratio
            max_w = int(cfg["camera"]["width"])
            max_h = int(cfg["camera"]["height"])
            ih, iw = img_loaded.shape[:2]
            scale = min(max_w / iw, max_h / ih)
            new_w = max(2, int(round(iw * scale)) & ~1)
            new_h = max(2, int(round(ih * scale)) & ~1)
            static_photo_frame = cv2.resize(img_loaded, (new_w, new_h), interpolation=cv2.INTER_AREA)
            print(f"[Video] 已載入實景照片模擬：{src} ({iw}x{ih} -> {new_w}x{new_h})")
        else:
            cap = cv2.VideoCapture(str(src))
            if not cap.isOpened():
                raise RuntimeError(f"無法開啟影片檔：{src}")

    synthetic_base_frame: Optional[np.ndarray] = None
    if use_synthetic:
        synthetic_base_frame = generate_synthetic_wall(
            synthetic_shape, int(cfg["camera"]["width"]), int(cfg["camera"]["height"])
        )

    def read_base_frame() -> Tuple[bool, Optional[np.ndarray]]:
        if synthetic_base_frame is not None:
            return True, synthetic_base_frame.copy()
        if static_photo_frame is not None:
            frm = static_photo_frame.copy()
            if flip_h:
                frm = cv2.flip(frm, 1)
            return True, frm
        if threaded_cam is not None:
            ret, frm = threaded_cam.read()
        else:
            ret, frm = cap.read()
        if not ret or frm is None:
            return False, None
        if flip_h:
            frm = cv2.flip(frm, 1)
        frm = _apply_roi(frm, roi)
        return True, frm

    # 2. Learn clean background and extract standard input path
    tracker = DroneVisionTracker(cfg)
    bg_frames = int(cfg["vision_drone"].get("bg_learn_frames", 25))
    print(f"[Init] 正在學習乾淨背景 ({bg_frames} 幀)... 請確保無人機尚未進入畫面或靜置不動")
    clean_bg = None
    learned_frames: List[np.ndarray] = []
    for _ in range(bg_frames):
        ok, frm = read_base_frame()
        if ok and frm is not None:
            tracker.learn_background_frame(frm)
            clean_bg = frm
            if len(learned_frames) < 12:
                learned_frames.append(frm.copy())
        if is_live_cam:
            time.sleep(0.03)
    if clean_bg is None:
        raise RuntimeError("無法讀取畫面來學習背景。")

    if args.auto_calibrate:
        print(f"[AutoCalib] 執行起飛前自動校正 (known={args.known_cm:.0f}cm)...")
        cal_res = run_auto_calibration(
            learned_frames if learned_frames else [clean_bg],
            cfg,
            mode=mode,
            known_cm=args.known_cm,
            compute_roi=False,
        )
        for note in cal_res.notes:
            print(f"[AutoCalib] {note}")
        if cal_res.ok:
            apply_auto_calibration_to_cfg(cfg, cal_res, write_yaml=(not dry_run))
            px2cm = float(cfg["camera"]["px2cm"])
            # Rebuild tracker with updated lighting/shadow thresholds and re-learn clean frames
            tracker = DroneVisionTracker(cfg)
            for lf in (learned_frames if learned_frames else [clean_bg]):
                tracker.learn_background_frame(lf)
            ref = cal_res.ref if cal_res.ref is not None else extract_scene_reference(clean_bg, cfg)
        else:
            ref = extract_scene_reference(clean_bg, cfg)
    else:
        ref = extract_scene_reference(clean_bg, cfg)
    for note in ref.notes:
        print(f"[Track] {note}")

    # 3. Drone driver setup (create run_dir only after drone connection succeeds!)
    driver = SimulatedTelloDriver(cfg) if dry_run else TelloUDPDriver(cfg)
    if not driver.connect():
        raise RuntimeError("無法連線至 Tello 無人機！請確認 Wi-Fi 是否連上 TELLO-xxxxxx。")

    run_dir.mkdir(parents=True, exist_ok=True)
    bg_path = run_dir / "bg.jpg"
    ok_enc, buf = cv2.imencode(".jpg", clean_bg)
    if ok_enc:
        buf.tofile(str(bg_path))

    def save_run_config() -> None:
        cfg_clean = {k: v for k, v in cfg.items() if k != "_meta"}
        cfg_out_path = run_dir / "config.yaml"
        with cfg_out_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg_clean, f, allow_unicode=True, sort_keys=False)

    save_run_config()

    state0 = driver.get_state()
    print(f"[Drone] 連線成功！電量={state0.get('bat', '--')}% (dry_run={dry_run})")
    if not dry_run and int(state0.get("bat", 100)) < int(cfg["drone"].get("min_battery_pct", 20)):
        driver.close()
        raise RuntimeError(f"電量過低 ({state0.get('bat')}%)，請更換電池後再試！")

    if isinstance(driver, SimulatedTelloDriver):
        sx_px, sy_px = ref.waypoints_px[0]
        driver.set_initial_position_cm(sx_px * px2cm, sy_px * px2cm)

    mission = MissionManager(cfg, ref, px2cm)
    laser_detector = LaserSpotDetector(cfg)

    # Interactive mouse laser pointer in dry-run Theme 2
    mouse_laser_px: List[Optional[Tuple[float, float]]] = [None]

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEMOVE or event == cv2.EVENT_LBUTTONDOWN:
            hud_scale = float(cfg["logging"].get("hud_scale", 1.0))
            fx = x / hud_scale
            fy = y / hud_scale
            if fx < clean_bg.shape[1] and fy < clean_bg.shape[0]:
                mouse_laser_px[0] = (fx, fy)

    win_name = "NTUEE Final Control HUD"
    if not args.headless:
        cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win_name, on_mouse)

    # Video writers
    raw_writer = None
    hud_writer = None
    save_raw = bool(cfg["logging"].get("save_video_raw", True))
    save_hud = bool(cfg["logging"].get("save_video_hud", True))

    if bool(cfg["drone"].get("auto_takeoff_on_start", False)) or args.headless:
        up_cm = int(cfg["drone"].get("initial_up_cm", 0))
        driver.takeoff_async(initial_up_cm=up_cm)
        if driver.is_flying:
            mission.start_mission()

    records: List[Dict[str, Any]] = []
    trail_px: List[Tuple[float, float]] = []
    t_start = time.perf_counter()
    last_t = t_start
    laser_phase_t0: Optional[float] = None
    fps_smooth = ctrl_rate

    try:
        while True:
            t_loop_start = time.perf_counter()
            dt = max(1e-3, t_loop_start - last_t)
            last_t = t_loop_start
            elapsed = t_loop_start - t_start
            fps_smooth = 0.9 * fps_smooth + 0.1 * (1.0 / dt)

            if args.max_seconds > 0 and elapsed >= args.max_seconds:
                print("[Main] 達到 max-seconds 限制，安全降落結束。")
                break

            ok, frame = read_base_frame()
            if not ok or frame is None:
                print("[Video] 影像串流結束。")
                break

            # Inject virtual drone/laser into synthetic/photo/dry-run live-camera image (skip for pre-recorded .mp4 replay)
            if isinstance(driver, SimulatedTelloDriver) and driver.is_flying and (use_synthetic or is_live_cam or static_photo_frame is not None):
                sim_x_cm, sim_y_cm = driver.step_physics()
                depth_scale = driver.get_depth_scale()
                fh_s, fw_s = frame.shape[:2]
                proj_x = (fw_s * 0.5) + (sim_x_cm / px2cm - fw_s * 0.5) * depth_scale
                proj_y = (fh_s * 0.5) + (sim_y_cm / px2cm - fh_s * 0.5) * depth_scale
                _draw_virtual_drone(frame, proj_x, proj_y, scale=depth_scale)
                if mission.phase == MissionPhase.LASER_GUIDANCE:
                    if laser_phase_t0 is None:
                        laser_phase_t0 = elapsed
                    if mouse_laser_px[0] is not None:
                        lx, ly = mouse_laser_px[0]
                    else:
                        lx, ly = _synthetic_laser_target(
                            elapsed - laser_phase_t0, ref, frame.shape[1], frame.shape[0]
                        )
                    _draw_virtual_laser(frame, lx, ly, str(cfg["vision_laser"].get("color", "red")))

            # Vision update
            if mission.phase == MissionPhase.WAIT_START:
                # Still visualize mask without firing tracking until started
                det = tracker.update(frame, dt)
            else:
                det = tracker.update(frame, dt)

            if det.found and det.centroid_px is not None and mission.phase != MissionPhase.WAIT_START:
                trail_px.append(det.centroid_px)

            laser_px = (
                laser_detector.detect(frame, det.centroid_px)
                if mission.phase == MissionPhase.LASER_GUIDANCE
                else None
            )

            # Zero-latency handoff: start mission on the exact frame async takeoff finishes
            if mission.phase == MissionPhase.WAIT_START and driver.is_flying:
                mission.start_mission()

            # Control step (pass unsmoothed clean bbox size for depth-plane hold)
            raw_wh = det.raw_wh_px if (det.found and not det.coasting) else None
            step_out = mission.step(dt, det.centroid_px, laser_px, raw_wh_px=raw_wh)
            rc = step_out["rc"]

            if driver.is_flying and mission.phase not in (MissionPhase.WAIT_START, MissionPhase.LANDED):
                driver.send_rc(*rc)

            if step_out["should_land"]:
                driver.land()

            drone_state = driver.get_state()
            hud = render_hud(
                frame,
                det,
                ref,
                step_out,
                trail_px,
                laser_px,
                drone_state,
                elapsed,
                fps_smooth,
                px2cm,
                dry_run,
                mode,
                hud_scale=float(cfg["logging"].get("hud_scale", 1.0)),
            )

            if save_raw:
                if raw_writer is None:
                    raw_writer = AsyncVideoWriter(
                        str(run_dir / "raw.mp4"), ctrl_rate, (frame.shape[1], frame.shape[0])
                    )
                raw_writer.write(frame)

            if save_hud:
                if hud_writer is None:
                    hud_writer = AsyncVideoWriter(
                        str(run_dir / "hud.mp4"), ctrl_rate, (hud.shape[1], hud.shape[0])
                    )
                hud_writer.write(hud)

            # Log data while active
            if mission.phase != MissionPhase.WAIT_START:
                dx = det.centroid_px[0] if det.centroid_px else math.nan
                dy = det.centroid_px[1] if det.centroid_px else math.nan
                tx = step_out["target_px"][0] if step_out["target_px"] else math.nan
                ty = step_out["target_px"][1] if step_out["target_px"] else math.nan
                nx = step_out["nearest_px"][0] if step_out["nearest_px"] else math.nan
                ny = step_out["nearest_px"][1] if step_out["nearest_px"] else math.nan
                records.append(
                    {
                        "time_s": elapsed,
                        "phase_id": int(mission.phase),
                        "phase": PHASE_NAMES[mission.phase],
                        "px_x": dx,
                        "px_y": dy,
                        "real_x_cm": dx * px2cm if not math.isnan(dx) else math.nan,
                        "real_y_cm": dy * px2cm if not math.isnan(dy) else math.nan,
                        "target_x_cm": tx * px2cm if not math.isnan(tx) else math.nan,
                        "target_y_cm": ty * px2cm if not math.isnan(ty) else math.nan,
                        "nearest_x_cm": nx * px2cm if not math.isnan(nx) else math.nan,
                        "nearest_y_cm": ny * px2cm if not math.isnan(ny) else math.nan,
                        "err_x_cm": step_out["err_x_cm"],
                        "err_z_cm": step_out["err_z_cm"],
                        "err_radial_cm": step_out["err_radial_cm"],
                        "rc_a": rc[0],
                        "rc_b": rc[1],
                        "rc_c": rc[2],
                        "rc_d": rc[3],
                        "bbox_w_px": det.bbox_px[2] if det.bbox_px else math.nan,
                        "bbox_h_px": det.bbox_px[3] if det.bbox_px else math.nan,
                        "depth_ref_w_px": step_out["depth_ref_w_px"] if step_out.get("depth_ref_w_px") else math.nan,
                        "sim_depth_cm": drone_state.get("depth_cm", math.nan),
                        "bat": drone_state.get("bat", 0),
                        "h_cm": drone_state.get("h", 0),
                    }
                )

            if not args.headless:
                cv2.imshow(win_name, hud)
                key = cv2.waitKey(1) & 0xFF
            else:
                key = 255

            if key == ord(" ") or key == 32:
                if mission.phase == MissionPhase.WAIT_START:
                    if not getattr(driver, "takeoff_pending", False):
                        save_run_config()
                        up_cm = int(cfg["drone"].get("initial_up_cm", 0))
                        t_start = time.perf_counter()
                        driver.takeoff_async(initial_up_cm=up_cm)
                        if driver.is_flying:
                            mission.start_mission()
                else:
                    mission.force_next_phase()
            elif (
                key in (ord("["), ord("-"), ord("_"))
                and mission.phase == MissionPhase.WAIT_START
                and not getattr(driver, "takeoff_pending", False)
            ):
                ffx, ffz, mxx, mxz = mission.set_speed_scale(mission.speed_scale - 0.10)
                save_run_config()
                print(f"[Speed] {int(round(mission.speed_scale*100))}% -> ff_x={ffx}, ff_z={ffz}, max_x={mxx}, max_z={mxz}")
            elif (
                key in (ord("]"), ord("+"), ord("="))
                and mission.phase == MissionPhase.WAIT_START
                and not getattr(driver, "takeoff_pending", False)
            ):
                ffx, ffz, mxx, mxz = mission.set_speed_scale(mission.speed_scale + 0.10)
                save_run_config()
                print(f"[Speed] {int(round(mission.speed_scale*100))}% -> ff_x={ffx}, ff_z={ffz}, max_x={mxx}, max_z={mxz}")
            elif (
                key == ord("0")
                and mission.phase == MissionPhase.WAIT_START
                and not getattr(driver, "takeoff_pending", False)
            ):
                ffx, ffz, mxx, mxz = mission.set_speed_scale(1.0)
                save_run_config()
                print(f"[Speed] Reset 100% -> ff_x={ffx}, ff_z={ffz}, max_x={mxx}, max_z={mxz}")
            elif key in (ord("c"), ord("C")) and mission.phase == MissionPhase.WAIT_START and not getattr(driver, "takeoff_pending", False):
                prev_scale = mission.speed_scale
                if prev_scale != 1.0:
                    mission.set_speed_scale(1.0)
                print(f"[AutoCalib] 執行一鍵現場自動校正 (known={args.known_cm:.0f}cm)...")
                cal_frames = [frame.copy()]
                if is_live_cam:
                    for _ in range(8):
                        ok_c, frm_c = read_base_frame()
                        if ok_c and frm_c is not None:
                            cal_frames.append(frm_c.copy())
                        time.sleep(0.02)
                cal_res = run_auto_calibration(cal_frames, cfg, mode=mode, known_cm=args.known_cm, compute_roi=False)
                for note in cal_res.notes:
                    print(f"[AutoCalib] {note}")
                if cal_res.ok:
                    apply_auto_calibration_to_cfg(cfg, cal_res, write_yaml=(not dry_run))
                    px2cm = float(cfg["camera"]["px2cm"])
                    tracker = DroneVisionTracker(cfg)
                    for cf in cal_frames:
                        tracker.learn_background_frame(cf)
                    ref = cal_res.ref if cal_res.ref is not None else extract_scene_reference(frame, cfg)
                    if isinstance(driver, SimulatedTelloDriver):
                        sx_px, sy_px = ref.waypoints_px[0]
                        driver.set_initial_position_cm(sx_px * px2cm, sy_px * px2cm)
                    mission = MissionManager(cfg, ref, px2cm)
                    if prev_scale != 1.0:
                        mission.set_speed_scale(prev_scale)
                    save_run_config()
                    print(f"[AutoCalib] 完成！px2cm={px2cm:.5f}, shadow={cfg['vision_drone']['shadow_thresh']} (已更新並準備起飛)")
                else:
                    if prev_scale != 1.0:
                        mission.set_speed_scale(prev_scale)
                    print("[AutoCalib] 警告：未偵測到完整紅線，維持原設定。")
            elif key in (ord("b"), ord("B")) and mission.phase == MissionPhase.WAIT_START:
                prev_scale = mission.speed_scale
                if prev_scale != 1.0:
                    mission.set_speed_scale(1.0)
                tracker.reset_tracking()
                tracker.learn_background_frame(frame)
                ref = extract_scene_reference(frame, cfg)
                mission = MissionManager(cfg, ref, px2cm)
                if prev_scale != 1.0:
                    mission.set_speed_scale(prev_scale)
                save_run_config()
                print("[Init] 已重新學習背景並更新路徑參考。")
            elif key in (ord("l"), ord("L")):
                driver.land()
                mission.trigger_land()
                break
            elif key in (ord("e"), ord("E")):
                driver.emergency()
                mission.trigger_land()
                break
            elif key in (ord("q"), ord("Q"), 27):
                if driver.is_flying:
                    driver.land()
                break

            if mission.phase == MissionPhase.LANDED:
                print("[Mission] 任務完成並已降落！")
                time.sleep(0.2)
                break

            # Maintain loop rate
            spent = time.perf_counter() - t_loop_start
            if spent < loop_dt_target:
                time.sleep(loop_dt_target - spent)

    except KeyboardInterrupt:
        print("\n[Main] 偵測到 Ctrl+C，執行安全降落...")
    finally:
        driver.close()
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
                "dry_run": int(dry_run),
                "px2cm": px2cm,
                "waypoints_px": ref.waypoints_px,
                "waypoints_cm": ref.waypoints_px * px2cm,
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
            for k in records[0].keys():
                if k == "phase":
                    continue
                mat_dict[k] = np.array([r[k] for r in records], dtype=np.float64)
            savemat(str(mat_path), mat_dict)
            print(f"[Log] 已儲存 MAT：{mat_path}")


if __name__ == "__main__":
    main()
