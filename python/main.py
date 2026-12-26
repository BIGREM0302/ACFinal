"""Main unified runner for NTUEE Automatic Control Final Project (Theme 1 & Theme 2)."""

import argparse
import csv
import json
import math
import os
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

import profiles
from auto_calibrate import apply_auto_calibration_to_cfg, run_auto_calibration
from config_loader import load_config, open_camera_capture, resolve_video_source
from hud_visualizer import render_hud
from experiments import StepTestMission
from mission_manager import MissionManager, MissionPhase, PHASE_NAMES
from scene import FIGURES, board_picture, make_scene
from tello_driver import SimulatedTelloDriver, TelloUDPDriver, TwinTelloDriver
from tello_twin import LaserOperator
from track_extractor import LaserSpotDetector, extract_scene_reference, generate_synthetic_wall, normalize_mode, line_problem
from vision_tracker import DroneDetection, DroneVisionTracker


class AsyncVideoWriter:
    """Non-blocking background video writer so MP4 encoding never delays the PID control loop."""

    def __init__(self, path: str, fps: float, frame_size: Tuple[int, int]):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(path, fourcc, fps, frame_size)
        self.q: "queue.Queue[Optional[np.ndarray]]" = queue.Queue(maxsize=60)
        self.broken = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while True:
            item = self.q.get()
            if item is None:
                break
            try:
                self.writer.write(item)
            except cv2.error as e:      # a broken video must never keep the flight data from being saved
                if not self.broken:
                    print(f"[Log] 影片無法寫入，飛行數據不受影響：{e}")
                self.broken = True

    def write(self, frame: np.ndarray) -> None:
        try:
            self.q.put_nowait(frame)
        except queue.Full:
            pass

    def release(self) -> None:
        try:
            self.q.put(None, timeout=3.0)
        except queue.Full:
            pass
        self.thread.join(timeout=3.0)
        self.writer.release()


class ThreadedCamera:
    """Low-latency threaded camera reader so control loop always gets the newest frame."""

    def __init__(self, cap: cv2.VideoCapture):
        self.cap = cap
        self.lock = threading.Lock()
        self.new_frame = threading.Condition(self.lock)
        self.ret = False
        self.frame: Optional[np.ndarray] = None
        self.seq = 0            # frame counter
        self.t_frame = 0.0      # de-jittered capture time (perf_counter seconds)
        self._period = 1.0 / 30.0
        self.stopped = False
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self) -> None:
        last, pace, skipped = 0.0, self._period, 0
        while not self.stopped:
            ret, frame = self.cap.read()
            now = time.perf_counter()
            if ret:
                # After a stall the first frames may have waited in a buffer: they show where the drone WAS, but would get
                # the present time and turn the speed estimate around. Leave them out until the camera has its pace again.
                gap, last = (now - last if last else self._period), now
                late = (gap > max(0.12, 3.0 * pace)) if skipped == 0 else (skipped < 3 and gap < 0.5 * pace)
                pace += 0.1 * (min(gap, 0.3) - pace)
                skipped = skipped + 1 if late else 0
                if late:
                    continue
            with self.lock:
                self.ret = ret
                if ret:
                    self.frame = frame
                    self.seq += 1
                    # USB delivery jitters by a few ms: follow it with a slow phase-locked frame clock
                    pred = self.t_frame + self._period
                    err = now - pred
                    if abs(err) > 0.4 * self._period:
                        self.t_frame = now
                    else:
                        self.t_frame = pred + 0.25 * err
                        self._period = max(0.015, min(0.070, self._period + 0.01 * err))
                    self.new_frame.notify_all()
            if not ret:
                time.sleep(0.01)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        with self.lock:
            return self.ret, None if self.frame is None else self.frame.copy()

    def wait_new(self, last_seq: int, timeout_s: float = 0.10) -> Tuple[int, float, Optional[np.ndarray]]:
        """Block until a frame newer than last_seq arrives; returns its number, capture time and image as one set."""
        with self.new_frame:
            self.new_frame.wait_for(lambda: self.seq > last_seq or self.stopped, timeout=timeout_s)
            return self.seq, self.t_frame, None if self.frame is None else self.frame.copy()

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


def _draw_virtual_tello(frame: np.ndarray, x_px: float, y_px: float, width_px: float, shadow_px: Optional[float] = None) -> None:
    """Draw a side-view Tello silhouette of the given apparent width (what the wall camera really sees)."""
    w = max(16.0, float(width_px))
    if shadow_px is not None and shadow_px < 90.0:  # soft shadow on the wall, fainter the farther the drone is from it
        xs = np.arange(max(0, int(x_px - 0.6 * w)), min(frame.shape[1], int(x_px + 0.6 * w)))
        ys = np.arange(max(0, int(y_px + 0.1 * w + shadow_px)), min(frame.shape[0], int(y_px + 0.7 * w + shadow_px)))
        if len(xs) and len(ys):
            fx = np.exp(-(((xs - x_px) / (0.42 * w)) ** 4))
            fy = np.exp(-(((ys - (y_px + 0.38 * w + shadow_px)) / (0.22 * w)) ** 4))
            dark = (0.05 + 0.12 * math.exp(-shadow_px / 12.0)) * min(1.0, (90.0 - shadow_px) / 20.0)
            roi = frame[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1]
            roi[:] = (roi * (1.0 - dark * np.outer(fy, fx)[..., None])).astype(np.uint8)
    col = (30, 32, 36)
    c = np.array([x_px, y_px], dtype=np.float64)

    def pt(dx: float, dy: float) -> Tuple[int, int]:
        q = c + np.array([dx, dy]) * w
        return int(round(q[0] * 8)), int(round(q[1] * 8))

    body = np.array([pt(-0.20, -0.03), pt(-0.10, -0.09), pt(0.10, -0.09), pt(0.20, -0.03), pt(0.17, 0.07), pt(-0.17, 0.07)])
    cv2.fillPoly(frame, [body.astype(np.int32)], col, cv2.LINE_AA, 3)
    for side in (-1.0, 1.0):
        cv2.line(frame, pt(side * 0.15, 0.0), pt(side * 0.33, 0.06), col, max(2, int(w * 0.09)), cv2.LINE_AA, 3)
        cv2.line(frame, pt(side * 0.16, -0.13), pt(side * 0.47, -0.13), col, max(2, int(w * 0.07)), cv2.LINE_AA, 3)
        cv2.line(frame, pt(side * 0.47, -0.13), pt(side * 0.33, 0.06), col, max(1, int(w * 0.04)), cv2.LINE_AA, 3)
        cv2.line(frame, pt(side * 0.30, 0.0), pt(side * 0.30, 0.15), col, max(2, int(w * 0.06)), cv2.LINE_AA, 3)


def _speed_text(mission: MissionManager, out: Tuple[float, float, int, int]) -> str:
    """Console text after a speed key was pressed."""
    if mission.predictive:
        lim = mission.pc.lim
        return f"{int(round(mission.speed_scale * 100))}% -> v={lim.vx:.0f}/{lim.vz_up:.0f}/-{lim.vz_down:.0f} cm/s"
    return (
        f"{int(round(mission.speed_scale * 100))}% -> ff={out[0]}/{out[1]}/-{mission.ff_z_down_rc}, "
        f"max={out[2]}/{out[3]}/-{mission.rc_limits.get('max_z_down', out[3])}"
    )


def _print_flight_summary(records: List[Dict[str, Any]], touchdown_s: float = math.nan) -> None:
    """One-look flight result in the console right after landing."""
    trk = [r for r in records if r["phase"] == "TRACKING" and not math.isnan(r["px_x"])]
    if len(trk) < 5:
        return
    if any(r.get("test_no", -1) >= 0 for r in records):
        print(f"[Result] 步階試飛：完成 {len({r['test_no'] for r in records if r.get('test_no', -1) >= 0})} 次步階，歷時 {records[-1]['time_s']:.0f} 秒 | 電量 {records[0]['bat']}%->{records[-1]['bat']}%")
        return
    e = np.array([r["err_radial_cm"] for r in trk], dtype=np.float64)

    def speed_x(i: int) -> float:  # horizontal speed over the last five frames
        a, b = records[max(0, i - 5)], records[i]
        return abs(b["real_x_cm"] - a["real_x_cm"]) / max(1e-3, b["time_s"] - a["time_s"])

    moving = next((r["time_s"] for i, r in enumerate(records) if speed_x(i) > 8.0), math.nan)
    whole = [r["err_radial_cm"] for r in records if moving <= r["time_s"] <= trk[-1]["time_s"] and not math.isnan(r["px_x"])]
    entry = f" (含切入段 {np.sqrt(np.mean(np.square(whole))):.2f}cm)" if whole else ""
    bat0, bat1 = records[0]["bat"], records[-1]["bat"]
    dur = max(1.0, records[-1]["time_s"] - records[0]["time_s"])
    print(
        f"[Result] 總時間(SPACE->LAND)={records[-1]['time_s']:.2f}s | 開始移動={moving:.2f}s | 循跡={trk[-1]['time_s'] - trk[0]['time_s']:.2f}s | "
        f"RMSE={np.sqrt(np.mean(e ** 2)):.2f}cm{entry} P90={np.percentile(e, 90):.1f}cm Max={e.max():.1f}cm | 電量 {bat0}%->{bat1}%"
    )
    if math.isfinite(touchdown_s):  # the firmware lands on its own after the command
        above = records[-1]["tof_cm"]  # distance to the floor or platform below ("h" can be 40 cm too low)
        above = f"，從離地約 {above:.0f}cm 開始" if 0 < above <= 400 else ""
        print(f"[Result] SPACE 到落地={records[-1]['time_s'] + touchdown_s:.1f}s (其中自動降落 {touchdown_s:.1f}s{above})")
    laser = [r for r in records if r["phase"] == "LASER_GUIDANCE"]
    if laser:
        lead = [math.hypot(r["laser_x_cm"] - r["real_x_cm"], r["laser_y_cm"] - r["real_y_cm"]) for r in laser]
        seen = [v for v in lead if not math.isnan(v)]
        ahead = f"光點平均領先飛機 {np.mean(seen):.0f}cm (30~45cm 最好；瞄準前方 50cm 時平均約 40cm)" if seen else "沒有看到光點"
        print(f"[Result] 雷射段：B->降落={records[-1]['time_s'] - laser[0]['time_s']:.2f}s | {ahead} | 看得到光點的時間 {100.0 * len(seen) / len(laser):.0f}%")
    gx, gz, dx, dz = (records[-1].get(k, math.nan) for k in ("gain_x", "gain_z", "drift_x_cm_s", "drift_z_cm_s"))
    if math.isfinite(gx) and dur > 6.0:
        print(f"[Result] 實測推力反應 (模型 = 1.00)：水平 {gx:.2f} 倍、垂直 {gz:.2f} 倍 | 固定漂移：向右 {dx:+.1f}、向下 {dz:+.1f} cm/s")
        if not (0.75 <= gx <= 1.4 and 0.8 <= gz <= 1.25 and abs(dx) <= 8.0 and abs(dz) <= 6.0):
            print("[Result] 注意：這趟的反應與平常差很多，請檢查螺旋槳、電池、離牆距離與機頭方向，再用選單 M 更新模型")
    gaps = np.array([r["wall_gap_cm"] for r in records], dtype=np.float64)
    if np.isfinite(gaps).any() and np.nanmin(gaps) < 20.0:  # the shadow on the wall came close to the drone
        touch = 100.0 * float(np.mean(gaps < 4.0))
        print(f"[Result] 牆上影子最近離機身 {np.nanmin(gaps):.0f} cm (0 = 碰到牆){f'，{touch:.0f}% 的時間貼著牆' if touch > 1.0 else ''}：下次起飛點請再離牆遠一點，機頭正對牆面")
    if bat0 - bat1 >= 3 and dur / max(1, bat0 - bat1) < 2.6:
        print("[Result] 警告：電量下降過快 (每 1% 不到 2.6 秒)，這顆電池可能老化或壓降嚴重，正式上場請換另一顆！")


def _draw_virtual_laser(frame: np.ndarray, x_px: float, y_px: float, color: str) -> None:
    cx, cy = int(round(x_px)), int(round(y_px))
    if color == "green":
        cv2.circle(frame, (cx, cy), 8, (40, 255, 40), -1)
    else:
        cv2.circle(frame, (cx, cy), 8, (40, 40, 255), -1)
    cv2.circle(frame, (cx, cy), 3, (230, 255, 255), -1)


SIM_SIZE_CONST = 4560.0  # drawn silhouette of the simulator: standard deviation [px] x distance [cm]


def _use_precise_timer() -> None:
    """Windows rounds every wait up to 15.6 ms by default; 1 ms resolution keeps the control loop on time."""
    if os.name == "nt":
        import ctypes

        ctypes.windll.winmm.timeBeginPeriod(1)


def _raise_priority() -> None:
    """Live flights go first: a virus scan or a cloud sync in the background must not slow the control loop down."""
    if os.name == "nt":
        import ctypes

        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p  # the default 32-bit int would cut the handle
        k32.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00000080)  # HIGH_PRIORITY_CLASS


def main() -> None:
    _use_precise_timer()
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
        choices=list(profiles.SPEEDS),
        default=None,
        help="Cruise speeds from profiles/speeds.yaml",
    )
    parser.add_argument("--drone", default=None, help="drone1, drone2 or auto (recognised by the Wi-Fi name); default: config.yaml")
    parser.add_argument("--view", choices=list(profiles.VIEWS), default=None,
                        help="Scoring view: board = corrected projection onto the board, camera = as seen in the camera picture")
    parser.add_argument("--lap", choices=list(profiles.LAPS), default="P1", help="Version of the lap controller, profiles/lap_versions.yaml")
    parser.add_argument("--experiment", default=None, help="Controller variant from profiles/experiments.yaml (ablation)")
    parser.add_argument("--step-test", action="store_true", help="Automatic step-response flight with several PID gains instead of the lap")
    parser.add_argument("--no-report", action="store_true", help="Do not write figures and tables after the flight")
    parser.add_argument("--speed-scale", type=float, default=None, help="Multiply cruise speeds (predictive) or ff/max RC (legacy) by scale (e.g. 0.75)")
    parser.add_argument("--controller", choices=["predictive", "legacy"], default=None, help="Override controller.path_tracker for this run")
    parser.add_argument("--vx", type=float, default=None, help="Predictive tracker: horizontal cruise speed (cm/s) for this run")
    parser.add_argument("--vup", type=float, default=None, help="Predictive tracker: climb speed (cm/s) for this run")
    parser.add_argument("--vdown", type=float, default=None, help="Predictive tracker: descent speed (cm/s) for this run")
    parser.add_argument("--sim-plant", choices=["real_tello", "lab1"], default=None, help="Dry-run plant: identified real Tello or the ideal Lab 1 model")
    parser.add_argument("--ff-x", type=float, default=None, help="Override vision_track.tangent_feedforward_x_rc for this run")
    parser.add_argument("--ff-z", type=float, default=None, help="Override vision_track.tangent_feedforward_z_up_rc for this run")
    parser.add_argument("--ff-z-down", type=float, default=None, help="Override vision_track.tangent_feedforward_z_down_rc for this run")
    parser.add_argument("--max-x", type=int, default=None, help="Override drone.rc_limits.max_x for this run")
    parser.add_argument("--max-z", type=int, default=None, help="Override drone.rc_limits.max_z_up for this run")
    parser.add_argument("--max-z-down", type=int, default=None, help="Override drone.rc_limits.max_z_down for this run")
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

    if args.controller:
        cfg["controller"]["path_tracker"] = args.controller
    if args.sim_plant:
        cfg["project"]["sim_plant"] = args.sim_plant
    predictive = str(cfg["controller"].get("path_tracker", "legacy")).lower() == "predictive"
    live = not bool(cfg["project"].get("dry_run", True))
    drone, wifi = args.drone or str(cfg["project"].get("drone", "auto")), ""
    if live or drone == "auto":
        found, wifi = profiles.drone_from_wifi() if live else (None, "")
        if found and drone not in ("auto", found):
            print(f"[Drone] 注意：目前連上的 Wi-Fi「{wifi}」是{profiles.read(profiles.FOLDER / (found + '.yaml')).get('label', found)}，改用它的設定檔。")
        drone = found or (drone if drone != "auto" else "drone1")
    drone_label = profiles.apply_drone(cfg, drone)
    view_label = profiles.apply_view(cfg, args.view or str(cfg["project"].get("scoring_view", "board")))
    profiles.load_pose(cfg)
    if args.step_test:
        cfg["project"]["experiment"] = "step_test"
    speed_label, experiment_label = "", "步階試飛" if args.step_test else "完整控制器"
    if predictive:
        args.speed_preset = args.speed_preset or str(cfg["project"].get("speed", "safe"))
        speed_label = profiles.apply_speed(cfg, args.speed_preset)
        lap_label = profiles.apply_lap(cfg, args.lap)
        if args.experiment and not args.step_test:
            experiment_label = profiles.apply_experiment(cfg, args.experiment)
        print(f"[Setup] {drone_label}（{wifi or '模擬／未辨識 Wi-Fi'}） | 評分基準：{view_label} | 控制器：{lap_label} | 速度：{speed_label} | {experiment_label}")
        for key, val in (("cruise_vx_cm_s", args.vx), ("climb_cm_s", args.vup), ("descent_cm_s", args.vdown)):
            if val is not None:
                cfg["controller"]["predictive"].update({key: max(10.0, min(75.0, float(val))), "theme2_fast": None})

    # Runtime speed overrides (in-memory only; never modifies Final/config.yaml)
    vt_cfg = cfg["vision_track"]
    rc_cfg = cfg["drone"]["rc_limits"]
    if args.speed_preset == "safe":
        vt_cfg["tangent_feedforward_rc"] = 22.0
        vt_cfg["tangent_feedforward_x_rc"] = 22.0
        vt_cfg["tangent_feedforward_z_rc"] = 36.0
        vt_cfg["tangent_feedforward_z_up_rc"] = 36.0
        vt_cfg["tangent_feedforward_z_down_rc"] = 18.0
        vt_cfg["max_descent_cm_s"] = 22.0
        vt_cfg["max_vx_cm_s"] = 42.0
        rc_cfg["max_x"] = 38
        rc_cfg["max_z"] = 50
        rc_cfg["max_z_up"] = 50
        rc_cfg["max_z_down"] = 22
    elif args.speed_preset == "conservative":
        vt_cfg["tangent_feedforward_rc"] = 17.0
        vt_cfg["tangent_feedforward_x_rc"] = 17.0
        vt_cfg["tangent_feedforward_z_rc"] = 28.0
        vt_cfg["tangent_feedforward_z_up_rc"] = 28.0
        vt_cfg["tangent_feedforward_z_down_rc"] = 16.0
        vt_cfg["max_descent_cm_s"] = 18.0
        vt_cfg["max_vx_cm_s"] = 34.0
        rc_cfg["max_x"] = 32
        rc_cfg["max_z"] = 42
        rc_cfg["max_z_up"] = 42
        rc_cfg["max_z_down"] = 20

    if args.speed_scale is not None:
        sc = max(0.30, min(1.50, float(args.speed_scale)))
        base_ff = float(vt_cfg.get("tangent_feedforward_rc", 8.0))
        base_ffx = float(vt_cfg.get("tangent_feedforward_x_rc", base_ff))
        base_ffz = float(vt_cfg.get("tangent_feedforward_z_rc", base_ff))
        base_ffzu = float(vt_cfg.get("tangent_feedforward_z_up_rc", base_ffz))
        base_ffzd = float(vt_cfg.get("tangent_feedforward_z_down_rc", base_ffz))
        vt_cfg["tangent_feedforward_rc"] = round(base_ff * sc, 2)
        vt_cfg["tangent_feedforward_x_rc"] = round(base_ffx * sc, 2)
        vt_cfg["tangent_feedforward_z_rc"] = round(base_ffz * sc, 2)
        vt_cfg["tangent_feedforward_z_up_rc"] = round(base_ffzu * sc, 2)
        vt_cfg["tangent_feedforward_z_down_rc"] = round(min(max(21.0, base_ffzd), base_ffzd * sc), 2)
        base_mx = float(rc_cfg["max_x"])
        base_mz = float(rc_cfg["max_z"])
        base_mzu = float(rc_cfg.get("max_z_up", base_mz))
        base_mzd = float(rc_cfg.get("max_z_down", base_mz))
        rc_cfg["max_x"] = int(max(15, min(100, round(base_mx * sc))))
        rc_cfg["max_z"] = int(max(15, min(100, round(base_mz * sc))))
        rc_cfg["max_z_up"] = int(max(15, min(100, round(base_mzu * sc))))
        rc_cfg["max_z_down"] = int(max(12, min(max(25, int(round(base_mzd))), round(base_mzd * sc))))

    if args.ff_x is not None:
        vt_cfg["tangent_feedforward_x_rc"] = float(args.ff_x)
        vt_cfg["tangent_feedforward_rc"] = float(args.ff_x)
    if args.ff_z is not None:
        vt_cfg["tangent_feedforward_z_rc"] = float(args.ff_z)
        vt_cfg["tangent_feedforward_z_up_rc"] = float(args.ff_z)
    if args.ff_z_down is not None:
        vt_cfg["tangent_feedforward_z_down_rc"] = float(args.ff_z_down)
    if args.max_x is not None:
        rc_cfg["max_x"] = int(max(10, min(100, args.max_x)))
    if args.max_z is not None:
        rc_cfg["max_z"] = int(max(10, min(100, args.max_z)))
        rc_cfg["max_z_up"] = int(max(10, min(100, args.max_z)))
    if args.max_z_down is not None:
        rc_cfg["max_z_down"] = int(max(10, min(100, args.max_z_down)))

    if predictive:
        pv = cfg["controller"]["predictive"]
        if args.speed_scale is not None:
            for key in ("cruise_vx_cm_s", "climb_cm_s", "descent_cm_s", "accel_tangent_cm_s2"):
                pv[key] = round(float(pv[key]) * sc, 1)
            pv["accel_corner_cm_s2"] = round(float(pv["accel_corner_cm_s2"]) * sc * sc, 1)
        print(
            f"[Speed] Predictive tracker: vx={pv['cruise_vx_cm_s']}, up={pv['climb_cm_s']}, down={pv['descent_cm_s']} cm/s, "
            f"guard={float(pv['descent_cm_s']) + float(pv.get('guard_margin_cm_s', 8.0)):.0f} cm/s"
        )
    else:
        print(
            f"[Speed] Active config: ff_x={vt_cfg.get('tangent_feedforward_x_rc', vt_cfg.get('tangent_feedforward_rc'))}, "
            f"ff_z_up={vt_cfg.get('tangent_feedforward_z_up_rc', vt_cfg.get('tangent_feedforward_z_rc'))}, "
            f"ff_z_down={vt_cfg.get('tangent_feedforward_z_down_rc', vt_cfg.get('tangent_feedforward_z_rc'))}, "
            f"max_x={rc_cfg['max_x']}, max_z_up={rc_cfg.get('max_z_up', rc_cfg['max_z'])}, "
            f"max_z_down={rc_cfg.get('max_z_down', rc_cfg['max_z'])}"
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
    kind = "step" if args.step_test else (args.speed_preset or "custom") + (f"_{args.experiment}" if args.experiment and args.experiment != "full" else "") + ("" if args.lap == "P1" else f"_{args.lap}")
    run_name = f"{timestamp}_{drone}_{cfg['project']['scoring_view']}_{kind}{'_sim' if dry_run else '_live'}"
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
            if (new_w, new_h) != (max_w, max_h):  # a cut-out, not a whole camera picture: nothing to crop
                roi = [0, 0, 0, 0]
                cfg["camera"]["roi"] = roi
        else:
            cap = cv2.VideoCapture(str(src))
            if not cap.isOpened():
                raise RuntimeError(f"無法開啟影片檔：{src}")

    synthetic_base_frame: Optional[np.ndarray] = None
    if use_synthetic:
        shape = {"synthetic": "circle", "theme1": "circle", "theme1_circle": "circle", "theme1_square": "square", "synthetic_custom": "pentagon"}.get(
            synthetic_shape, synthetic_shape.replace("synthetic_", ""))
        if normalize_mode(raw_mode) == "theme1" and shape in FIGURES:
            synthetic_base_frame = board_picture(shape, int(cfg["camera"]["width"]), int(cfg["camera"]["height"]))
        else:
            synthetic_base_frame = generate_synthetic_wall(synthetic_shape, int(cfg["camera"]["width"]), int(cfg["camera"]["height"]))
        roi = [0, 0, 0, 0]
        cfg["camera"]["roi"] = roi

    def read_base_frame(cam_frame: Optional[np.ndarray] = None) -> Tuple[bool, Optional[np.ndarray]]:
        if synthetic_base_frame is not None:
            return True, synthetic_base_frame.copy()
        if static_photo_frame is not None:
            frm = static_photo_frame.copy()
            if flip_h:
                frm = cv2.flip(frm, 1)
            return True, _apply_roi(frm, roi)
        if cam_frame is not None:
            ret, frm = True, cam_frame
        elif threaded_cam is not None:
            ret, frm = threaded_cam.read()
        else:
            ret, frm = cap.read()
        if not ret or frm is None:
            return False, None
        if flip_h:
            frm = cv2.flip(frm, 1)
        frm = _apply_roi(frm, roi)
        return True, frm

    whole_photo = static_photo_frame is not None and static_photo_frame.shape[:2] == (int(cfg["camera"]["height"]), int(cfg["camera"]["width"]))
    # Never fly a line that was not seen completely: somebody who stands in front of it would spoil the calibration
    saved_roi0, t_wait, told = list(roi), time.perf_counter(), False
    while True:
        if args.auto_calibrate and mode == "theme1" and (is_live_cam or whole_photo):
            # Picture area, red and light level from the whole picture first: nothing else has to be done after moving the camera
            saved_roi, roi = roi, [0, 0, 0, 0]
            whole = []
            for _ in range(12 if is_live_cam else 1):
                ok, frm = read_base_frame()
                if ok and frm is not None:
                    whole.append(frm.copy())
                if is_live_cam:
                    time.sleep(0.04)
            cal_res = run_auto_calibration(whole, cfg, mode=mode, known_cm=args.known_cm, compute_roi=True) if whole else None
            if cal_res is not None and cal_res.ok:
                apply_auto_calibration_to_cfg(cfg, cal_res, write_yaml=(not dry_run))
                px2cm, roi = float(cfg["camera"]["px2cm"]), list(cfg["camera"]["roi"])
                print(f"[AutoCalib] 畫面範圍 {roi}")
            else:
                roi = saved_roi
                print("[AutoCalib] 警告：整張畫面中找不到完整的紅色封閉線，沿用上次的畫面範圍")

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
        problem = None if mode != "theme1" else "covered" if not ref.found else line_problem(clean_bg, cfg, ref.waypoints_px)
        if problem is None or not is_live_cam:
            break
        if time.perf_counter() - t_wait > 90.0:
            raise RuntimeError("看不到完整的紅線：請確認沒有人擋住、整個圖形都在畫面內，再重新執行。")
        if not told:
            told = True
            print("[AutoCalib] >>> 紅線被擋住或畫面還在變動，請離開畫面，會自動重新校正 ...")
        roi = list(saved_roi0)
        cfg["camera"]["roi"] = roi
        time.sleep(0.4)
    for note in ref.notes:
        print(f"[Track] {note}")

    def build_scene(frames: List[np.ndarray]) -> Any:
        """Common coordinates of figure and drone; prints where the drone has to stand."""
        sc = make_scene(cfg, ref, frames)
        if sc.geometric:
            for n in sc.cam.notes:
                print(f"[Board] {n}")
            side = "右" if sc.launch_x >= 0 else "左"
            print(f"[Board] >>> 起飛點：圖形中線往{side} {abs(sc.launch_x):.0f} cm、機身中心離板 {sc.gap_ref:.0f} cm、機頭朝板（畫面上的紫色圈） <<<")
        return sc

    scene_frames = learned_frames if learned_frames else [clean_bg]
    scene = build_scene(scene_frames)
    if scene.geometric and is_live_cam:
        profiles.save_pose(scene.cam)
    if dry_run and scene.geometric:
        cfg["drone"]["size_const"] = scene.gap.k0 = SIM_SIZE_CONST
        scene.span.scale = 1.028

    # 3. Drone driver setup (check connection AND battery BEFORE creating run_dir!)
    if dry_run:
        sim_lab1 = str(cfg["project"].get("sim_plant", "real_tello")).lower() == "lab1"
        driver = SimulatedTelloDriver(cfg) if sim_lab1 else TwinTelloDriver(cfg)
        print(f"[Sim] 模擬受控體：{'Lab 1 理想模型' if sim_lab1 else '實飛鑑別之真實 Tello 模型'}")
    else:
        _raise_priority()
        driver = TelloUDPDriver(cfg)
    if not driver.connect():
        raise RuntimeError("無法連線至 Tello 無人機！請確認 Wi-Fi 是否連上 TELLO-xxxxxx（且未被 Windows 自動切走）。")

    state0 = driver.get_state()
    bat0 = int(state0.get("bat", 100))
    print(f"[Drone] 連線成功！電量={bat0}% (dry_run={dry_run})")
    if not dry_run and bat0 < int(cfg["drone"].get("min_battery_pct", 20)):
        driver.close()
        raise RuntimeError(f"電量過低 ({bat0}%)，請更換電池後再試！(若剛飛完可能為過熱或壓降)")
    if not dry_run and bat0 <= 32:
        print(f"[Drone] 警告：目前電量僅 {bat0}%！建議更換滿電電池，避免飛行後半段壓降觸發低電量下降！")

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

    def place_simulated_drone(frame_h: int) -> None:
        if not isinstance(driver, SimulatedTelloDriver):
            return
        if scene.geometric and isinstance(driver, TwinTelloDriver):
            driver.set_board_scene(scene.launch_x, scene.cam)
        else:
            driver.set_initial_position_cm(*(ref.waypoints_px[0] * px2cm))
            driver.set_scene(ref.waypoints_px * px2cm, frame_h * px2cm)

    place_simulated_drone(clean_bg.shape[0])

    def new_mission() -> MissionManager:
        return (StepTestMission if args.step_test else MissionManager)(cfg, scene.ref, scene.px2cm)

    if not (use_synthetic or is_live_cam or static_photo_frame is not None):  # replay of a recording: play it to the end
        cfg["controller"]["failsafe"] = {"blind_land_s": 0.0, "no_response_land_s": 0.0}
    mission = new_mission()
    laser_detector = LaserSpotDetector(cfg)
    laser_detector.learn(learned_frames if learned_frames else [clean_bg])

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

    setup_text = f"{profiles.read(profiles.FOLDER / (drone + '.yaml')).get('name', drone)} | view: {scene.view.upper()} | {kind}"

    # Video writers
    raw_writer = None
    hud_writer = None
    save_raw = bool(cfg["logging"].get("save_video_raw", True))
    save_hud = bool(cfg["logging"].get("save_video_hud", True))

    if bool(cfg["drone"].get("auto_takeoff_on_start", False)) or args.headless:
        up_cm = int(cfg["drone"].get("initial_up_cm", 0))
        scene.begin_takeoff()
        driver.takeoff_async(initial_up_cm=up_cm)

    records: List[Dict[str, Any]] = []
    takeoff_records: List[Dict[str, Any]] = []   # from SPACE until the drone obeys: part of the response in the report
    trail_px: List[Tuple[float, float]] = []
    t_start = time.perf_counter()
    last_t = t_start
    laser_person: Optional[LaserOperator] = None  # dry-run only: simulated person with the laser pointer
    fps_smooth = ctrl_rate
    cam_seq = 0
    det: Optional[DroneDetection] = None
    vision_dt = 0.0  # time since the tracker has seen its last frame
    land_thread: Optional[threading.Thread] = None
    last_tof_id: Any = None   # telemetry packet used last
    notice: Tuple[str, float] = ("", 0.0)     # message in the picture and the time until which it is shown
    asked_takeoff = False
    last_hud: Optional[np.ndarray] = None     # stays in the window with the result after the landing
    keep_window = False

    def takeoff_problem(picture: np.ndarray) -> Optional[str]:
        """Last look before the take-off: the calibrated line must lie on the line of the live picture."""
        if not (is_live_cam and mode == "theme1"):
            return None
        why = line_problem(picture, cfg, ref.waypoints_px)
        if why is None:
            return None
        print("[Check] 不起飛：" + ("紅線被擋住，請離開畫面後再按一次空白鍵。" if why == "covered"
                                 else "校正的線和畫面上的紅線不一致（相機動過？）。把飛機拿開，按 C 重新校正。"))
        return "LINE COVERED: LEAVE THE PICTURE, PRESS SPACE AGAIN" if why == "covered" else "LINE MOVED: TAKE THE DRONE AWAY, PRESS C"

    try:
        while True:
            fresh_frame = True
            cam_frame: Optional[np.ndarray] = None
            if threaded_cam is not None:
                # Frame-synchronous loop: wake up on every new camera frame and use its capture time
                seq_now, t_cap, cam_frame = threaded_cam.wait_new(cam_seq)
                fresh_frame = seq_now > cam_seq
                cam_seq = seq_now
                t_loop_start = t_cap if fresh_frame else time.perf_counter()
            else:
                t_loop_start = time.perf_counter()
            dt = max(1e-3, t_loop_start - last_t)
            last_t = max(last_t, t_loop_start)
            elapsed = t_loop_start - t_start
            fps_smooth = 0.9 * fps_smooth + 0.1 * (1.0 / dt)

            if args.max_seconds > 0 and elapsed >= args.max_seconds:
                print("[Main] 達到 max-seconds 限制，安全降落結束。")
                break

            ok, frame = read_base_frame(cam_frame)
            if not ok or frame is None:
                print("[Video] 影像串流結束。")
                break

            # Inject virtual drone/laser into synthetic/photo/dry-run live-camera image (skip for pre-recorded .mp4 replay)
            sim_visible = driver.is_flying or getattr(driver, "takeoff_pending", False)
            if isinstance(driver, SimulatedTelloDriver) and sim_visible and (use_synthetic or is_live_cam or static_photo_frame is not None):
                sim_x_cm, sim_y_cm = driver.step_physics()
                depth_scale = driver.get_depth_scale()
                fh_s, fw_s = frame.shape[:2]
                proj_x = (fw_s * 0.5) + (sim_x_cm / px2cm - fw_s * 0.5) * depth_scale
                proj_y = (fh_s * 0.5) + (sim_y_cm / px2cm - fh_s * 0.5) * depth_scale
                if isinstance(driver, TwinTelloDriver) and scene.geometric:
                    away = scene.cam.distance - driver.gap_cm()
                    q = scene.cam.to_picture([(sim_x_cm, sim_y_cm)], away)[0]
                    _draw_virtual_tello(frame, float(q[0]), float(q[1]), scene.cam.focal_px * 17.5 / away, None)
                elif isinstance(driver, TwinTelloDriver):
                    shadow_cm = driver.shadow_offset_cm()
                    _draw_virtual_tello(frame, sim_x_cm / px2cm, sim_y_cm / px2cm, driver.apparent_width_cm() / px2cm,
                                        None if shadow_cm is None else shadow_cm / px2cm)
                else:
                    _draw_virtual_drone(frame, proj_x, proj_y, scale=depth_scale)
                if mission.phase == MissionPhase.LASER_GUIDANCE:
                    if laser_person is None:
                        cm = lambda q: None if q is None else tuple(float(v) * px2cm for v in q)
                        b_px = ref.zone_b_px or tuple(ref.waypoints_px[-1])
                        c_px = ref.zone_c_px or (b_px[0], b_px[1] + 150.0 / px2cm)
                        laser_person = LaserOperator(cm(b_px), cm(c_px), cm(ref.obstacle_bbox), np.random.default_rng())
                        mouse_laser_px[0] = None  # only a mouse that moves from now on takes over
                        print("[Sim] 雷射段開始：在 HUD 視窗移動滑鼠就能當雷射筆練習，不動滑鼠則由程式模擬操作者")
                    spot_px = mouse_laser_px[0]
                    if spot_px is None:
                        spot = laser_person.spot(elapsed, (sim_x_cm, sim_y_cm))
                        spot_px = None if spot is None else (spot[0] / px2cm, spot[1] / px2cm)
                    if spot_px is not None:
                        _draw_virtual_laser(frame, spot_px[0], spot_px[1], str(cfg["vision_laser"].get("color", "red")))

            # Vision update (at the hand-over after take-off lock on the drone near START, not on a person or a bag)
            handover = mission.phase == MissionPhase.WAIT_START and driver.is_flying
            if handover:
                tracker.expect_at(scene.launch_px)
            vision_dt += dt
            if fresh_frame or handover or det is None:  # a picture seen before would make the drone look like it stands still
                det = tracker.update(frame, vision_dt)
                vision_dt = 0.0

            if det.found and det.centroid_px is not None and mission.phase != MissionPhase.WAIT_START:
                trail_px.append(det.centroid_px)

            laser_px = (
                laser_detector.detect(frame, det.centroid_px)
                if mission.phase == MissionPhase.LASER_GUIDANCE
                else None
            )

            # Distance from the board: size in the picture + range finder of the drone
            drone_state = driver.get_state()
            tof_id = drone_state.get("packet_id")
            tof = float(drone_state.get("tof", 0) or 0) if tof_id != last_tof_id or tof_id is None else None
            last_tof_id = tof_id
            if handover:
                scene.lock()
            if fresh_frame:
                flying = driver.is_flying or getattr(driver, "takeoff_pending", False)
                scene.observe(frame, det.raw_px, tof if tof and tof > 0 else None, dt, flying)

            # Zero-latency handoff: start mission on the exact frame async takeoff finishes
            if handover:
                mission.start_mission()

            # Control step (pass unsmoothed clean bbox size for depth-plane hold)
            raw_wh = det.raw_wh_px if (det.found and not det.coasting) else None
            step_out = mission.step(
                dt,
                scene.to_mission(det.centroid_px),
                laser_px,
                raw_wh_px=raw_wh if fresh_frame else None,
                t_now=t_loop_start,
                raw_px=scene.to_mission(det.raw_px) if fresh_frame else None,
                wall_gap_px=det.wall_gap_px if fresh_frame else None,
                gap_cm=scene.gap_cm,
                gap_rate_cm_s=scene.gap_rate,
                gap_loop=scene.loop,
            )
            target_mu, nearest_mu = step_out["target_px"], step_out["nearest_px"]  # control coordinates; the display needs pixels
            step_out["target_px"], step_out["nearest_px"] = scene.to_picture(target_mu), scene.to_picture(nearest_mu)
            step_out["wall_gap_cm"] = None if scene.geometric else mission.wall_gap_cm
            if asked_takeoff and getattr(driver, "_takeoff_ok", None) is False and not getattr(driver, "takeoff_pending", False):
                asked_takeoff = False
                reply = getattr(driver, "takeoff_reply", None) or "no answer"
                notice = (f"TAKE-OFF REFUSED ({reply}): PRESS SPACE AGAIN", time.perf_counter() + 30.0)
                print(f"[Check] 飛機沒有起飛（回應：{reply}）。再按一次空白鍵；若又失敗，請重插電池、等飛機降溫再試。")
            if time.perf_counter() < notice[1]:
                drone_state["notice"] = notice[0]
            rc = step_out["rc"]

            send_ms = math.nan
            if driver.is_flying and mission.phase not in (MissionPhase.WAIT_START, MissionPhase.LANDED):
                driver.send_rc(*rc)
                t_sent = time.perf_counter()
                mission.mark_sent(t_sent)
                scene.sent(rc)
                send_ms = (t_sent - t_loop_start) * 1e3

            if step_out["should_land"]:
                # Land in the background so that display and emergency key stay alive until touchdown
                land_thread = threading.Thread(target=driver.land, daemon=True)
                land_thread.start()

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
                history=records,
                scene=scene,
                setup=setup_text,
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
            taking_off = mission.phase == MissionPhase.WAIT_START and bool(getattr(driver, "takeoff_pending", False))
            if mission.phase != MissionPhase.WAIT_START or taking_off:
                nan2, ku = (math.nan, math.nan), scene.px2cm
                dx, dy = det.centroid_px or nan2
                cx_cm, cy_cm = (v * ku for v in (scene.to_mission(det.centroid_px) or nan2))
                rx_cm, ry_cm = (v * ku for v in (scene.to_mission(det.raw_px) or nan2))
                tx, ty = (v * ku for v in (target_mu or nan2))
                nx, ny = (v * ku for v in (nearest_mu or nan2))
                dbg = step_out.get("dbg", {})
                (takeoff_records if taking_off else records).append(
                    {
                        "time_s": elapsed,
                        "phase_id": int(mission.phase),
                        "phase": "TAKEOFF" if taking_off else PHASE_NAMES[mission.phase],
                        "px_x": dx,
                        "px_y": dy,
                        "real_x_cm": cx_cm,
                        "real_y_cm": cy_cm,
                        "target_x_cm": tx,
                        "target_y_cm": ty,
                        "nearest_x_cm": nx,
                        "nearest_y_cm": ny,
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
                        # Diagnostics (appended so that older analysis scripts keep working)
                        "raw_x_cm": rx_cm,
                        "raw_y_cm": ry_cm,
                        "raw_w_px": raw_wh[0] if raw_wh else math.nan,
                        "est_vx_cm_s": step_out.get("est_vx_cm_s", math.nan),
                        "est_vz_cm_s": step_out.get("est_vz_cm_s", math.nan),
                        "slip_cm_s": step_out.get("slip_cm_s", math.nan),
                        "ff_x_cm_s": dbg.get("x_ff", math.nan),
                        "fb_x_cm_s": dbg.get("x_fb", math.nan),
                        "ff_z_cm_s": dbg.get("z_ff", math.nan),
                        "fb_z_cm_s": dbg.get("z_fb", math.nan),
                        "send_ms": send_ms,
                        "loop_ms": (time.perf_counter() - t_loop_start) * 1e3,
                        "fresh_frame": int(fresh_frame),
                        "tof_cm": drone_state.get("tof", math.nan),
                        "baro_m": drone_state.get("baro", math.nan),
                        "tello_vgx": drone_state.get("vgx", math.nan),
                        "tello_vgy": drone_state.get("vgy", math.nan),
                        "tello_vgz": drone_state.get("vgz", math.nan),
                        "tello_agx": drone_state.get("agx", math.nan),
                        "tello_agy": drone_state.get("agy", math.nan),
                        "tello_agz": drone_state.get("agz", math.nan),
                        "tello_pitch": drone_state.get("pitch", math.nan),
                        "tello_roll": drone_state.get("roll", math.nan),
                        "tello_yaw": drone_state.get("yaw", math.nan),
                        "tello_temp": drone_state.get("temph", math.nan),
                        "takeoff_ok_s": drone_state.get("takeoff_ok_s", math.nan),
                        "gain_x": step_out.get("dbg", {}).get("x_gain", math.nan),
                        "gain_z": step_out.get("dbg", {}).get("z_gain", math.nan),
                        "drift_x_cm_s": step_out.get("dbg", {}).get("x_drift", math.nan),
                        "drift_z_cm_s": step_out.get("dbg", {}).get("z_drift", math.nan),
                        "wall_gap_cm": math.nan if mission.wall_gap_cm is None else mission.wall_gap_cm,
                        "laser_x_cm": laser_px[0] * px2cm if laser_px else math.nan,
                        "laser_y_cm": laser_px[1] * px2cm if laser_px else math.nan,
                        # Both scoring views, distance from the board and every part of the control law (for the report)
                        **scene.record(det.raw_px),
                        "gap_i_cm_s": step_out.get("gap_i_cm_s", math.nan),
                        "guard": step_out.get("guard", 0),
                        "stage": {"launch": 1, "merge": 2, "track": 3}.get(step_out.get("stage"), 0),
                        "lap": dbg.get("lap", math.nan),
                        "test_no": step_out.get("test_no", -1),
                        **{f"{ax}_{q}": dbg.get(f"{ax}_{q}", math.nan) for ax in "xz"
                           for q in ("e", "ref", "vref", "est", "vest", "pred", "p", "i", "d", "dist", "ff", "fb")},
                    }
                )

            if not args.headless:
                cv2.imshow(win_name, hud)
                key = cv2.waitKey(1) & 0xFF
            else:
                key = 255

            if key == ord(" ") or key == 32:
                if mission.phase == MissionPhase.WAIT_START:
                    why = None if getattr(driver, "takeoff_pending", False) else takeoff_problem(frame)
                    if why is not None:
                        notice = (why, time.perf_counter() + 8.0)
                    elif not getattr(driver, "takeoff_pending", False):
                        notice, asked_takeoff = ("", 0.0), True
                        takeoff_records.clear()   # of an earlier attempt that the drone refused
                        save_run_config()
                        up_cm = int(cfg["drone"].get("initial_up_cm", 0))
                        t_start = time.perf_counter()
                        tracker.note_static()
                        scene.begin_takeoff()
                        driver.takeoff_async(initial_up_cm=up_cm)
            elif (
                key in (ord("["), ord("-"), ord("_"))
                and mission.phase == MissionPhase.WAIT_START
                and not getattr(driver, "takeoff_pending", False)
            ):
                out = mission.set_speed_scale(mission.speed_scale - 0.10)
                save_run_config()
                print(f"[Speed] {_speed_text(mission, out)}")
            elif (
                key in (ord("]"), ord("+"), ord("="))
                and mission.phase == MissionPhase.WAIT_START
                and not getattr(driver, "takeoff_pending", False)
            ):
                out = mission.set_speed_scale(mission.speed_scale + 0.10)
                save_run_config()
                print(f"[Speed] {_speed_text(mission, out)}")
            elif (
                key == ord("0")
                and mission.phase == MissionPhase.WAIT_START
                and not getattr(driver, "takeoff_pending", False)
            ):
                out = mission.set_speed_scale(1.0)
                save_run_config()
                print(f"[Speed] Reset {_speed_text(mission, out)}")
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
                    laser_detector.learn(cal_frames)
                    ref = cal_res.ref if cal_res.ref is not None else extract_scene_reference(frame, cfg)
                    scene_frames = cal_frames
                    scene = build_scene(scene_frames)
                    if scene.geometric and not dry_run:
                        profiles.save_pose(scene.cam)
                    place_simulated_drone(frame.shape[0])
                    mission = new_mission()
                    if prev_scale != 1.0:
                        mission.set_speed_scale(prev_scale)
                    save_run_config()
                    print(f"[AutoCalib] 完成！px2cm={px2cm:.5f}, shadow={cfg['vision_drone']['shadow_thresh']} (已更新並準備起飛)")
                else:
                    if prev_scale != 1.0:
                        mission.set_speed_scale(prev_scale)
                    notice = ("LINE NOT FOUND: CLEAR THE PICTURE, PRESS C AGAIN", time.perf_counter() + 8.0)
                    print("[AutoCalib] 警告：未偵測到完整紅線，維持原設定。")
            elif key in (ord("b"), ord("B")) and mission.phase == MissionPhase.WAIT_START:
                prev_scale = mission.speed_scale
                if prev_scale != 1.0:
                    mission.set_speed_scale(1.0)
                new_ref = extract_scene_reference(frame, cfg)
                if not new_ref.found:
                    notice = ("LINE COVERED: LEAVE THE PICTURE, PRESS B AGAIN", time.perf_counter() + 8.0)
                    continue
                tracker.reset_tracking()
                tracker.learn_background_frame(frame)
                laser_detector.learn([frame])
                ref = new_ref
                scene = build_scene([frame])
                place_simulated_drone(frame.shape[0])
                mission = new_mission()
                if prev_scale != 1.0:
                    mission.set_speed_scale(prev_scale)
                save_run_config()
                print("[Init] 已重新學習背景並更新路徑參考。")
            elif key in (ord("e"), ord("E")):
                driver.emergency()
                mission.trigger_land()
                break
            elif key in (ord("l"), ord("L"), ord("q"), ord("Q"), 27):
                airborne = driver.is_flying or getattr(driver, "takeoff_pending", False)
                if land_thread is None and (airborne or key in (ord("l"), ord("L"))):
                    land_thread = threading.Thread(target=driver.land, daemon=True)
                    land_thread.start()
                if not airborne:
                    if land_thread is not None:
                        land_thread.join(timeout=2.0)
                    break
                mission.trigger_land()  # keep display and emergency key alive until touchdown

            if mission.phase == MissionPhase.LANDED:
                t_land = time.perf_counter()
                while land_thread is not None and land_thread.is_alive() and time.perf_counter() - t_land < getattr(driver, "LAND_TIMEOUT_S", 10.5) + 2.0:
                    if threaded_cam is not None:
                        cam_seq, _, cam_frame = threaded_cam.wait_new(cam_seq)
                    ok, frame = read_base_frame(cam_frame)
                    if not ok or frame is None:
                        break
                    det = tracker.update(frame, loop_dt_target)
                    hud = render_hud(
                        frame, det, ref, step_out, trail_px, None, driver.get_state(), elapsed, fps_smooth, px2cm,
                        dry_run, mode, hud_scale=float(cfg["logging"].get("hud_scale", 1.0)), history=records, scene=scene, setup=setup_text,
                    )
                    if hud_writer is not None:
                        hud_writer.write(hud)
                    if args.headless:
                        continue
                    cv2.imshow(win_name, hud)
                    if (cv2.waitKey(1) & 0xFF) in (ord("e"), ord("E")):
                        driver.emergency()
                        break
                if not dry_run and not getattr(driver, "landed", True):
                    print("[Mission] >>> 無法確認飛機已落地！請看著飛機，螺旋槳停了才靠近。")
                last_hud = hud
                print("[Mission] 已手動降落。" if not step_out["should_land"]
                      else "[Mission] 任務未完成，已自動降落。" if step_out.get("failsafe") else "[Mission] 任務完成並已降落！")
                time.sleep(0.2)
                break

            # Maintain loop rate (a live camera already paces the loop frame by frame)
            spent = time.perf_counter() - t_loop_start
            if threaded_cam is None and spent < loop_dt_target:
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
        keep_window = not args.headless and last_hud is not None and bool(records) and scene.geometric and not args.step_test
        if not args.headless and not keep_window:
            cv2.destroyAllWindows()

    # Save telemetry logs (.csv & .mat for MATLAB analysis) + final effective config.yaml
    if mission.predictive:
        cfg["controller"]["predictive"]["speed_scale_used"] = mission.speed_scale
    touchdown_s = float(getattr(driver, "touchdown_s", math.nan))
    if math.isfinite(touchdown_s):
        cfg["drone"]["touchdown_s"] = round(touchdown_s, 2)
    save_run_config()
    if getattr(driver, "events", None):  # commands and answers, and the descent after "land": to find out why something went wrong
        lines = ["time_s,event"] + [f"{t - t_start:.3f},{e.replace(',', ';')}" for t, e in driver.events]
        (run_dir / "events.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        if driver.land_log:
            lines = ["since_land_s,h_cm,tof_cm"] + [",".join(str(v) for v in q) for q in driver.land_log]
            (run_dir / "landing.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if records and scene.geometric:
        finished = bool(step_out["should_land"]) and not step_out.get("failsafe")
        rows = takeoff_records + records
        info = {
            "run": run_dir.name, "kind": "step" if args.step_test else "lap", "dry_run": dry_run, "finished": finished,
            "drone": cfg["project"].get("drone"), "drone_label": drone_label, "wifi": wifi, "view": scene.view, "view_label": view_label,
            "speed": cfg["project"].get("speed"), "speed_label": speed_label, "speed_scale": mission.speed_scale, "lap_version": args.lap,
            "experiment": cfg["project"].get("experiment", "full"), "experiment_label": experiment_label,
            "figure": scene.cam.shape, "figure_label": {"circle": "圓形", "square": "方形"}.get(scene.cam.shape, "多邊形"),
            "battery_start": rows[0]["bat"], "battery_end": rows[-1]["bat"], "touchdown_s": round(touchdown_s, 2) if math.isfinite(touchdown_s) else None,
            "awake_s": None if mission.pc.t_awake is None else round(mission.pc.t_awake - t_start, 3), "camera": scene.cam.to_dict(),
            "launch": {v: scene.launch_x if v == scene.view else scene.launch_on_line(v) for v in ("board", "camera")}, "launch_floor_cm": scene.launch_x,
            "line_cm": np.round(scene.line, 3).tolist(), "white_cm": np.round(scene.white, 2).tolist(), "models": {a: dict(vars(mission.models[a])) for a in "xz"}, "gains": mission.loop_gains,
            "step_test": cfg.get("step_test"), "landed": getattr(driver, "landed", None), "flown_again_cm": mission.pc.extra_cm,
            "takeoff_reply": getattr(driver, "takeoff_reply", None),
        }
        (run_dir / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    if records:
        _print_flight_summary(records, touchdown_s)
        records = takeoff_records + records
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
            gains = cfg["controller"]["predictive"] if mission.predictive else cfg["controller"]["track_pid"]
            mat_dict = {
                "mode": mode,
                "dry_run": int(dry_run),
                "px2cm": px2cm,
                "waypoints_px": ref.waypoints_px,
                "waypoints_cm": ref.waypoints_px * px2cm,
                "closed_loop": int(ref.closed_loop),
                "path_tracker": "predictive" if mission.predictive else "legacy",
                "bg_image_path": str(bg_path),
                "kp_x": float(gains["x"]["kp"]),
                "ki_x": float(gains["x"]["ki"]),
                "kd_x": float(gains["x"]["kd"]),
                "tf_x": float(gains["x"].get("tf", 0.0)),
                "kp_z": float(gains["z"]["kp"]),
                "ki_z": float(gains["z"]["ki"]),
                "kd_z": float(gains["z"]["kd"]),
                "tf_z": float(gains["z"].get("tf", 0.0)),
            }
            for k in records[0].keys():
                if k == "phase":
                    continue
                mat_dict[k] = np.array([r[k] for r in records], dtype=np.float64)
            savemat(str(mat_path), mat_dict)
            print(f"[Log] 已儲存 MAT：{mat_path}")
        if keep_window:  # all data are on the disk already
            try:
                import result_screen

                result_screen.after_flight(win_name, last_hud, run_dir, records, info, last_hud.shape[1] - clean_bg.shape[1], scene)
            except Exception as exc:  # noqa: BLE001
                print(f"[Result] 成績畫面顯示失敗（飛行數據已存好，選單仍會顯示成績）：{exc}")
            cv2.destroyAllWindows()
            print("[Report] 產生報告圖，約 5 秒…")
        if scene.geometric and not args.no_report:  # all data are on the disk already
            try:
                import flight_report

                flight_report.make(run_dir)
                if not dry_run:
                    flight_report.summary()
            except Exception as exc:  # noqa: BLE001
                print(f"[Report] 報告產生失敗（飛行數據已存好，可稍後用選單重做）：{exc}")


if __name__ == "__main__":
    main()
