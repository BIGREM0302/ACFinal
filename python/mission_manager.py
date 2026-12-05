"""Mission state machine and lookahead path-following logic for Final Project."""

from enum import IntEnum
import math
from typing import Dict, Any, List, Optional, Tuple
import numpy as np

from pid_controller import BiquadCompensator, PIDFController, PIDFParams
from track_extractor import SceneReference, normalize_mode


class MissionPhase(IntEnum):
    WAIT_START = 0
    TAKEOFF_HOVER = 1
    TRACKING = 2
    LASER_GUIDANCE = 3
    LAND_ALIGN = 4
    LANDED = 5
    GO_TO_START = 6


PHASE_NAMES = {
    MissionPhase.WAIT_START: "WAIT_START",
    MissionPhase.TAKEOFF_HOVER: "TAKEOFF_HOVER",
    MissionPhase.GO_TO_START: "GO_TO_START",
    MissionPhase.TRACKING: "TRACKING",
    MissionPhase.LASER_GUIDANCE: "LASER_GUIDANCE",
    MissionPhase.LAND_ALIGN: "LAND_ALIGN",
    MissionPhase.LANDED: "LANDED",
}


class MissionManager:
    """Coordinates state transitions, setpoint selection, and X/Z PIDF control."""

    def __init__(self, cfg: Dict[str, Any], ref: SceneReference, px2cm: float):
        self.cfg = cfg
        self.ref = ref
        self.px2cm = float(px2cm)
        self.mode = normalize_mode(cfg["project"]["mode"])

        tcfg = cfg["vision_track"]
        self.lookahead_cm = float(tcfg.get("lookahead_cm", 6.0))
        self.search_window = int(tcfg.get("progress_search_window", 10))
        self.ff_rc = float(tcfg.get("tangent_feedforward_rc", 8.0))
        self.ff_x_rc = float(tcfg.get("tangent_feedforward_x_rc", self.ff_rc))
        self.ff_z_rc = float(tcfg.get("tangent_feedforward_z_rc", self.ff_rc))
        self.ff_lead_x_s = float(tcfg.get("ff_lead_x_s", 0.0))
        self.ff_lead_z_s = float(tcfg.get("ff_lead_z_s", 0.0))
        self.ff_lead_tau_s = float(tcfg.get("ff_lead_tau_s", 0.15))
        self.error_slowdown_cm = float(tcfg.get("error_slowdown_cm", 8.0))
        self.corner_slowdown = float(tcfg.get("corner_slowdown", 0.6))
        self.corner_lookahead_cm = float(tcfg.get("corner_lookahead_cm", 24.0))
        self.corner_brake_gain = float(tcfg.get("corner_brake_gain", 0.0))
        self.finish_brake_cm = float(tcfg.get("finish_brake_cm", 24.0))
        self.finish_tol_cm = float(tcfg.get("finish_tolerance_cm", 16.0))
        self.laps = float(tcfg.get("laps", 1.0))
        self.zone_b_reach_cm = float(tcfg.get("zone_b_reach_cm", 22.0))
        self.zone_c_reach_cm = float(tcfg.get("zone_c_reach_cm", 22.0))
        self.landing_offset_y_cm = float(tcfg.get("landing_offset_y_cm", 25.0))

        ccfg = cfg["controller"]
        self.pid_track_x = PIDFController(PIDFParams.from_dict(ccfg["track_pid"]["x"]))
        self.pid_track_z = PIDFController(PIDFParams.from_dict(ccfg["track_pid"]["z"]))
        self.pid_laser_x = PIDFController(PIDFParams.from_dict(ccfg["laser_pid"]["x"]))
        self.pid_laser_z = PIDFController(PIDFParams.from_dict(ccfg["laser_pid"]["z"]))
        self.x_damper = BiquadCompensator.from_dict(ccfg.get("x_damping_filter"))

        gcfg = ccfg.get("go_to_start", {})
        self.goto_start_enabled = bool(gcfg.get("enabled", True))
        self.goto_start_kp_scale = float(gcfg.get("kp_scale", 0.85))
        self.goto_start_tol_cm = float(gcfg.get("tolerance_cm", 12.0))
        self.goto_start_hold_s = float(gcfg.get("hold_time_s", 0.5))
        self.goto_start_max_s = float(gcfg.get("max_time_s", 8.0))

        dhcfg = ccfg.get("depth_hold", {})
        self.depth_enabled = bool(dhcfg.get("enabled", True))
        self.depth_ref_manual = float(dhcfg.get("ref_width_px", 0.0))
        self.depth_kp = float(dhcfg.get("kp", 45.0))
        self.depth_deadband = float(dhcfg.get("deadband_ratio", 0.08))
        self.depth_max_rc = float(dhcfg.get("max_rc", 10.0))
        self.depth_ema_alpha = float(dhcfg.get("width_ema_alpha", 0.12))

        lcfg = ccfg["landing_align"]
        self.align_kp_scale = float(lcfg.get("kp_scale", 0.8))
        self.align_tol_cm = float(lcfg.get("tolerance_cm", 10.0))
        self.align_hold_s = float(lcfg.get("hold_time_s", 0.8))
        self.max_align_s = float(lcfg.get("max_align_time_s", 5.0))

        dcfg = cfg["drone"]
        self.takeoff_hover_s = float(dcfg.get("takeoff_hover_s", 2.5))
        self.axis_map = dcfg["axis_mapping"]
        self.rc_limits = dcfg["rc_limits"]

        # Store startup baseline speed parameters so live HUD scaling never accumulates rounding drift
        self._base_ff_rc = self.ff_rc
        self._base_ff_x_rc = self.ff_x_rc
        self._base_ff_z_rc = self.ff_z_rc
        self._base_max_x = float(self.rc_limits["max_x"])
        self._base_max_z = float(self.rc_limits["max_z"])
        self.speed_scale = 1.0

        self.phase = MissionPhase.WAIT_START
        self.phase_elapsed_s = 0.0
        self.wp_idx = 0
        self.progress_steps = 0
        self.start_hold_accum_s = 0.0
        self.align_hold_accum_s = 0.0
        self.depth_ref_samples: List[float] = []
        self.depth_ref_w_px: Optional[float] = self.depth_ref_manual if self.depth_ref_manual > 0 else None
        self.depth_w_ema: Optional[float] = None
        self.last_laser_seen_age_s = 999.0
        self.last_laser_px: Optional[Tuple[float, float]] = None
        self.laser_lost_hover_s = float(cfg["vision_laser"].get("lost_hover_s", 0.6))
        self._ff_x_filt = 0.0
        self._ff_z_filt = 0.0
        self._ff_prev_x = 0.0
        self._ff_prev_z = 0.0
        self._ff_init = False
        self._prev_drone_x_cm: Optional[float] = None
        self._vx_est_cm_s = 0.0

        self.waypoints_px = ref.waypoints_px
        self.num_wp = len(self.waypoints_px)
        self._corner_span = 8
        self._cos_wp = self._precompute_macro_curvature(self._corner_span)

    def start_mission(self) -> None:
        if self.takeoff_hover_s <= 0.0:
            self.phase = MissionPhase.GO_TO_START if self.goto_start_enabled else MissionPhase.TRACKING
        else:
            self.phase = MissionPhase.TAKEOFF_HOVER
        self.phase_elapsed_s = 0.0
        self.wp_idx = 0
        self.progress_steps = 0
        self.start_hold_accum_s = 0.0
        self.align_hold_accum_s = 0.0
        self.depth_ref_samples = []
        self.depth_ref_w_px = self.depth_ref_manual if self.depth_ref_manual > 0 else None
        self.depth_w_ema = None
        self.pid_track_x.reset()
        self.pid_track_z.reset()
        self.pid_laser_x.reset()
        self.pid_laser_z.reset()
        self.x_damper.reset()
        self._ff_x_filt = 0.0
        self._ff_z_filt = 0.0
        self._ff_prev_x = 0.0
        self._ff_prev_z = 0.0
        self._ff_init = False
        self._prev_drone_x_cm = None
        self._vx_est_cm_s = 0.0

    def force_next_phase(self) -> None:
        """Manual operator override (e.g., Spacebar) to advance phase."""
        if self.phase == MissionPhase.TAKEOFF_HOVER:
            self._lock_depth_ref_if_ready()
            self.phase = MissionPhase.GO_TO_START if self.goto_start_enabled else MissionPhase.TRACKING
            self.phase_elapsed_s = 0.0
            self.start_hold_accum_s = 0.0
            self.wp_idx = 0
            self.progress_steps = 0
        elif self.phase == MissionPhase.GO_TO_START:
            self._lock_depth_ref_if_ready()
            self.phase = MissionPhase.TRACKING
            self.phase_elapsed_s = 0.0
            self.wp_idx = 0
            self.progress_steps = 0
            self.pid_track_x.reset()
            self.pid_track_z.reset()
        elif self.phase == MissionPhase.TRACKING:
            if self.mode == "theme2_race":
                self.phase = MissionPhase.LASER_GUIDANCE
            else:
                self.phase = MissionPhase.LAND_ALIGN
            self.phase_elapsed_s = 0.0
            self.pid_laser_x.reset()
            self.pid_laser_z.reset()
        elif self.phase == MissionPhase.LASER_GUIDANCE:
            self.phase = MissionPhase.LAND_ALIGN
            self.phase_elapsed_s = 0.0
            self.align_hold_accum_s = 0.0

    def trigger_land(self) -> None:
        self.phase = MissionPhase.LANDED
        self.phase_elapsed_s = 0.0

    def set_speed_scale(self, scale: float) -> Tuple[float, float, int, int]:
        """Scale feedforward and max RC limits relative to startup config (for pre-flight HUD tuning)."""
        self.speed_scale = round(max(0.40, min(1.30, float(scale))), 2)
        self.ff_rc = round(self._base_ff_rc * self.speed_scale, 2)
        self.ff_x_rc = round(self._base_ff_x_rc * self.speed_scale, 2)
        self.ff_z_rc = round(self._base_ff_z_rc * self.speed_scale, 2)
        new_max_x = int(max(15, min(100, round(self._base_max_x * self.speed_scale))))
        new_max_z = int(max(15, min(100, round(self._base_max_z * self.speed_scale))))
        self.rc_limits["max_x"] = new_max_x
        self.rc_limits["max_z"] = new_max_z
        # Sync back into cfg so run_dir/config.yaml records the exact effective flight settings
        self.cfg["vision_track"]["tangent_feedforward_rc"] = self.ff_rc
        self.cfg["vision_track"]["tangent_feedforward_x_rc"] = self.ff_x_rc
        self.cfg["vision_track"]["tangent_feedforward_z_rc"] = self.ff_z_rc
        self.cfg["drone"]["rc_limits"]["max_x"] = new_max_x
        self.cfg["drone"]["rc_limits"]["max_z"] = new_max_z
        return self.ff_x_rc, self.ff_z_rc, new_max_x, new_max_z

    def _update_depth_observation(self, raw_wh_px: Optional[Tuple[float, float]], collect_ref: bool) -> None:
        """Update smoothed drone bbox width and optionally collect takeoff-plane reference samples."""
        if raw_wh_px is None:
            return
        w, h = float(raw_wh_px[0]), float(raw_wh_px[1])
        # Reject abnormal/corrupted aspect ratios (e.g., transient shadow tail)
        if not (12.0 <= w <= 120.0 and h <= max(20.0, 1.35 * w)):
            return
        if self.depth_w_ema is None:
            self.depth_w_ema = w
        else:
            self.depth_w_ema = self.depth_ema_alpha * w + (1.0 - self.depth_ema_alpha) * self.depth_w_ema
        if collect_ref and self.depth_ref_w_px is None:
            self.depth_ref_samples.append(w)

    def _lock_depth_ref_if_ready(self) -> None:
        if self.depth_ref_w_px is None and len(self.depth_ref_samples) >= 5:
            self.depth_ref_w_px = float(np.median(self.depth_ref_samples))

    def _compute_depth_u_y(self) -> float:
        """Compute gentle pitch RC correction from apparent bbox width ratio (positive = move toward wall)."""
        if not self.depth_enabled or self.depth_ref_w_px is None or self.depth_w_ema is None:
            return 0.0
        err_ratio = (self.depth_w_ema - self.depth_ref_w_px) / max(1.0, self.depth_ref_w_px)
        if abs(err_ratio) <= self.depth_deadband:
            return 0.0
        eff_err = math.copysign(abs(err_ratio) - self.depth_deadband, err_ratio)
        return max(-self.depth_max_rc, min(self.depth_max_rc, self.depth_kp * eff_err))

    def _map_xz_to_rc(self, u_x: float, u_z: float, u_y: float = 0.0) -> Tuple[int, int, int, int]:
        """Map controller outputs (u_x right, u_z down, u_y forward toward wall) to Tello (a, b, c, d)."""
        max_x = float(self.rc_limits["max_x"])
        max_z = float(self.rc_limits["max_z"])
        u_x_cmd = max(-max_x, min(max_x, u_x)) * int(self.axis_map["x_sign"])
        u_z_cmd = max(-max_z, min(max_z, u_z)) * int(self.axis_map["z_sign"])
        u_y_cmd = u_y * int(self.axis_map.get("y_sign", 1))

        hold_pitch = float(self.axis_map.get("hold_pitch", 0))
        hold_yaw = int(self.axis_map.get("hold_yaw", 0))

        if self.axis_map["x_channel"] == "pitch":
            a = 0
            b = int(round(u_x_cmd))
        else:
            a = int(round(u_x_cmd))
            b = int(round(max(-30.0, min(30.0, hold_pitch + u_y_cmd))))
        c = int(round(u_z_cmd))
        d = hold_yaw
        return a, b, c, d

    def _precompute_macro_curvature(self, span: int) -> np.ndarray:
        """Precompute macro turning cosine across +-span waypoints (~20cm) to detect rounded 90deg corners."""
        n = self.num_wp
        cos_wp = np.ones(n, dtype=np.float64)
        if n < 2 * span + 1:
            return cos_wp
        for i in range(n):
            i_prev = (i - span) % n if self.ref.closed_loop else max(0, i - span)
            i_next = (i + span) % n if self.ref.closed_loop else min(n - 1, i + span)
            v_in = self.waypoints_px[i] - self.waypoints_px[i_prev]
            v_out = self.waypoints_px[i_next] - self.waypoints_px[i]
            ni, no = float(np.linalg.norm(v_in)), float(np.linalg.norm(v_out))
            if ni > 1e-6 and no > 1e-6:
                cos_wp[i] = max(0.0, min(1.0, float(np.dot(v_in, v_out) / (ni * no))))
        return cos_wp

    def _update_waypoint_progress(
        self, drone_px: Tuple[float, float]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float]:
        """Find nearest waypoint along local window and compute lookahead target, tangent, and corner metrics."""
        d_arr = np.array(drone_px, dtype=np.float64)
        n = self.num_wp
        if self.ref.closed_loop:
            cand_indices = [(self.wp_idx + offset) % n for offset in range(-2, self.search_window + 1)]
            pts = self.waypoints_px[cand_indices]
            dists = np.linalg.norm(pts - d_arr, axis=1)
            best_local = int(np.argmin(dists))
            new_idx = cand_indices[best_local]
            step_delta = (new_idx - self.wp_idx) % n
            if step_delta < n // 2:
                # Cap forward advance per tick to prevent corner teleport & derivative kick
                capped_delta = min(step_delta, 3)
                self.progress_steps += capped_delta
                self.wp_idx = (self.wp_idx + capped_delta) % n
            else:
                self.wp_idx = new_idx
        else:
            lo = max(0, self.wp_idx - 2)
            hi = min(n, self.wp_idx + self.search_window + 1)
            pts = self.waypoints_px[lo:hi]
            dists = np.linalg.norm(pts - d_arr, axis=1)
            new_idx = lo + int(np.argmin(dists))
            if new_idx >= self.wp_idx:
                capped_delta = min(new_idx - self.wp_idx, 3)
                self.progress_steps += capped_delta
                self.wp_idx += capped_delta

        # Project drone position continuously onto the adjacent polyline segments to eliminate 2.5cm staircase jumps
        def _wp(idx: int) -> np.ndarray:
            return self.waypoints_px[idx % n] if self.ref.closed_loop else self.waypoints_px[max(0, min(n - 1, idx))]

        best_proj = self.waypoints_px[self.wp_idx].copy()
        best_dist2 = float("inf")
        seg_start_idx = self.wp_idx
        seg_candidates = [self.wp_idx - 1, self.wp_idx]
        for s_idx in seg_candidates:
            if not self.ref.closed_loop and (s_idx < 0 or s_idx >= n - 1):
                continue
            p0 = _wp(s_idx)
            p1 = _wp(s_idx + 1)
            seg_v = p1 - p0
            seg_len2 = float(np.dot(seg_v, seg_v))
            t_proj = max(0.0, min(1.0, float(np.dot(d_arr - p0, seg_v) / seg_len2))) if seg_len2 > 1e-9 else 0.0
            proj = p0 + t_proj * seg_v
            d2 = float(np.dot(d_arr - proj, d_arr - proj))
            if d2 < best_dist2:
                best_dist2 = d2
                best_proj = proj
                seg_start_idx = s_idx % n if self.ref.closed_loop else s_idx

        nearest_px = best_proj

        # Scan upcoming macro corner sharpness along corner_lookahead_cm (distinguishes 90deg corners from circles)
        corner_la_px = self.corner_lookahead_cm / self.px2cm
        scan_accum = 0.0
        scan_idx = self.wp_idx
        scan_steps = 0
        cos_turn = 1.0
        min_macro_cos = 1.0
        dist_to_corner_cm = 999.0
        corner_idx = self.wp_idx
        while True:
            v_in = _wp(scan_idx) - _wp(scan_idx - 4)
            v_out = _wp(scan_idx + 4) - _wp(scan_idx)
            n_in, n_out = float(np.linalg.norm(v_in)), float(np.linalg.norm(v_out))
            if n_in > 1e-6 and n_out > 1e-6:
                c_val = max(0.0, min(1.0, float(np.dot(v_in, v_out) / (n_in * n_out))))
                if c_val < cos_turn:
                    cos_turn = c_val
            mc = float(self._cos_wp[scan_idx])
            if mc < min_macro_cos:
                min_macro_cos = mc
                dist_to_corner_cm = scan_accum * self.px2cm
                corner_idx = scan_idx
            if scan_accum >= corner_la_px or scan_steps >= n - 1:
                break
            nxt = (scan_idx + 1) % n if self.ref.closed_loop else min(n - 1, scan_idx + 1)
            if nxt == scan_idx:
                break
            scan_accum += float(np.linalg.norm(self.waypoints_px[nxt] - self.waypoints_px[scan_idx]))
            scan_idx = nxt
            scan_steps += 1

        # Sharpness = 0 for circles (macro cos ~0.96), approaches 1.0 for 90deg corners (macro cos ~0.0)
        sharpness = max(0.0, (0.75 - min_macro_cos) / 0.75)
        vert_exit = 0.0
        if sharpness > 0.2:
            v_exit = _wp(corner_idx + self._corner_span) - _wp(corner_idx)
            vn = float(np.linalg.norm(v_exit))
            if vn > 1e-6:
                ux_exit = abs(float(v_exit[0]) / vn)
                vert_exit = max(0.0, 1.0 - ux_exit * 2.0)

        # Dynamically tighten lookahead inside sharp corners so P-term doesn't pull drone into the corner wall
        eff_lookahead_cm = self.lookahead_cm * max(0.45, 1.0 - 0.55 * sharpness)
        lookahead_px = eff_lookahead_cm / self.px2cm
        rem_px = lookahead_px
        cur_pt = nearest_px
        cur_idx = seg_start_idx
        target_px = nearest_px
        steps = 0
        while steps < n:
            nxt_idx = (cur_idx + 1) % n if self.ref.closed_loop else min(n - 1, cur_idx + 1)
            nxt_pt = self.waypoints_px[nxt_idx]
            seg_len = float(np.linalg.norm(nxt_pt - cur_pt))
            if seg_len >= rem_px and seg_len > 1e-6:
                target_px = cur_pt + (rem_px / seg_len) * (nxt_pt - cur_pt)
                break
            rem_px -= seg_len
            cur_pt = nxt_pt
            target_px = nxt_pt
            if nxt_idx == cur_idx:
                break
            cur_idx = nxt_idx
            steps += 1

        # Lookahead chord tangent: rotates smoothly into corners as soon as target_px rounds the bend
        tan_vec = target_px - nearest_px
        tan_norm = float(np.linalg.norm(tan_vec))
        if tan_norm <= 1e-6:
            tan_vec = _wp(self.wp_idx + 1) - _wp(self.wp_idx - 1)
            tan_norm = float(np.linalg.norm(tan_vec))
        unit_tan = tan_vec / tan_norm if tan_norm > 1e-6 else np.zeros(2)

        return nearest_px, target_px, unit_tan, cos_turn, sharpness, vert_exit, dist_to_corner_cm

    def step(
        self,
        dt: float,
        drone_px: Optional[Tuple[float, float]],
        laser_px: Optional[Tuple[float, float]],
        raw_wh_px: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, Any]:
        """Advance state machine by dt and compute RC commands + telemetry."""
        self.phase_elapsed_s += dt
        rc = (0, 0, 0, 0)
        target_px: Optional[Tuple[float, float]] = None
        nearest_px: Optional[Tuple[float, float]] = None
        err_x_cm = 0.0
        err_z_cm = 0.0
        err_radial_cm = 0.0
        should_land = False

        if laser_px is not None:
            self.last_laser_px = laser_px
            self.last_laser_seen_age_s = 0.0
        else:
            self.last_laser_seen_age_s += dt

        if self.phase == MissionPhase.WAIT_START or self.phase == MissionPhase.LANDED:
            return {
                "phase": self.phase,
                "rc": (0, 0, 0, 0),
                "target_px": None,
                "nearest_px": None,
                "err_x_cm": 0.0,
                "err_z_cm": 0.0,
                "err_radial_cm": 0.0,
                "should_land": False,
                "depth_w_px": self.depth_w_ema,
                "depth_ref_w_px": self.depth_ref_w_px,
                "speed_scale": self.speed_scale,
                "ff_x_rc": self.ff_x_rc,
                "ff_z_rc": self.ff_z_rc,
                "max_x_rc": int(self.rc_limits["max_x"]),
                "max_z_rc": int(self.rc_limits["max_z"]),
            }

        # Track smoothed horizontal velocity (cm/s) for proactive corner braking
        if drone_px is not None:
            cur_x_cm = float(drone_px[0]) * self.px2cm
            if self._prev_drone_x_cm is not None:
                raw_vx = (cur_x_cm - self._prev_drone_x_cm) / max(float(dt), 1e-3)
                self._vx_est_cm_s = 0.65 * self._vx_est_cm_s + 0.35 * raw_vx
            self._prev_drone_x_cm = cur_x_cm

        # Collect depth reference samples immediately once airborne until locked (no wasted hover delay)
        collect_ref = self.depth_ref_w_px is None and self.phase in (
            MissionPhase.TAKEOFF_HOVER,
            MissionPhase.GO_TO_START,
            MissionPhase.TRACKING,
        )
        self._update_depth_observation(raw_wh_px, collect_ref=collect_ref)
        if self.depth_ref_w_px is None and len(self.depth_ref_samples) >= 5:
            self._lock_depth_ref_if_ready()

        # Use fall-through transitions (TAKEOFF_HOVER -> GO_TO_START -> TRACKING) for zero-frame latency
        if self.phase == MissionPhase.TAKEOFF_HOVER:
            if self.phase_elapsed_s >= self.takeoff_hover_s:
                self._lock_depth_ref_if_ready()
                self.phase_elapsed_s = 0.0
                self.wp_idx = 0
                self.progress_steps = 0
                self.start_hold_accum_s = 0.0
                self.pid_track_x.reset()
                self.pid_track_z.reset()
                if self.goto_start_enabled:
                    self.phase = MissionPhase.GO_TO_START
                else:
                    self.phase = MissionPhase.TRACKING

        if self.phase == MissionPhase.GO_TO_START:
            target_px = (float(self.waypoints_px[0, 0]), float(self.waypoints_px[0, 1]))
            nearest_px = target_px
            ready_to_track = False
            if drone_px is not None:
                err_x_cm = (target_px[0] - drone_px[0]) * self.px2cm
                err_z_cm = (target_px[1] - drone_px[1]) * self.px2cm
                err_radial_cm = float(np.hypot(err_x_cm, err_z_cm))

                if err_radial_cm <= self.goto_start_tol_cm:
                    if self.goto_start_hold_s <= 0.0:
                        ready_to_track = True
                    else:
                        self.start_hold_accum_s += dt
                else:
                    self.start_hold_accum_s = 0.0

                if not ready_to_track:
                    u_x, _ = self.pid_track_x.update(
                        err_x_cm,
                        dt,
                        float(self.rc_limits["max_x"]) * self.goto_start_kp_scale,
                        deadband_rc=float(self.rc_limits["deadband_rc"]),
                        min_effective_rc=float(self.rc_limits["min_effective_rc"]),
                    )
                    u_x = self.x_damper.step(u_x, dt)
                    u_z, _ = self.pid_track_z.update(
                        err_z_cm,
                        dt,
                        float(self.rc_limits["max_z"]) * self.goto_start_kp_scale,
                        deadband_rc=float(self.rc_limits["deadband_rc"]),
                        min_effective_rc=float(self.rc_limits["min_effective_rc"]),
                    )
                    rc = self._map_xz_to_rc(u_x, u_z, self._compute_depth_u_y())

            if (
                ready_to_track
                or (self.goto_start_hold_s > 0.0 and self.start_hold_accum_s >= self.goto_start_hold_s)
                or self.phase_elapsed_s >= self.goto_start_max_s
            ):
                self._lock_depth_ref_if_ready()
                self.phase = MissionPhase.TRACKING
                self.phase_elapsed_s = 0.0
                self.wp_idx = 0
                self.progress_steps = 0
                self.pid_track_x.reset()
                self.pid_track_z.reset()
                self.x_damper.reset()

        if self.phase == MissionPhase.TRACKING:
            if drone_px is None:
                rc = (0, 0, 0, 0)
            else:
                (
                    n_px,
                    t_px,
                    unit_tan,
                    cos_turn,
                    sharpness,
                    vert_exit,
                    dist_to_corner_cm,
                ) = self._update_waypoint_progress(drone_px)
                nearest_px = (float(n_px[0]), float(n_px[1]))
                target_px = (float(t_px[0]), float(t_px[1]))

                # Cross-track radial error to nearest ideal centerline point (for analysis!)
                err_radial_cm = float(np.linalg.norm(np.array(drone_px) - n_px) * self.px2cm)

                # Control error toward lookahead target (cm)
                err_x_cm = (target_px[0] - drone_px[0]) * self.px2cm
                err_z_cm = (target_px[1] - drone_px[1]) * self.px2cm

                # Adaptive feedforward: brake when drifting off-line, approaching 90deg corners, or entering finish
                err_scale = max(0.15, 1.0 - err_radial_cm / max(1.0, self.error_slowdown_cm))
                turn_scale = (1.0 - self.corner_slowdown) + self.corner_slowdown * cos_turn
                finish_scale = 1.0
                required_steps = int(round(self.laps * self.num_wp))
                dist_to_start_cm = float(
                    np.linalg.norm(np.array(drone_px) - self.waypoints_px[0]) * self.px2cm
                )
                if self.ref.closed_loop and self.finish_brake_cm > 0.0:
                    if self.progress_steps >= max(10, int(required_steps * 0.80)) and dist_to_start_cm < self.finish_brake_cm:
                        finish_scale = max(0.15, dist_to_start_cm / self.finish_brake_cm)

                eff_scale = err_scale * turn_scale * finish_scale
                ff_x_raw = float(unit_tan[0]) * self.ff_x_rc * eff_scale
                ff_z_raw = float(unit_tan[1]) * self.ff_z_rc * eff_scale

                # Phase-lead (inverse-inertia) feedforward: cancels X/Z plant lag on curves & brakes proactively at corners
                dt_safe = max(float(dt), 1e-3)
                if not self._ff_init:
                    self._ff_x_filt = ff_x_raw
                    self._ff_z_filt = ff_z_raw
                    self._ff_prev_x = ff_x_raw
                    self._ff_prev_z = ff_z_raw
                    self._ff_init = True
                alpha_ff = dt_safe / (max(0.02, self.ff_lead_tau_s) + dt_safe)
                self._ff_x_filt = (1.0 - alpha_ff) * self._ff_x_filt + alpha_ff * ff_x_raw
                self._ff_z_filt = (1.0 - alpha_ff) * self._ff_z_filt + alpha_ff * ff_z_raw
                dff_x = (self._ff_x_filt - self._ff_prev_x) / dt_safe
                dff_z = (self._ff_z_filt - self._ff_prev_z) / dt_safe
                self._ff_prev_x = self._ff_x_filt
                self._ff_prev_z = self._ff_z_filt

                max_x_lim = float(self.rc_limits["max_x"])
                max_z_lim = float(self.rc_limits["max_z"])
                lead_x = max(-max_x_lim * 0.55, min(max_x_lim * 0.55, self.ff_lead_x_s * dff_x))
                lead_z = max(-max_z_lim * 0.45, min(max_z_lim * 0.45, self.ff_lead_z_s * dff_z))
                ff_x = ff_x_raw + lead_x
                ff_z = ff_z_raw + lead_z

                min_eff_rc = float(self.rc_limits["min_effective_rc"])
                u_x, _ = self.pid_track_x.update(
                    err_x_cm,
                    dt,
                    float(self.rc_limits["max_x"]),
                    feedforward=ff_x,
                    deadband_rc=float(self.rc_limits["deadband_rc"]),
                    min_effective_rc=0.0 if self.x_damper.enabled else min_eff_rc,
                )
                # Proactive horizontal braking before turning into vertical edges
                if self.corner_brake_gain > 0.0 and sharpness > 0.2 and vert_exit > 0.0:
                    prox = max(0.0, 1.0 - dist_to_corner_cm / max(1.0, self.corner_lookahead_cm))
                    u_x -= self.corner_brake_gain * sharpness * vert_exit * (0.35 + 0.65 * prox) * self._vx_est_cm_s

                # Active X-axis resonance damper (cancels Lab1 underdamped sway while climbing/descending)
                u_x = self.x_damper.step(u_x, dt)
                if self.x_damper.enabled and min_eff_rc > 0.0 and 0.0 < abs(u_x) < min_eff_rc and abs(err_x_cm) > 1.0:
                    u_x = min_eff_rc if u_x > 0 else -min_eff_rc

                u_z, _ = self.pid_track_z.update(
                    err_z_cm,
                    dt,
                    float(self.rc_limits["max_z"]),
                    feedforward=ff_z,
                    deadband_rc=float(self.rc_limits["deadband_rc"]),
                    min_effective_rc=float(self.rc_limits["min_effective_rc"]),
                )
                rc = self._map_xz_to_rc(u_x, u_z, self._compute_depth_u_y())

                # Completion check
                if self.ref.closed_loop:
                    if self.progress_steps >= max(10, required_steps - 6) and dist_to_start_cm <= self.finish_tol_cm:
                        self.phase = MissionPhase.LAND_ALIGN
                        self.phase_elapsed_s = 0.0
                        self.align_hold_accum_s = 0.0
                        self.pid_track_x.integral = 0.0
                        self.pid_track_z.integral = 0.0
                else:
                    # Theme 2: reached end of track or Zone B
                    b_px = self.ref.zone_b_px if self.ref.zone_b_px is not None else tuple(self.waypoints_px[-1])
                    dist_b_cm = float(np.linalg.norm(np.array(drone_px) - np.array(b_px)) * self.px2cm)
                    if (
                        self.wp_idx >= self.num_wp - 4
                        or (self.progress_steps > self.num_wp * 0.55 and dist_b_cm <= self.zone_b_reach_cm)
                    ):
                        self.phase = MissionPhase.LASER_GUIDANCE
                        self.phase_elapsed_s = 0.0
                        self.pid_laser_x.reset()
                        self.pid_laser_z.reset()

        elif self.phase == MissionPhase.LASER_GUIDANCE:
            active_laser = (
                self.last_laser_px if self.last_laser_seen_age_s <= self.laser_lost_hover_s else None
            )
            if drone_px is None or active_laser is None:
                rc = (0, 0, 0, 0)
            else:
                target_px = active_laser
                nearest_px = active_laser
                err_x_cm = (target_px[0] - drone_px[0]) * self.px2cm
                err_z_cm = (target_px[1] - drone_px[1]) * self.px2cm
                err_radial_cm = float(np.hypot(err_x_cm, err_z_cm))

                u_x, _ = self.pid_laser_x.update(
                    err_x_cm,
                    dt,
                    float(self.rc_limits["max_x"]),
                    deadband_rc=float(self.rc_limits["deadband_rc"]),
                    min_effective_rc=float(self.rc_limits["min_effective_rc"]),
                )
                u_z, _ = self.pid_laser_z.update(
                    err_z_cm,
                    dt,
                    float(self.rc_limits["max_z"]),
                    deadband_rc=float(self.rc_limits["deadband_rc"]),
                    min_effective_rc=float(self.rc_limits["min_effective_rc"]),
                )
                rc = self._map_xz_to_rc(u_x, u_z, self._compute_depth_u_y())

            if drone_px is not None and self.ref.zone_c_px is not None:
                dist_c_cm = float(np.linalg.norm(np.array(drone_px) - np.array(self.ref.zone_c_px)) * self.px2cm)
                if dist_c_cm <= self.zone_c_reach_cm and self.phase_elapsed_s > 1.0:
                    self.phase = MissionPhase.LAND_ALIGN
                    self.phase_elapsed_s = 0.0
                    self.align_hold_accum_s = 0.0

        elif self.phase == MissionPhase.LAND_ALIGN:
            if self.mode == "theme2_race" and self.ref.zone_c_px is not None:
                target_px = (
                    float(self.ref.zone_c_px[0]),
                    float(self.ref.zone_c_px[1] + self.landing_offset_y_cm / self.px2cm),
                )
            else:
                target_px = (float(self.waypoints_px[0, 0]), float(self.waypoints_px[0, 1]))
            nearest_px = target_px

            if drone_px is not None:
                err_x_cm = (target_px[0] - drone_px[0]) * self.px2cm
                err_z_cm = (target_px[1] - drone_px[1]) * self.px2cm
                err_radial_cm = float(np.hypot(err_x_cm, err_z_cm))

                u_x, _ = self.pid_track_x.update(err_x_cm, dt, float(self.rc_limits["max_x"]) * self.align_kp_scale)
                u_x = self.x_damper.step(u_x, dt)
                u_z, _ = self.pid_track_z.update(err_z_cm, dt, float(self.rc_limits["max_z"]) * self.align_kp_scale)
                rc = self._map_xz_to_rc(u_x, u_z, self._compute_depth_u_y())

                if err_radial_cm <= self.align_tol_cm:
                    self.align_hold_accum_s += dt
                else:
                    self.align_hold_accum_s = 0.0
            else:
                self.align_hold_accum_s += dt

            if self.align_hold_accum_s >= self.align_hold_s or self.phase_elapsed_s >= self.max_align_s:
                should_land = True
                self.phase = MissionPhase.LANDED
                rc = (0, 0, 0, 0)

        return {
            "phase": self.phase,
            "rc": rc,
            "target_px": target_px,
            "nearest_px": nearest_px,
            "err_x_cm": err_x_cm,
            "err_z_cm": err_z_cm,
            "err_radial_cm": err_radial_cm,
            "should_land": should_land,
            "depth_w_px": self.depth_w_ema,
            "depth_ref_w_px": self.depth_ref_w_px,
            "speed_scale": self.speed_scale,
            "ff_x_rc": self.ff_x_rc,
            "ff_z_rc": self.ff_z_rc,
            "max_x_rc": int(self.rc_limits["max_x"]),
            "max_z_rc": int(self.rc_limits["max_z"]),
        }
