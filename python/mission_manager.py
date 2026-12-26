"""Mission state machine and lookahead path-following logic for Final Project."""

from enum import IntEnum
import math
from typing import Dict, Any, List, Optional, Tuple
import numpy as np

from path_controller import AxisModel, PredictivePathController, design_gains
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


class GapController:
    """Holds the distance between drone and board with the pitch axis: PI velocity demand + inverse of the static response.

    Both drones drift toward the board by 6 cm/s all the time (measured on 2026-12-25, 12 flights). A plain P controller
    ends up 30 cm too close to the board; the integrator starts with the known drift and learns the rest.
    """

    def __init__(self, cfg: Dict[str, Any]):
        g = cfg["controller"].get("gap_hold", {})
        m = cfg.get("tello_model", {}).get("y", {})
        self.enabled = bool(g.get("enabled", False))
        self.ref = float(g.get("ref_cm", 65.0))
        self.kp, self.ki, self.kd = float(g.get("kp", 0.7)), float(g.get("ki", 0.12)), float(g.get("kd", 0.25))
        self.v_max = float(g.get("max_speed_cm_s", 16.0))
        self.out, self.into = float(g.get("max_rc_away", 30.0)), float(g.get("max_rc_toward", 14.0))
        self.slew = float(g.get("slew_rc_s", 60.0))
        self.gain, self.dz = float(m.get("gain", 1.2)), float(m.get("deadzone_rc", 3.7))
        self.drift = float(m.get("drift_cm_s", 6.0))   # steady drift toward the board [cm/s]
        push = g.get("push_per_speed") or {}           # flying right or up pushes toward the board, left or down away from it
        self.push = float(push.get("right", 0.0)), float(push.get("up", 0.0))
        self.near, self.v_near = float(g.get("near_cm", 0.0)), float(g.get("max_speed_near_cm_s", self.v_max))
        self.reset()

    def reset(self) -> None:
        self.i, self.u = self.drift, 0.0

    def step(self, gap: float, rate: float, dt: float, right: float = 0.0, up: float = 0.0) -> float:
        """Pitch RC, + = toward the board. right, up = present speed along the board [cm/s]."""
        e = self.ref - gap                              # + = too close
        v_away = self.v_near if gap < self.near else self.v_max
        v = max(-self.v_max, min(v_away, self.kp * e - self.kd * rate))
        self.i = max(-6.0, min(22.0, self.i + self.ki * max(-25.0, min(25.0, e)) * dt))
        w = v + self.i + max(-8.0, min(8.0, self.push[0] * right + self.push[1] * up))  # demanded speed away from the board
        u = -(w / self.gain + self.dz * math.tanh(w / 2.5))
        u = max(-self.out, min(self.into, u))
        self.u += max(-self.slew * dt, min(self.slew * dt, u - self.u))
        return self.u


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
        self.ff_z_up_rc = float(tcfg.get("tangent_feedforward_z_up_rc", self.ff_z_rc))
        self.ff_z_down_rc = float(tcfg.get("tangent_feedforward_z_down_rc", self.ff_z_rc))
        self.ff_lead_x_s = float(tcfg.get("ff_lead_x_s", 0.0))
        self.ff_lead_z_s = float(tcfg.get("ff_lead_z_s", 0.0))
        self.ff_lead_tau_s = float(tcfg.get("ff_lead_tau_s", 0.15))
        self.error_slowdown_cm = float(tcfg.get("error_slowdown_cm", 24.0))
        self.error_slowdown_floor = float(tcfg.get("error_slowdown_floor", 0.55))
        self.corner_slowdown = float(tcfg.get("corner_slowdown", 0.6))
        self.corner_lookahead_cm = float(tcfg.get("corner_lookahead_cm", 24.0))
        self.corner_brake_gain = float(tcfg.get("corner_brake_gain", 0.0))
        # Closed-loop velocity governors (eliminate uncontrolled descent VRS drop AND top-left overshoot!)
        self.max_descent_cm_s = float(tcfg.get("max_descent_cm_s", 26.0))
        self.descent_brake_gain = float(tcfg.get("descent_brake_gain", 2.8))
        self.emergency_up_rc = int(tcfg.get("emergency_up_rc", 85))
        self.max_vx_cm_s = float(tcfg.get("max_vx_cm_s", 54.0))
        self.vx_brake_gain = float(tcfg.get("vx_brake_gain", 0.55))
        self.launch_boost_rc_x = float(tcfg.get("launch_boost_rc_x", 24.0))
        self.launch_boost_window_s = float(tcfg.get("launch_boost_window_s", 1.2))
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
        self.depth_ref_n = max(3, int(dhcfg.get("ref_samples", 20)))
        wgcfg = ccfg.get("wall_guard", {})
        self.wall_guard_enabled = bool(wgcfg.get("enabled", True))
        self.wall_min_gap_cm = float(wgcfg.get("min_gap_cm", 24.0))
        self.wall_kp = float(wgcfg.get("kp", 0.9))
        self.wall_lead_s = float(wgcfg.get("lead_s", 0.8))
        self.wall_max_rc = float(wgcfg.get("max_rc", 16.0))
        self.wall_max_push_cm = float(wgcfg.get("max_retreat_cm", 90.0))
        self.gap_ctl = GapController(cfg)  # distance from the board with integral action (used when the gap is measured)
        self.gap_cm: Optional[float] = None
        self.gap_rate_cm_s = 0.0
        self.gap_loop: Any = None
        roll = cfg.get("tello_model", {}).get("x", {})  # pitch answers like roll
        self.wall_gain, self.wall_deadzone_rc = float(roll.get("gain", 1.85)), float(roll.get("deadzone_rc", 3.7))

        fcfg = ccfg.get("failsafe", {})  # never fly blind: land on the spot instead
        self.blind_land_s = float(fcfg.get("blind_land_s", 5.0))
        self.no_response_land_s = float(fcfg.get("no_response_land_s", 1.5))

        lcfg = ccfg["landing_align"]
        self.align_kp_scale = float(lcfg.get("kp_scale", 0.8))
        self.align_tol_cm = float(lcfg.get("tolerance_cm", 10.0))
        self.align_hold_s = float(lcfg.get("hold_time_s", 0.8))
        self.max_align_s = float(lcfg.get("max_align_time_s", 5.0))
        # Theme 2 lands on a narrow platform (predictive tracker): sideways error, sideways speed and time allowed for it
        self.platform_tol_x_cm = float(lcfg.get("platform_tolerance_x_cm", 5.0))
        self.platform_speed_cm_s = float(lcfg.get("platform_max_speed_cm_s", 8.0))
        self.platform_max_align_s = float(lcfg.get("platform_max_align_time_s", 4.0))

        dcfg = cfg["drone"]
        self.takeoff_hover_s = float(dcfg.get("takeoff_hover_s", 2.5))
        self.axis_map = dcfg["axis_mapping"]
        self.rc_limits = dcfg["rc_limits"]

        # Store startup baseline speed parameters so live HUD scaling never accumulates rounding drift
        self._base_ff_rc = self.ff_rc
        self._base_ff_x_rc = self.ff_x_rc
        self._base_ff_z_rc = self.ff_z_rc
        self._base_ff_z_up_rc = self.ff_z_up_rc
        self._base_ff_z_down_rc = self.ff_z_down_rc
        self._base_max_x = float(self.rc_limits["max_x"])
        self._base_max_z = float(self.rc_limits["max_z"])
        self._base_max_z_up = float(self.rc_limits.get("max_z_up", self.rc_limits["max_z"]))
        self._base_max_z_down = float(self.rc_limits.get("max_z_down", self.rc_limits["max_z"]))
        self._base_max_vx = self.max_vx_cm_s
        self._base_max_descent = self.max_descent_cm_s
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
        self._reset_wall_guard()
        self.last_laser_seen_age_s = 999.0
        self.last_laser_px: Optional[Tuple[float, float]] = None
        self._laser_hold_cm: Optional[Tuple[float, float]] = None  # predictive tracker: place to hold while no spot is seen
        self.laser_lost_hover_s = float(cfg["vision_laser"].get("lost_hover_s", 0.6))
        self._ff_x_filt = 0.0
        self._ff_z_filt = 0.0
        self._ff_prev_x = 0.0
        self._ff_prev_z = 0.0
        self._ff_init = False
        self._prev_drone_x_cm: Optional[float] = None
        self._prev_drone_y_cm: Optional[float] = None
        self._vx_est_cm_s = 0.0
        self._vz_est_cm_s = 0.0  # image Y-down cm/s (>0 = descending DOWN, <0 = climbing UP)
        self._tracking_entry_snapped = False
        self._last_rc_a = 0

        self.waypoints_px = ref.waypoints_px
        self.num_wp = len(self.waypoints_px)
        self._corner_span = 8
        self._cos_wp = self._precompute_macro_curvature(self._corner_span)

        # Predictive tracker (identified Tello model); "legacy" keeps the 2026-12-22 lookahead-PIDF law untouched
        self.pc: Optional[PredictivePathController] = None
        self._clock_s = 0.0
        self._merge_s = 0.0
        self._unseen_s = 0.0
        self.guard_events = 0
        if str(ccfg.get("path_tracker", "legacy")).lower() == "predictive":
            self._init_predictive(cfg)

    # ------------------------------------------------------------------------------------------------------------------
    # Predictive tracker
    # ------------------------------------------------------------------------------------------------------------------
    @property
    def predictive(self) -> bool:
        return self.pc is not None

    def _init_predictive(self, cfg: Dict[str, Any]) -> None:
        pcfg = dict(cfg["controller"]["predictive"])
        if not self.ref.closed_loop:  # race speeds of Theme 2, unless a slower preset or own speeds were chosen
            pcfg.update(pcfg.get("theme2_fast") or {})
        model = cfg["tello_model"]
        mx, mz = AxisModel.from_dict(model["x"]), AxisModel.from_dict(model["z"])
        if bool(cfg["project"].get("dry_run", False)) and str(cfg["project"].get("sim_plant", "real_tello")) == "lab1":
            # Lab 1 simulator plant: use its own transfer functions and pole-placement gains
            lab = cfg["lab1_lab3_reference"]
            k = float(lab.get("sim_rc_to_vel_cm_s", 1.4))
            gx, gz = lab["Gx_den"], lab["Gz_den"]
            wx, wz = math.sqrt(float(gx[2])), math.sqrt(float(gz[2]))
            mx = AxisModel(k, 0.0, wx, float(gx[1]) / (2 * wx), 0.03, 0.0, 2.0, 0.8)
            mz = AxisModel(k, 0.0, wz, float(gz[1]) / (2 * wz), 0.03, 0.0, 2.0, 0.8)
            for key, m, bw in (("x", mx, 1.3), ("z", mz, 1.8)):
                g = design_gains(m, bw, 0.2)
                pcfg[key] = {"kp": g.kp, "ki": g.ki, "kd": g.kd, "ka": g.ka}
        lim = pcfg.get("rc_limits", {})
        self.rc_limits = dict(self.rc_limits)
        for key in ("max_x", "max_z_up", "max_z_down"):
            if key in lim:
                self.rc_limits[key] = int(lim[key])
        self.rc_limits["max_z"] = self.rc_limits["max_z_up"]
        view = float(cfg["project"].get("view_gain", 1.0))  # cm on the board per cm of flight, as seen by the camera
        design = pcfg.get("design_gain")
        for key, m in (("x", mx), ("z", mz)):
            m.gain *= view
            if design:  # kp, ki, kd belong to these plant gains: keep the loop gain when the plant model changes
                k = float(design[key]) / m.gain
                pcfg[key] = {n: (float(v) * k if n in ("kp", "ki", "kd", "ka") else v) for n, v in pcfg[key].items()}
        self.loop_gains = {key: dict(pcfg[key]) for key in ("x", "z")}
        self.models = {"x": mx, "z": mz}
        self.pc = PredictivePathController(self.waypoints_px * self.px2cm, self.ref.closed_loop, mx, mz, pcfg)
        self._guard_margin_cm_s = float(pcfg.get("guard_margin_cm_s", 8.0))
        self.emergency_up_rc = max(self.emergency_up_rc, int(pcfg.get("emergency_up_rc", 100)))
        self.max_descent_cm_s = self.pc.lim.vz_down + self._guard_margin_cm_s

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
        self._reset_wall_guard()
        self.gap_ctl.reset()
        self._synced = False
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
        self._prev_drone_y_cm = None
        self._vx_est_cm_s = 0.0
        self._vz_est_cm_s = 0.0
        self._tracking_entry_snapped = False
        self._last_rc_a = 0
        self._merge_s = 0.0
        self._unseen_s = 0.0
        self.guard_events = 0
        if self.pc is not None:
            self.pc.reset()
            if self.phase == MissionPhase.TRACKING:
                self.phase = MissionPhase.GO_TO_START  # launch and merge are always part of the entry phase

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
        if self.pc is not None:
            self.pc.set_speed_scale(self.speed_scale)
            self.max_descent_cm_s = self.pc.lim.vz_down + self._guard_margin_cm_s
            return self.pc.lim.vx, self.pc.lim.vz_up, int(self.rc_limits["max_x"]), int(self.rc_limits["max_z_up"])
        self.ff_rc = round(self._base_ff_rc * self.speed_scale, 2)
        self.ff_x_rc = round(self._base_ff_x_rc * self.speed_scale, 2)
        self.ff_z_rc = round(self._base_ff_z_rc * self.speed_scale, 2)
        self.ff_z_up_rc = round(self._base_ff_z_up_rc * self.speed_scale, 2)
        # Hard-cap downward descent feedforward & RC limit to avoid Tello vortex-ring freefall (<= -28 cliff)
        down_cap_ff = max(23.0, self._base_ff_z_down_rc)
        self.ff_z_down_rc = round(min(down_cap_ff, self._base_ff_z_down_rc * self.speed_scale), 2)
        new_max_x = int(max(15, min(100, round(self._base_max_x * self.speed_scale))))
        new_max_z = int(max(15, min(100, round(self._base_max_z * self.speed_scale))))
        new_max_z_up = int(max(15, min(100, round(self._base_max_z_up * self.speed_scale))))
        down_cap_rc = max(26, int(round(self._base_max_z_down)))
        new_max_z_down = int(max(14, min(down_cap_rc, round(self._base_max_z_down * self.speed_scale))))
        self.max_vx_cm_s = round(max(25.0, min(68.0, self._base_max_vx * self.speed_scale)), 1)
        self.max_descent_cm_s = round(max(15.0, min(28.0, self._base_max_descent * self.speed_scale)), 1)
        self.rc_limits["max_x"] = new_max_x
        self.rc_limits["max_z"] = new_max_z
        self.rc_limits["max_z_up"] = new_max_z_up
        self.rc_limits["max_z_down"] = new_max_z_down
        # Sync back into cfg so run_dir/config.yaml records the exact effective flight settings
        self.cfg["vision_track"]["tangent_feedforward_rc"] = self.ff_rc
        self.cfg["vision_track"]["tangent_feedforward_x_rc"] = self.ff_x_rc
        self.cfg["vision_track"]["tangent_feedforward_z_rc"] = self.ff_z_rc
        self.cfg["vision_track"]["tangent_feedforward_z_up_rc"] = self.ff_z_up_rc
        self.cfg["vision_track"]["tangent_feedforward_z_down_rc"] = self.ff_z_down_rc
        self.cfg["vision_track"]["max_vx_cm_s"] = self.max_vx_cm_s
        self.cfg["vision_track"]["max_descent_cm_s"] = self.max_descent_cm_s
        self.cfg["drone"]["rc_limits"]["max_x"] = new_max_x
        self.cfg["drone"]["rc_limits"]["max_z"] = new_max_z
        self.cfg["drone"]["rc_limits"]["max_z_up"] = new_max_z_up
        self.cfg["drone"]["rc_limits"]["max_z_down"] = new_max_z_down
        return self.ff_x_rc, self.ff_z_up_rc, new_max_x, new_max_z_up

    def _update_depth_observation(self, raw_wh_px: Optional[Tuple[float, float]], collect_ref: bool) -> None:
        """Update smoothed drone bbox width and lock takeoff-plane reference using physical Tello size guard."""
        if raw_wh_px is None:
            return
        w, h = float(raw_wh_px[0]), float(raw_wh_px[1])
        # Physical Tello width is ~17.5 cm (props included); reject noise fragments (e.g. 16px) & merged shadows
        expected_w = 17.5 / max(0.10, self.px2cm)
        w_min = max(22.0, expected_w * 0.62)
        w_max = min(140.0, expected_w * 2.20)
        if not (w_min <= w <= w_max and h <= max(20.0, 1.35 * w)):
            return
        if self.depth_w_ema is None:
            self.depth_w_ema = w
        else:
            self.depth_w_ema = self.depth_ema_alpha * w + (1.0 - self.depth_ema_alpha) * self.depth_w_ema
        if collect_ref and self.depth_ref_w_px is None:
            self.depth_ref_samples.append(w)

    def _lock_depth_ref_if_ready(self) -> None:
        if self.depth_ref_w_px is None and len(self.depth_ref_samples) >= self.depth_ref_n:
            self.depth_ref_w_px = float(np.median(self.depth_ref_samples))

    def _reset_wall_guard(self) -> None:
        self.wall_gap_cm: Optional[float] = None      # drone to its own shadow on the wall [cm], None = no shadow in range
        self.wall_closest_cm: Optional[float] = None  # smallest gap of this flight
        self.wall_push_cm = 0.0                       # commanded retreat of this flight [cm]
        self._wall_w0: Optional[float] = None
        self._wall_rate = self._wall_age_s = self._dt = 0.0

    def _update_wall_gap(self, gap_px: Optional[float], measured: bool, dt: float) -> None:
        """Remember the last shadow measurement for a short while and estimate how fast the wall comes closer."""
        self._wall_age_s = 0.0 if measured else self._wall_age_s + dt
        if not measured:
            if self._wall_age_s > 0.4:
                self.wall_gap_cm, self._wall_rate = None, 0.0
            return
        if gap_px is None:
            self.wall_gap_cm, self._wall_rate = None, 0.0
            return
        gap = float(gap_px) * self.px2cm
        if self.wall_gap_cm is not None:
            rate = max(-40.0, min(40.0, (gap - self.wall_gap_cm) / max(dt, 1e-3)))
            self._wall_rate += min(1.0, dt / 0.4) * (rate - self._wall_rate)
        self.wall_gap_cm = gap
        self.wall_closest_cm = gap if self.wall_closest_cm is None else min(self.wall_closest_cm, gap)

    def _compute_depth_u_y(self) -> float:
        """Pitch RC (positive = toward the wall): keep the take-off plane, but never let the drone reach the wall."""
        if self.gap_loop is not None:
            pc = self.pc
            if pc is None or not pc.awake:
                return self.gap_loop.control(self._dt, 0.0, 0.0)
            t1, at = min(pc.th + self.gap_loop.delay + 0.5 * self.gap_loop.lag, pc.ref.t_end), pc.ref.at
            low = lambda t: at(t, pc.ref.dr, 0) > 15.0 and -at(t, pc.ref.r, 1) < 85.0     # to the right, close to the floor
            return self.gap_loop.control(self._dt, pc.vel[0], float(at(t1, pc.ref.dr, 0)), low(t1) and not low(max(0.0, t1 - 0.9)))
        if self.gap_ctl.enabled and self.gap_cm is not None:
            v = self.pc.vel if self.pc is not None and self.pc.awake else (0.0, 0.0)  # y points down
            return self.gap_ctl.step(self.gap_cm, self.gap_rate_cm_s, self._dt, v[0], -v[1])
        u_y = self._depth_hold_rc()
        if not self.wall_guard_enabled or self.wall_gap_cm is None:
            return u_y
        if self.wall_push_cm > self.wall_max_push_cm and (self.depth_w_ema or 0.0) > 1.12 * (self._wall_w0 or 1e9):
            return u_y  # retreated a lot and really nearer to the camera, but the shadow stayed: it is not a wall shadow
        u_y = min(u_y, 0.0)  # a visible shadow means that the wall is near, whatever the apparent width says
        short = self.wall_min_gap_cm - self.wall_gap_cm - self.wall_lead_s * min(0.0, self._wall_rate)
        if short > 0.0:
            self._wall_w0 = self._wall_w0 or self.depth_w_ema  # apparent width when the retreat began
            u_y = min(u_y, max(-self.wall_max_rc, -(self.wall_deadzone_rc + self.wall_kp * short)))
            self.wall_push_cm += self.wall_gain * max(0.0, -u_y - self.wall_deadzone_rc) * self._dt
        return u_y

    def _depth_hold_rc(self) -> float:
        """Compute gentle pitch RC correction from apparent bbox width ratio (positive = move toward wall)."""
        if not self.depth_enabled or self.depth_ref_w_px is None or self.depth_w_ema is None:
            return 0.0
        err_ratio = (self.depth_w_ema - self.depth_ref_w_px) / max(1.0, self.depth_ref_w_px)
        if abs(err_ratio) <= self.depth_deadband:
            return 0.0
        eff_err = math.copysign(abs(err_ratio) - self.depth_deadband, err_ratio)
        return max(-self.depth_max_rc, min(self.depth_max_rc, self.depth_kp * eff_err))

    def _z_output_bounds(self, scale: float = 1.0) -> Tuple[float, float]:
        """Return (min_u_z, max_u_z) in image-Y-down coordinates matching asymmetric up/down throttle limits."""
        max_up = float(self.rc_limits.get("max_z_up", self.rc_limits["max_z"])) * scale
        max_dn = float(self.rc_limits.get("max_z_down", self.rc_limits["max_z"])) * scale
        if int(self.axis_map["z_sign"]) < 0:
            return -max_up, max_dn
        return -max_dn, max_up

    def _apply_fall_arrest_guard(
        self, u_z: float, err_z_cm: float, slip_cm_s: float = 0.0, ref_down_cm_s: float = 0.0, slip_lead_cm_s: float = 0.0
    ) -> Tuple[float, bool]:
        """Closed-loop vertical velocity governor & VRS fall-arrest brake.

        Directly monitors measured downward speed (self._vz_est_cm_s > 0 in image Y-down coords)
        because lookahead err_z stays constant along vertical descents, blinding standard PID Kd.

        The predictive tracker additionally supplies
          slip_cm_s     : descent speed that the RC commands in flight do not explain (thrust loss / estimator slip),
          ref_down_cm_s : descent speed currently requested by the reference trajectory,
          slip_lead_cm_s: expected growth of the slip until the reaction takes effect.
        A slip is recognised within ~0.1 s regardless of the cruise descent speed. All default to 0 (legacy behaviour).
        Returns (protected_u_z, emergency_active).
        """
        z_sign = int(self.axis_map["z_sign"])
        c_cmd = u_z * z_sign  # + = Tello UP, - = Tello DOWN
        vz_down = self._vz_est_cm_s  # + = falling/descending DOWN (cm/s)
        emergency = False

        if vz_down > 0.0 and self.max_descent_cm_s > 1.0:
            soft_v = self.max_descent_cm_s * 0.65
            if self.pc is not None:  # the taper starts just above the planned descent speed instead of fighting it
                soft_v = max(soft_v, self.pc.lim.vz_down + 0.35 * self._guard_margin_cm_s)
            if vz_down >= self.max_descent_cm_s:
                # Never command downward throttle once descending at/above target rate; actively brake upward!
                excess = vz_down - self.max_descent_cm_s
                brake_up = self.descent_brake_gain * excess
                if c_cmd < brake_up:
                    c_cmd = brake_up
                if vz_down >= self.max_descent_cm_s + 5.0:
                    emergency = True
            elif vz_down > soft_v and c_cmd < 0.0:
                # Smoothly taper downward throttle from 100% -> 0% between soft_v and max_descent_cm_s
                frac = max(0.0, (self.max_descent_cm_s - vz_down) / max(1.0, self.max_descent_cm_s - soft_v))
                c_cmd *= frac

        # Unexplained sink: cancel it directly (velocity bias / gain + dead-zone) before height is lost. Not as long as the
        # drone stays above the line for another 0.45 s: there a stronger motor than expected would look the same, and
        # full thrust after every descent would carry the drone up to the ceiling.
        if self.pc is not None and slip_cm_s > self.pc.fall_limit and err_z_cm < 0.45 * vz_down:
            m = self.pc.mz
            if vz_down > 8.0:  # falling: brake with the size the fall will have when the thrust takes effect
                w_up = 1.25 * (slip_cm_s + slip_lead_cm_s) + 0.8 * max(0.0, vz_down - ref_down_cm_s)
            else:  # caught: go on replacing the missing thrust, otherwise the drone drops again
                w_up = slip_cm_s + vz_down - ref_down_cm_s
            need = min(float(self.emergency_up_rc), w_up / m.gain + m.deadzone_rc)
            if need > c_cmd:
                emergency = True
                c_cmd = need

        # If drone already fell > 8 cm BELOW target while still sinking, unlock full emergency climb authority
        vz_excess = vz_down - max(0.0, ref_down_cm_s)
        if err_z_cm < -8.0 and vz_excess > 8.0:
            emergency = True
            boost_up = min(float(self.emergency_up_rc), max(c_cmd, 2.2 * abs(err_z_cm) + 1.8 * vz_excess))
            c_cmd = max(c_cmd, boost_up)

        return c_cmd * z_sign, emergency

    def _map_xz_to_rc(
        self, u_x: float, u_z: float, u_y: float = 0.0, emergency_up: bool = False
    ) -> Tuple[int, int, int, int]:
        """Map controller outputs (u_x right, u_z down, u_y forward toward wall) to Tello (a, b, c, d)."""
        max_x = float(self.rc_limits["max_x"])
        max_z_up = float(self.emergency_up_rc) if emergency_up else float(
            self.rc_limits.get("max_z_up", self.rc_limits["max_z"])
        )
        max_z_down = float(self.rc_limits.get("max_z_down", self.rc_limits["max_z"]))
        u_x_cmd = max(-max_x, min(max_x, u_x)) * int(self.axis_map["x_sign"])
        # After multiplying by z_sign, +u_z_cmd = Tello UP (+c), -u_z_cmd = Tello DOWN (-c)
        u_z_cmd = max(-max_z_down, min(max_z_up, u_z * int(self.axis_map["z_sign"])))
        u_y_cmd = u_y * int(self.axis_map.get("y_sign", 1))

        hold_pitch = float(self.axis_map.get("hold_pitch", 0))
        hold_yaw = int(self.axis_map.get("hold_yaw", 0))

        if self.axis_map["x_channel"] == "pitch":
            a = 0
            b = int(round(u_x_cmd))
        else:
            a = int(round(u_x_cmd))
            most = 30.0 if self.gap_loop is None else max(30.0, self.gap_loop.u_away)
            b = int(round(max(-most, min(30.0, hold_pitch + u_y_cmd))))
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
        t_now: Optional[float] = None,
        raw_px: Optional[Tuple[float, float]] = None,
        wall_gap_px: Optional[float] = None,
        gap_cm: Optional[float] = None,
        gap_rate_cm_s: float = 0.0,
        gap_loop: Any = None,
    ) -> Dict[str, Any]:
        """Advance state machine by dt and compute RC commands + telemetry.

        t_now  : capture time of this camera frame [s] (defaults to an internal clock advanced by dt)
        raw_px : unsmoothed centroid of this frame, None while coasting (predictive tracker does its own filtering)
        wall_gap_px : rows between the drone and its shadow on the wall, None = no shadow near the drone (wall far away)
        gap_cm : measured distance drone - board, None = not measured (then the width of the bounding box is used)
        gap_loop : lap version P2, observer and controller of the distance (depth_loop.GapLoop)
        """
        self.gap_cm, self.gap_rate_cm_s, self.gap_loop = gap_cm, float(gap_rate_cm_s), gap_loop
        self.phase_elapsed_s += dt
        self._dt = float(dt)
        self._clock_s = float(t_now) if t_now is not None else self._clock_s + float(dt)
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

        fresh_px = raw_px if t_now is not None else drone_px
        if self.phase not in (MissionPhase.WAIT_START, MissionPhase.LANDED):
            self._unseen_s = 0.0 if fresh_px is not None else self._unseen_s + float(dt)
            no_response = self.pc is not None and self.pc.unresponsive_s(self._clock_s) > self.no_response_land_s > 0.0
            if self._unseen_s > self.blind_land_s > 0.0:
                print(f"[Safety] 已 {self._unseen_s:.0f} 秒看不到飛機，就地自動降落。")
                should_land = True
            elif no_response:
                print("[Safety] 指令送出後，畫面中鎖定的目標一直沒有動 (鎖錯目標或 Wi-Fi 不通)，就地自動降落。")
                should_land = True
            if should_land:
                self.phase = MissionPhase.LANDED

        if self.phase == MissionPhase.WAIT_START or self.phase == MissionPhase.LANDED:
            self._last_rc_a = 0
            return {
                "phase": self.phase,
                "rc": (0, 0, 0, 0),
                "target_px": None,
                "nearest_px": None,
                "err_x_cm": 0.0,
                "err_z_cm": 0.0,
                "err_radial_cm": 0.0,
                "should_land": should_land,
                "failsafe": should_land,
                "depth_w_px": self.depth_w_ema,
                "depth_ref_w_px": self.depth_ref_w_px,
                "speed_scale": self.speed_scale,
                "ff_x_rc": self.ff_x_rc,
                "ff_z_rc": self.ff_z_up_rc,
                "ff_z_up_rc": self.ff_z_up_rc,
                "ff_z_down_rc": self.ff_z_down_rc,
                "max_x_rc": int(self.rc_limits["max_x"]),
                "max_z_rc": int(self.rc_limits.get("max_z_up", self.rc_limits["max_z"])),
                "max_z_up_rc": int(self.rc_limits.get("max_z_up", self.rc_limits["max_z"])),
                "max_z_down_rc": int(self.rc_limits.get("max_z_down", self.rc_limits["max_z"])),
            }

        # Track smoothed horizontal & vertical velocities (cm/s) for velocity governors & fall-arrest
        if drone_px is not None:
            cur_x_cm = float(drone_px[0]) * self.px2cm
            cur_y_cm = float(drone_px[1]) * self.px2cm
            if self._prev_drone_x_cm is not None and self._prev_drone_y_cm is not None:
                dt_v = max(float(dt), 1e-3)
                raw_vx = max(-250.0, min(250.0, (cur_x_cm - self._prev_drone_x_cm) / dt_v))
                raw_vy = max(-250.0, min(250.0, (cur_y_cm - self._prev_drone_y_cm) / dt_v))
                self._vx_est_cm_s = 0.62 * self._vx_est_cm_s + 0.38 * raw_vx
                self._vz_est_cm_s = 0.58 * self._vz_est_cm_s + 0.42 * raw_vy
            self._prev_drone_x_cm = cur_x_cm
            self._prev_drone_y_cm = cur_y_cm

        # Collect depth reference samples immediately once airborne until locked (no wasted hover delay)
        collect_ref = self.depth_ref_w_px is None and self.phase in (
            MissionPhase.TAKEOFF_HOVER,
            MissionPhase.GO_TO_START,
            MissionPhase.TRACKING,
        )
        self._update_depth_observation(raw_wh_px, collect_ref=collect_ref)
        if self.depth_ref_w_px is None and len(self.depth_ref_samples) >= self.depth_ref_n:
            self._lock_depth_ref_if_ready()
        self._update_wall_gap(wall_gap_px, raw_px is not None, dt)

        if self.pc is not None:
            return self._step_predictive(dt, drone_px, fresh_px)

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
                    z_lo, z_hi = self._z_output_bounds(self.goto_start_kp_scale)
                    u_z, _ = self.pid_track_z.update(
                        err_z_cm,
                        dt,
                        max(abs(z_lo), abs(z_hi)),
                        deadband_rc=float(self.rc_limits["deadband_rc"]),
                        min_effective_rc=float(self.rc_limits["min_effective_rc"]),
                        output_min=z_lo,
                        output_max=z_hi,
                    )
                    # Prevent vertical climb overshoot during GO_TO_START (if rising > 32 cm/s, ease off climb)
                    z_sign_g = int(self.axis_map["z_sign"])
                    if (-self._vz_est_cm_s) > 32.0 and (u_z * z_sign_g) > 0.0:
                        excess_up = (-self._vz_est_cm_s) - 32.0
                        u_z = max(0.0, (u_z * z_sign_g) - 1.2 * excess_up) * z_sign_g
                    u_z, emg_up = self._apply_fall_arrest_guard(u_z, err_z_cm)
                    rc = self._map_xz_to_rc(u_x, u_z, self._compute_depth_u_y(), emergency_up=emg_up)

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
                self._tracking_entry_snapped = False
                self.pid_track_x.reset()
                self.pid_track_z.reset()
                self.x_damper.reset()

        if self.phase == MissionPhase.TRACKING:
            if drone_px is None:
                rc = (0, 0, 0, 0)
            else:
                # On first tracking frame, snap wp_idx to nearest start-zone waypoint (prevents frame-2 Kd spike!)
                if not self._tracking_entry_snapped:
                    snap_hi = min(self.num_wp, max(8, min(16, self.num_wp // 8)))
                    d0 = np.array(drone_px, dtype=np.float64)
                    dists0 = np.linalg.norm(self.waypoints_px[:snap_hi] - d0, axis=1)
                    self.wp_idx = int(np.argmin(dists0))
                    self.progress_steps = self.wp_idx
                    self._tracking_entry_snapped = True
                    self.pid_track_x.reset()
                    self.pid_track_z.reset()
                    self._ff_init = False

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
                err_scale = max(self.error_slowdown_floor, 1.0 - err_radial_cm / max(1.0, self.error_slowdown_cm))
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
                # Asymmetric vertical feedforward: stronger climb vs gentle descent (prevents Tello VRS plunge)
                z_sign = int(self.axis_map["z_sign"])
                ff_z_mag = self.ff_z_up_rc if (float(unit_tan[1]) * z_sign > 0.0) else self.ff_z_down_rc
                ff_z_raw = float(unit_tan[1]) * ff_z_mag * eff_scale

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
                z_lo, z_hi = self._z_output_bounds(1.0)
                lead_x = max(-max_x_lim * 0.50, min(max_x_lim * 0.50, self.ff_lead_x_s * dff_x))
                lead_z = max(z_lo * 0.40, min(z_hi * 0.40, self.ff_lead_z_s * dff_z))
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

                # Launch stiction-breakout boost: overcome real Tello ~15 RC static roll deadzone on frame 1!
                if (
                    self.launch_boost_rc_x > 0.0
                    and self.phase_elapsed_s < self.launch_boost_window_s
                    and abs(unit_tan[0]) > 0.50
                    and abs(self._vx_est_cm_s) < 14.0
                ):
                    launch_sign = 1.0 if float(unit_tan[0]) > 0.0 else -1.0
                    if u_x * launch_sign < self.launch_boost_rc_x:
                        u_x = launch_sign * self.launch_boost_rc_x

                # Horizontal velocity governor: prevents top-arc horizontal runaway (>54 cm/s) & top-left overshoot!
                if self.max_vx_cm_s > 1.0 and self.vx_brake_gain > 0.0:
                    vx_soft = self.max_vx_cm_s * 0.78
                    if abs(self._vx_est_cm_s) > vx_soft:
                        vx_sign = 1.0 if self._vx_est_cm_s > 0.0 else -1.0
                        excess_vx = abs(self._vx_est_cm_s) - vx_soft
                        u_x -= vx_sign * self.vx_brake_gain * excess_vx

                u_z, _ = self.pid_track_z.update(
                    err_z_cm,
                    dt,
                    max(abs(z_lo), abs(z_hi)),
                    feedforward=ff_z,
                    deadband_rc=float(self.rc_limits["deadband_rc"]),
                    min_effective_rc=float(self.rc_limits["min_effective_rc"]),
                    output_min=z_lo,
                    output_max=z_hi,
                )
                u_z, emg_up = self._apply_fall_arrest_guard(u_z, err_z_cm)
                rc = self._map_xz_to_rc(u_x, u_z, self._compute_depth_u_y(), emergency_up=emg_up)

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
                z_lo, z_hi = self._z_output_bounds(1.0)
                u_z, _ = self.pid_laser_z.update(
                    err_z_cm,
                    dt,
                    max(abs(z_lo), abs(z_hi)),
                    deadband_rc=float(self.rc_limits["deadband_rc"]),
                    min_effective_rc=float(self.rc_limits["min_effective_rc"]),
                    output_min=z_lo,
                    output_max=z_hi,
                )
                u_z, emg_up = self._apply_fall_arrest_guard(u_z, err_z_cm)
                rc = self._map_xz_to_rc(u_x, u_z, self._compute_depth_u_y(), emergency_up=emg_up)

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
                z_lo, z_hi = self._z_output_bounds(self.align_kp_scale)
                u_z, _ = self.pid_track_z.update(
                    err_z_cm,
                    dt,
                    max(abs(z_lo), abs(z_hi)),
                    output_min=z_lo,
                    output_max=z_hi,
                )
                u_z, emg_up = self._apply_fall_arrest_guard(u_z, err_z_cm)
                rc = self._map_xz_to_rc(u_x, u_z, self._compute_depth_u_y(), emergency_up=emg_up)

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

        self._last_rc_a = int(rc[0])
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
            "ff_z_rc": self.ff_z_up_rc,
            "ff_z_up_rc": self.ff_z_up_rc,
            "ff_z_down_rc": self.ff_z_down_rc,
            "max_x_rc": int(self.rc_limits["max_x"]),
            "max_z_rc": int(self.rc_limits.get("max_z_up", self.rc_limits["max_z"])),
            "max_z_up_rc": int(self.rc_limits.get("max_z_up", self.rc_limits["max_z"])),
            "max_z_down_rc": int(self.rc_limits.get("max_z_down", self.rc_limits["max_z"])),
        }

    # ------------------------------------------------------------------------------------------------------------------
    def mark_sent(self, t_sent: float) -> None:
        """Tell the predictor when the last RC packet really left the PC (same clock as t_now)."""
        if self.pc is not None:
            self.pc.mark_sent(t_sent)

    def _nearest_on_path(self, p_px: Tuple[float, float]) -> Tuple[Tuple[float, float], float]:
        """Nearest centre-line point inside a local window; also advances wp_idx / progress_steps. Returns (px, dist_px)."""
        n = self.num_wp
        idx = self.wp_idx + np.arange(-3, self.search_window + 1)
        idx = idx % n if self.ref.closed_loop else np.clip(idx, 0, n - 1)
        a = self.waypoints_px[idx[:-1]]
        seg = self.waypoints_px[idx[1:]] - a
        rel = np.array(p_px, dtype=np.float64) - a
        u = np.clip(np.sum(rel * seg, axis=1) / np.maximum(1e-9, np.sum(seg * seg, axis=1)), 0.0, 1.0)
        diff = rel - u[:, None] * seg
        d2 = np.sum(diff * diff, axis=1)
        k = int(np.argmin(d2))
        adv = k - 3 + int(round(float(u[k])))
        if adv > 0:
            adv = min(adv, 6)
            self.progress_steps += adv
            self.wp_idx = (self.wp_idx + adv) % n if self.ref.closed_loop else min(n - 1, self.wp_idx + adv)
        q = a[k] + u[k] * seg[k]
        return (float(q[0]), float(q[1])), float(math.sqrt(d2[k]))

    def _step_predictive(
        self, dt: float, drone_px: Optional[Tuple[float, float]], meas_px: Optional[Tuple[float, float]]
    ) -> Dict[str, Any]:
        """State machine of the predictive tracker (launch -> merge -> track -> laser / align -> land)."""
        k = self.px2cm
        self.pc.observe(self._clock_s, None if meas_px is None else (float(meas_px[0]) * k, float(meas_px[1]) * k))
        return self._output(dt, *self._plan(dt, drone_px))

    def _join_index(self, p_cm: Tuple[float, float]) -> int:
        """Waypoint where the drone joined the line: the lap starts there."""
        n, w = self.num_wp, self.waypoints_px * self.px2cm
        step = max(0.5, float(np.linalg.norm(w[1] - w[0])))
        m = min(n // 2 - 1, int(90.0 / step))
        idx = np.arange(-m, m + 1) % n
        return int(idx[int(np.argmin(np.hypot(w[idx, 0] - p_cm[0], w[idx, 1] - p_cm[1])))])

    def _plan(self, dt: float, drone_px: Optional[Tuple[float, float]]) -> Tuple[Any, ...]:
        """Flight phases and control law: (u_x, u_z, target, wanted descent, nearest point, path error, land, active)."""
        pc = self.pc
        t = self._clock_s
        k = self.px2cm
        u_x = u_z = 0.0
        ref_down = 0.0
        target_cm: Optional[Tuple[float, float]] = None
        nearest_px: Optional[Tuple[float, float]] = None
        err_radial_cm = 0.0
        should_land = False
        active = pc.t is not None and pc.lost_s <= 0.40

        if self.phase == MissionPhase.TAKEOFF_HOVER:
            if self.phase_elapsed_s >= self.takeoff_hover_s:
                self._lock_depth_ref_if_ready()
                self.phase = MissionPhase.GO_TO_START
                self.phase_elapsed_s = 0.0
            active = active and self.phase == MissionPhase.GO_TO_START

        if active and self.phase in (MissionPhase.GO_TO_START, MissionPhase.TRACKING):
            cmd = pc.step(t, dt)
            u_x, u_z, target_cm = cmd.u_x, cmd.u_z, cmd.target_cm
            if cmd.stage != "launch":
                ref_down = pc.ref.at(pc.th, pc.ref.dr, 1)
                self._merge_s += dt
                if pc.full_lap and not self._synced:
                    self.wp_idx, self._synced = self._join_index(pc.pos), True
            if drone_px is not None:
                nearest_px, dist_px = self._nearest_on_path(drone_px)
                err_radial_cm = dist_px * k
            if self.phase == MissionPhase.GO_TO_START and (cmd.stage == "track" or self._merge_s > 12.0):
                self._lock_depth_ref_if_ready()
                self.phase = MissionPhase.TRACKING
                self.phase_elapsed_s = 0.0
            if self.phase == MissionPhase.TRACKING:
                if self.ref.closed_loop:
                    if cmd.finished and pc.full_lap:  # the lap is closed: land right here
                        should_land = True
                        self.phase = MissionPhase.LANDED
                    elif cmd.finished:
                        self.phase = MissionPhase.LAND_ALIGN
                        self.phase_elapsed_s = 0.0
                        self.align_hold_accum_s = 0.0
                else:
                    b_px = self.ref.zone_b_px if self.ref.zone_b_px is not None else tuple(self.waypoints_px[-1])
                    dist_b = float(np.hypot(pc.ox.p - b_px[0] * k, pc.oz.p - b_px[1] * k))
                    if cmd.finished or (self.progress_steps > self.num_wp * 0.55 and dist_b <= self.zone_b_reach_cm):
                        self.phase = MissionPhase.LASER_GUIDANCE
                        self.phase_elapsed_s = 0.0
                        self._laser_hold_cm = (float(b_px[0]) * k, float(b_px[1]) * k)  # wait at B until a laser spot is seen

        elif active and self.phase == MissionPhase.LASER_GUIDANCE:
            if self.last_laser_px is not None and self.last_laser_seen_age_s <= self.laser_lost_hover_s:
                target_cm = (float(self.last_laser_px[0]) * k, float(self.last_laser_px[1]) * k)
                self._laser_hold_cm = None
            else:  # no spot (switched off or hidden behind the drone): stop and hold this place with the camera
                if self._laser_hold_cm is None:
                    self._laser_hold_cm = (pc.ox.p + 0.4 * pc.ox.vel, pc.oz.p + 0.4 * pc.oz.vel)
                target_cm = self._laser_hold_cm
            u_x, u_z = pc.goto_point(target_cm)
            nearest_px = (target_cm[0] / k, target_cm[1] / k)
            err_radial_cm = float(np.hypot(target_cm[0] - pc.ox.p, target_cm[1] - pc.oz.p))
            if self.ref.zone_c_px is not None:
                dist_c = float(np.hypot(pc.ox.p - self.ref.zone_c_px[0] * k, pc.oz.p - self.ref.zone_c_px[1] * k))
                if dist_c <= self.zone_c_reach_cm and self.phase_elapsed_s > 1.0:
                    self.phase = MissionPhase.LAND_ALIGN
                    self.phase_elapsed_s = 0.0
                    self.align_hold_accum_s = 0.0

        elif self.phase == MissionPhase.LAND_ALIGN:
            if self.mode == "theme2_race" and self.ref.zone_c_px is not None:
                tgt_px = (float(self.ref.zone_c_px[0]), float(self.ref.zone_c_px[1] + self.landing_offset_y_cm / k))
            else:
                tgt_px = (float(self.waypoints_px[0, 0]), float(self.waypoints_px[0, 1]))
            nearest_px = tgt_px
            target_cm = (tgt_px[0] * k, tgt_px[1] * k)
            if active:
                u_x, u_z = pc.goto_point(target_cm)
                err_radial_cm = float(np.hypot(target_cm[0] - pc.ox.p, target_cm[1] - pc.oz.p))
            steady = active and err_radial_cm <= self.align_tol_cm
            max_align_s = self.max_align_s
            if self.mode == "theme2_race":  # the landing platform is narrow: be centred and still before letting go
                steady = (steady and abs(target_cm[0] - pc.ox.p) <= self.platform_tol_x_cm
                          and abs(pc.ox.vel) <= self.platform_speed_cm_s)
                max_align_s = self.platform_max_align_s
            self.align_hold_accum_s = self.align_hold_accum_s + dt if steady else 0.0
            if self.align_hold_accum_s >= self.align_hold_s or self.phase_elapsed_s >= max_align_s:
                should_land = True
                self.phase = MissionPhase.LANDED
        return u_x, u_z, target_cm, ref_down, nearest_px, err_radial_cm, should_land, active

    def _output(self, dt: float, u_x: float, u_z: float, target_cm: Optional[Tuple[float, float]], ref_down: float,
                nearest_px: Optional[Tuple[float, float]], err_radial_cm: float, should_land: bool, active: bool) -> Dict[str, Any]:
        """Safety limits, conversion to rc and the record of this step."""
        pc, t, k = self.pc, self._clock_s, self.px2cm
        err_x_cm = target_cm[0] - pc.ox.p if target_cm is not None else 0.0
        err_z_cm = target_cm[1] - pc.oz.p if target_cm is not None else 0.0
        self._vx_est_cm_s = pc.ox.vel
        self._vz_est_cm_s, slip = pc.sink_rate()
        emergency = False
        if should_land:
            rc = (0, 0, 0, 0)
        elif active and target_cm is not None:
            u_z, emergency = self._apply_fall_arrest_guard(
                u_z, err_z_cm if pc.stage != "launch" else 0.0, slip if pc.awake else 0.0, ref_down,
                pc.slip_lead() if pc.awake else 0.0,
            )
            self.guard_events += int(emergency)
            rc = self._map_xz_to_rc(u_x, u_z, self._compute_depth_u_y(), emergency_up=emergency)
        else:
            rc = (0, 0, 0, 0)  # drone not visible: hover
        z_rc = rc[2]
        pc.record_command(t + 0.008, rc[0] * int(self.axis_map["x_sign"]), z_rc * -int(self.axis_map["z_sign"]))

        self._last_rc_a = int(rc[0])
        lim = pc.lim
        return {
            "phase": self.phase,
            "rc": rc,
            "target_px": None if target_cm is None else (target_cm[0] / k, target_cm[1] / k),
            "nearest_px": nearest_px,
            "err_x_cm": err_x_cm,
            "err_z_cm": err_z_cm,
            "err_radial_cm": err_radial_cm,
            "should_land": should_land,
            "depth_w_px": self.depth_w_ema,
            "depth_ref_w_px": self.depth_ref_w_px,
            "speed_scale": self.speed_scale,
            "ff_x_rc": lim.vx,
            "ff_z_rc": lim.vz_up,
            "ff_z_up_rc": lim.vz_up,
            "ff_z_down_rc": lim.vz_down,
            "max_x_rc": int(self.rc_limits["max_x"]),
            "max_z_rc": int(self.rc_limits["max_z_up"]),
            "max_z_up_rc": int(self.rc_limits["max_z_up"]),
            "max_z_down_rc": int(self.rc_limits["max_z_down"]),
            "predictive": True,
            "stage": pc.stage,
            "est_vx_cm_s": pc.ox.vel,
            "est_vz_cm_s": self._vz_est_cm_s,
            "slip_cm_s": slip,
            "guard": int(active and target_cm is not None and not should_land and emergency),
            "gap_i_cm_s": self.gap_ctl.i if self.gap_loop is None else -self.gap_loop.x[2],
            "dbg": dict(pc.dbg),
        }
