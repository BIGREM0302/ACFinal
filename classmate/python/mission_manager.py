"""Mission state machine and lookahead path-following logic for Final Project."""

from enum import IntEnum
from collections import deque
import math
from typing import Dict, Any, List, Optional, Tuple
import numpy as np

from pid_controller import BiquadCompensator, PIDFController, PIDFParams
from track_extractor import SceneReference, normalize_mode


class MissionPhase(IntEnum):
    WAIT_START = 0
    TAKEOFF_HOVER = 1
    TRACKING = 2
    LAND_ALIGN = 4
    LANDED = 5
    GO_TO_START = 6


PHASE_NAMES = {
    MissionPhase.WAIT_START: "WAIT_START",
    MissionPhase.TAKEOFF_HOVER: "TAKEOFF_HOVER",
    MissionPhase.GO_TO_START: "GO_TO_START",
    MissionPhase.TRACKING: "TRACKING",
    MissionPhase.LAND_ALIGN: "LAND_ALIGN",
    MissionPhase.LANDED: "LANDED",
}


class MissionManager:
    """Coordinates state transitions, setpoint selection, and X/Z PIDF control."""

    # Retained for scripts reading legacy sessions. Diagnostics never set this.
    abort_reason = ""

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
        self.finish_min_scale = float(tcfg.get("finish_min_scale", .15))
        self.finish_tol_cm = float(tcfg.get("finish_tolerance_cm", 16.0))
        self.laps = float(tcfg.get("laps", 1.0))

        ccfg = cfg["controller"]
        self.pid_track_x = PIDFController(PIDFParams.from_dict(ccfg["track_pid"]["x"]))
        self.pid_track_z = PIDFController(PIDFParams.from_dict(ccfg["track_pid"]["z"]))
        self.x_damper = BiquadCompensator.from_dict(ccfg.get("x_damping_filter"))

        gcfg = ccfg.get("go_to_start", {})
        self.goto_start_enabled = bool(gcfg.get("enabled", True))
        self.goto_start_kp_scale = float(gcfg.get("kp_scale", 0.85))
        self.goto_start_tol_cm = float(gcfg.get("tolerance_cm", 12.0))
        self.goto_start_hold_s = float(gcfg.get("hold_time_s", 0.5))
        self.goto_start_max_s = float(gcfg.get("max_time_s", 8.0))

        dhcfg = ccfg.get("depth_hold", {})
        # Red bands can hide part of the airframe. Keep width telemetry, but
        # require explicit opt-in before letting it drive pitch on real hardware.
        self.depth_enabled = bool(dhcfg.get("enabled", True)) and (
            cfg["project"].get("dry_run") is True or dhcfg.get("live_enabled") is True
        )
        self.depth_ref_manual = float(dhcfg.get("ref_width_px", 0.0))
        self.depth_kp = float(dhcfg.get("kp", 45.0))
        self.depth_deadband = float(dhcfg.get("deadband_ratio", 0.08))
        self.depth_max_rc = float(dhcfg.get("max_rc", 10.0))
        self.depth_ema_alpha = float(dhcfg.get("width_ema_alpha", 0.12))
        self.depth_slew = float(dhcfg.get("slew_rc_s", 18.0))
        self.depth_ki = float(dhcfg.get("ki", 0.))
        self.depth_i_cap = float(dhcfg.get("integral_cap", 0.))
        self.bias_decay_s = float(dhcfg.get("bias_decay_s", 0.))
        self.control_alpha = float(dhcfg.get("control_alpha", 0.))
        self._reset_depth_predictor()
        self.drift_s = 0.
        self.depth_bias = 0.
        self.saturation_s = 0.
        self.span_window = deque(maxlen=7)
        self.depth_output = 0.
        self.depth_valid = False
        self.depth_gap = 0.

        lcfg = ccfg["landing_align"]
        self.align_kp_scale = float(lcfg.get("kp_scale", 0.8))
        self.align_tol_cm = float(lcfg.get("tolerance_cm", 10.0))
        self.align_hold_s = float(lcfg.get("hold_time_s", 0.8))
        self.max_align_s = float(lcfg.get("max_align_time_s", 5.0))

        dcfg = cfg["drone"]
        self.takeoff_hover_s = float(dcfg.get("takeoff_hover_s", 2.5))
        self.axis_map = dcfg["axis_mapping"]
        self.rc_limits = dcfg["rc_limits"]


        self.phase = MissionPhase.WAIT_START
        self.phase_elapsed_s = 0.0
        self.wp_idx = 0
        self.progress_steps = 0
        self.start_hold_accum_s = 0.0
        self.align_hold_accum_s = 0.0
        self.depth_ref_samples: List[float] = []
        self.depth_ref_w_px: Optional[float] = self.depth_ref_manual if self.depth_ref_manual > 0 else None
        self.depth_w_ema: Optional[float] = None
        self._ff_x_filt = 0.0
        self._ff_z_filt = 0.0
        self._ff_prev_x = 0.0
        self._ff_prev_z = 0.0
        self._ff_init = False
        self._prev_drone_x_cm: Optional[float] = None
        self._vx_est_cm_s = 0.0

        self.waypoints_px = ref.waypoints_px
        self.num_wp = len(self.waypoints_px)
        self.trial_circle = bool(cfg["project"].get("trial") and ref.closed_loop)
        self.finish_lead_relief = ccfg.get("finish_lead_relief",0.) if self.trial_circle else 0.
        self.finish_descent_keep = ccfg.get("finish_descent_keep",0.) if self.trial_circle else 0.
        self.right_entry = ccfg.get("right_entry") if self.trial_circle else None
        self._right_z_history = deque(maxlen=12)
        self._right_clock = 0.
        self._right_ratio = None
        self._right_vz = self._right_initial_vz = None
        self.circle_preview = cfg["controller"].get("circle_preview") if self.trial_circle else None
        if self.circle_preview:
            self.finish_brake_cm = self.circle_preview["brake_cm"]
        self.nearest_entry = self.trial_circle and gcfg.get("nearest_circle", False)
        self.entry_idx = 0
        self.ascent_samples = deque(maxlen=16)
        self.ascent_ref = None
        self.lap_deg = 0.
        self._last_angle = None
        if self.trial_circle:
            self._center = self.waypoints_px.mean(axis=0)
            relative = self.waypoints_px - self._center
            self._radius = math.hypot(*relative[0])
            angles = np.unwrap(np.arctan2(relative[:, 1], relative[:, 0]))
            self._direction = 1 if angles[-1] > angles[0] else -1
        self._corner_span = 8
        self._cos_wp = self._precompute_macro_curvature(self._corner_span)
        self.descent_feedback = cfg["controller"].get("descent_feedback")
        self._height_history = deque(maxlen=24)
        self.path_pd = ccfg.get("path_pd", {}) if self.trial_circle else {}
        self._path_samples = {}
        self._arc_positions = deque(maxlen=32)
        self.arc_vx = None
        self.arc_assist_rc = 0.

    def _down_rate(self, y, repeated):
        """Camera-plane cm/s. Use actual elapsed time, never extrapolated points."""
        return self._vertical_rate(self._height_history, self.phase_elapsed_s, y, repeated)

    def _vertical_rate(self, q, t, y, repeated):
        if y is None or not math.isfinite(y) or (q and (t-q[-1][0] > .12 or t <= q[-1][0])):
            q.clear()
        if y is None or not math.isfinite(y):
            return None
        if repeated:
            # Keep the last measured slope over a single dropped frame.
            if not q or t-q[-1][0] > .07:
                return None
        else:
            q.append((t, y*self.px2cm))
            while t-q[0][0] > .22:
                q.popleft()
        if len(q) < 5 or q[-1][0]-q[0][0] < .125:
            return None
        # Median of separated slopes rejects an isolated centroid jump.
        n = len(q)//2
        slopes = sorted((q[j+n][1]-q[j][1])/(q[j+n][0]-q[j][0]) for j in range(len(q)-n))
        mid = len(slopes)//2
        return .5*(slopes[mid]+slopes[-1-mid])

    def _right_entry(self, point, uz, ffz, valid):
        """Latch vertical momentum at handoff. Positive image Z points down."""
        cfg = self.right_entry
        age = self.phase_elapsed_s
        if (not cfg or age >= cfg["duration_s"] or self.lap_deg >= 25.
                or not valid or point is None):
            return 0.
        dx, dz = point[0]-self._center[0], point[1]-self._center[1]
        if dx <= 0 or dz <= 0 or ffz >= 0:
            return 0.
        if self._right_ratio is None:
            self._right_initial_vz = self._right_vz
            vz = max(-25.,min(25.,self._right_vz or 0.))
            gap = (dz-math.sqrt(max(0.,self._radius**2-dx**2)))*self.px2cm
            predicted_gap = gap+cfg["preview_s"]*vz
            self._right_ratio = max(0.,min(1.,cfg["reduction"]-cfg["gap_gain"]*predicted_gap))
        fraction = max(0.,min(1.,age/cfg["duration_s"]))
        weight = (1.-fraction*fraction*(3.-2.*fraction))*min(1.,(25.-self.lap_deg)/7.)
        # Only reduce upward effort. Do not issue a descent or change depth hold.
        return min(max(0.,-uz),-ffz*self._right_ratio*weight)

    def _left_offset(self, point, valid):
        """Upper-left lead and bounded outward correction on the descending arc."""
        cfg = self.right_entry
        if not valid or not cfg:
            return 0.,0.
        dx,dz = point[0]-self._center[0],point[1]-self._center[1]
        angle = math.degrees(math.atan2(dx,dz)) % 360.
        ahead = angle+cfg["left_preview_deg"]
        fade = max(0.,min(1., (ahead-220.)/16., (285.-ahead)/16.))
        # Add a short lead before the repeated inward dip at 220-255.
        # The roll response is slower than throttle. Bias mostly leftward,
        # taper on the outside and retain only the radial term from 235 deg.
        early = max(0.,min(1.,(angle-187.)/14.,(235.-angle)/16.))
        if fade <= 0. and early <= 0.:
            return 0.,0.
        radius = math.hypot(dx,dz)
        inward = (self._radius-radius)*self.px2cm
        effort = cfg["left_gain"]*min(cfg["left_offset_cm"],max(0.,inward))
        gain = fade*fade*(3.-2.*fade)*effort/max(radius,1e-6)
        extra = 0.
        if early > 0.:
            scale = min(1.,max(0.,(2.+inward)/1.5))
            extra = cfg["upper_left_extra_rc"]*early*early*(3.-2.*early)*scale
        return dx*gain-extra,dz*gain-.45*extra

    def _right_roll(self, point, valid):
        """R10. Smoothly ease rightward roll ahead of the rightmost point."""
        if not valid or not self.right_entry or "right_roll_rc" not in self.right_entry:
            return 0.
        dx,dz = point[0]-self._center[0],point[1]-self._center[1]
        angle = math.degrees(math.atan2(dx,dz)) % 360.
        fade = min(1., (angle-62.)/16., (115.-angle)/16.)
        if fade <= 0.:
            return 0.
        # Ease in as we approach the line from inside. At 2.5 cm inward
        # (or deeper) leave recovery entirely to the original controller.
        error = (math.hypot(dx,dz)-self._radius)*self.px2cm
        level = min(1.,max(0.,1.+error/2.5))
        return -self.right_entry["right_roll_rc"]*fade*fade*(3.-2.*fade)*level

    def _damp_descent(self, u_z, down_rate, ff_z, err_z):
        """Positive image Z points down. Only oppose excess downward speed."""
        if down_rate is None or not self.descent_feedback:
            return u_z
        cfg = self.descent_feedback
        kp = self.cfg["controller"]["track_pid"]["z"]["kp"]
        plan = max(0., min(cfg["max_planned_cm_s"], cfg["response"]*(ff_z+kp*err_z)))
        excess = max(0., down_rate-plan-cfg["margin_cm_s"])
        correction = cfg["gain"]*excess + max(0.,excess-20.)
        return max(-float(self.rc_limits["max_z"]), u_z-correction)

    def observe_ascent(self, width, tof, fresh, pending):
        """Acquire a reference while the SDK is busy. Never send a command here."""
        if not self.nearest_entry or self.phase != MissionPhase.WAIT_START:
            return
        if not pending:
            self.ascent_samples.clear()
            self.ascent_ref = None
            return
        if not fresh or self.ascent_ref is not None:
            return
        if (not 50 <= tof <= 110 or width is None or not math.isfinite(width)
                or not 20 <= width <= 90):
            self.ascent_samples.clear()
            return
        self.ascent_samples.append(width)
        if len(self.ascent_samples)==16:
            ref = float(np.median(self.ascent_samples))
            if np.ptp(np.percentile(self.ascent_samples,[10,90])) <= .06*ref:
                self.ascent_ref = ref

    def start_mission(self) -> None:
        self._height_history.clear()
        self._right_ratio = None
        self._right_initial_vz = None
        # Preserve the measured climb across WAIT_START -> TAKEOFF_HOVER.
        self._path_samples.clear()
        self._arc_positions.clear()
        self.arc_vx = None
        self.arc_assist_rc = 0.
        self.entry_idx = 0
        self.drift_s = 0.
        self.lap_deg = 0.
        self._last_angle = None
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
        self.span_window.clear()
        self._reset_depth_predictor()
        self.depth_valid = False
        self.depth_gap = self.depth_output = 0.
        self.saturation_s = 0.
        self.depth_bias = 0.
        self.depth_ref_w_px = self.depth_ref_manual if self.depth_ref_manual > 0 else None
        self.depth_w_ema = None
        if self.nearest_entry and self.ascent_ref is not None and self.depth_ref_w_px is None:
            self.depth_ref_w_px = self.ascent_ref
            self.ascent_ref = None
            self.ascent_samples.clear()
        self.pid_track_x.reset()
        self.pid_track_z.reset()
        self.x_damper.reset()
        self._ff_x_filt = 0.0
        self._ff_z_filt = 0.0
        self._ff_prev_x = 0.0
        self._ff_prev_z = 0.0
        self._ff_init = False
        self._prev_drone_x_cm = None
        self._vx_est_cm_s = 0.0

    def _finish_z_scale(self, scale, tangent_z):
        """Retain downward feedforward while X brakes. Fade out at the bottom."""
        if not self.finish_descent_keep or scale >= 1. or tangent_z <= 0.:
            return scale
        fade = min(1.,tangent_z/.20)
        return scale + (1.-scale)*self.finish_descent_keep*fade

    def _finish_z_lead(self, lead, scale, tangent_z):
        """Trim only the upward derivative term during final deceleration."""
        if not self.finish_lead_relief or scale >= 1. or lead >= 0. or tangent_z <= 0.:
            return lead
        fade = min(1., (1.-scale)/.30, tangent_z/.15)
        return lead*(1.-fade*self.finish_lead_relief)

    def _arc_trim(self, point):
        """Image-plane roll feedforward, independent of lap start or stored errors."""
        if not self.circle_preview:
            return 0.
        cfg = self.circle_preview
        dx, dz = point[0]-self._center[0], point[1]-self._center[1]
        # Look ahead along the measured circle. Fade to zero at top and bottom.
        side = math.sin(math.atan2(dx,dz) - self._direction*cfg["ahead_rad"])
        return side*side * (cfg["right_rc"] if side >= 0 else cfg["left_rc"])

    def _down_arc(self, point, roll, err_x_cm):
        """Blend delayed lateral feedback with a smooth tangent at the measured angle."""
        tune = self.cfg["controller"].get("down_arc") if self.trial_circle else None
        if not tune:
            return roll, 0.
        dx, dz = point[0]-self._center[0], point[1]-self._center[1]
        # Bottom = 0, top = pi, regardless of the entry point or lap counter.
        phi = (-self._direction * math.atan2(dx, dz)) % math.tau
        deg = math.degrees(phi)
        ramp = min((deg-tune["start"])/40., (tune["end"]-deg)/40., 1.)
        if ramp <= 0.:
            return roll, 0.
        mix = ramp*ramp*(3.-2.*ramp)*tune["weight"]
        tangent = -self._direction*tune["gain"]*math.cos(phi+tune["advance"])
        target = tangent + tune["bias"] + tune["kp"]*err_x_cm
        return roll + mix*(target-roll), mix

    def _crest_assist(self, x, angle, repeated):
        """Add bounded roll only when observed travel across the crest lags."""
        tune = self.cfg["controller"].get("crest_assist")
        if not tune:
            return 0.
        now = self.phase_elapsed_s
        history = self._arc_positions
        if history and (now-history[-1][0] > .15 or now <= history[-1][0]):
            history.clear()
            self.arc_vx = None
        if not repeated:
            history.append((now,x*self.px2cm))
            while now-history[0][0] > .36:
                history.popleft()
            duration = now-history[0][0]
            if duration >= .24:
                self.arc_vx = (history[-1][1]-history[0][1])/duration
            else:
                self.arc_vx = None
        if self.arc_vx is None:
            return 0.
        fade = max(0.,min(1.,(angle-tune["start"])/30.,(tune["end"]-angle)/30.))
        # Average velocity is centred about 6 degrees behind the current point.
        target = tune["speed_cm_s"]*math.cos(math.radians(angle-186.))
        shortfall = target - self._direction*self.arc_vx
        return self._direction*fade*min(tune["limit"],max(0.,tune["gain"]*shortfall))

    def _path_correction(self, point, nearest, valid, repeated):
        """Restore cross-track position without chasing the lookahead target.

        Image axes: +x right, +z down. Update slopes on unique, measured
        frames only. Reacquire without a derivative spike after a gap.
        """
        if not self.path_pd:
            return 0., 0.
        if not valid:
            self._path_samples.clear()
            self._arc_positions.clear()
            self.arc_vx = None
            self.arc_assist_rc = 0.
            return 0., 0.
        dx, dz = point[0]-self._center[0], point[1]-self._center[1]
        angle = math.degrees((-self._direction*math.atan2(dx,dz)) % math.tau)
        now = self.phase_elapsed_s
        self.arc_assist_rc = self._crest_assist(dx,angle,repeated)
        commands = [self.arc_assist_rc,0.]
        for name, zone in self.path_pd.items():
            # The same angle can occur during both entry and final approach.
            if self.lap_deg < zone.get("after_deg", -math.inf):
                continue
            axis = zone["axis"]
            error = float(nearest[axis]-point[axis])*self.px2cm
            prev = self._path_samples.get(name)
            if prev is None or now-prev[0] > .15 or now <= prev[0]:
                if repeated:
                    continue
                rate = 0.
            elif repeated:
                _,error,rate = prev
            else:
                elapsed = now-prev[0]
                rate = (zone["tau"]*prev[2] + error-prev[1])/(zone["tau"]+elapsed)
            if not repeated:
                self._path_samples[name] = (now,error,rate)
            fade = max(0., min(1., (angle-zone["start"])/30., (zone["end"]-angle)/30.))
            pd = zone["kp"]*error + zone["kd"]*rate + zone.get("bias_rc",0.)
            commands[axis] += fade * max(zone["low"],min(zone["high"],pd))
        return tuple(commands)

    def _record_circle_angle(self, point):
        dx, dy = point[0]-self._center[0], point[1]-self._center[1]
        current = math.atan2(dy, dx)
        if self._last_angle is not None:
            delta = math.remainder(current-self._last_angle, math.tau)
            self.lap_deg += self._direction * math.degrees(delta)
        self._last_angle = current

    def trigger_land(self) -> None:
        self.phase = MissionPhase.LANDED
        self.phase_elapsed_s = 0.0

    def _reset_depth_predictor(self):
        self.fast_samples = deque(maxlen=3)
        self.width_history = deque(maxlen=64)
        self.width_clock = 0.
        self.control_width = None
        self.width_rate = self.depth_target = 0.

    def _control_width(self, width, dt):
        """Early PI measurement. Keep the slower monitor and reference independent."""
        self.fast_samples.append(width)
        self.width_clock += dt
        if len(self.fast_samples) < 3:
            return None
        median = sorted(self.fast_samples)[1]
        prev = self.control_width if self.control_width is not None else median
        alpha = 1 - (1-self.control_alpha)**(min(dt,.1)*30)
        value = prev + alpha*(median-prev)
        hist = self.width_history
        hist.append((self.width_clock, value))
        while len(hist) > 1 and self.width_clock-hist[1][0] >= .35:
            hist.popleft()
        elapsed = self.width_clock-hist[0][0]
        diff = value-hist[0][1]
        # Avoid differentiating individual 1 px steps or a stale pair.
        self.width_rate = (math.copysign(max(0., abs(diff)-.4), diff)/elapsed
                           if .30 <= elapsed <= .45 else 0.)
        return value

    def _update_field_depth(self, width, dt):
        self.depth_valid = False
        ref = self.depth_ref_w_px
        if width is None or not math.isfinite(width) or width < 12 or (
                ref is not None and not .80*ref <= width <= 1.20*ref):
            self.depth_gap += dt
            self.depth_output = 0.
            if self.control_alpha:
                self._reset_depth_predictor()
            if self.depth_gap > .2:
                self.depth_bias = 0.
                self.span_window.clear()
                self.depth_ref_samples.clear()
                self.depth_w_ema = None
            return
        self.depth_gap = 0.
        if ref is None:
            # Only set the reference during the initial hover, never after drift.
            if self.phase != MissionPhase.TAKEOFF_HOVER:
                return
            self.depth_ref_samples.append(width)
            if len(self.depth_ref_samples) < 16:
                return
            recent = self.depth_ref_samples[-16:]
            ref = float(np.median(recent))
            if np.percentile(recent, 90) - np.percentile(recent, 10) > .10*ref:
                return
            self.depth_ref_w_px = self.depth_w_ema = ref
        self.span_window.append(width)
        if self.control_alpha:
            self.control_width = self._control_width(width, dt)
        if len(self.span_window) < 3:
            return
        median = float(np.median(self.span_window))
        prev = self.depth_w_ema if self.depth_w_ema is not None else median
        alpha = 1 - (1-self.depth_ema_alpha)**(min(dt,.1)*30)
        self.depth_w_ema = prev + alpha*(median-prev)
        self.depth_valid = True
        if not self.control_alpha:
            self.control_width = self.depth_w_ema
        if self.control_width is None:
            return
        # Bounded integral for persistent drift. Unwind when drift reverses.
        error = (self.control_width-ref)/ref
        effective = math.copysign(max(0., abs(error)-self.depth_deadband), error)
        proportional = self.depth_kp * effective
        if self.bias_decay_s > 0:
            # Do not keep pitching into the last drift after it reverses.
            self.depth_bias *= math.exp(-min(dt,.1)/self.bias_decay_s)
            if error*self.depth_bias < 0:
                self.depth_bias = 0.
        if abs(proportional+self.depth_bias) < self.depth_max_rc or error*self.depth_bias < 0:
            increment = self.depth_ki * effective * min(dt, .1)
            self.depth_bias = max(-self.depth_i_cap, min(self.depth_i_cap, self.depth_bias+increment))
        base = proportional + self.depth_bias
        target = max(-self.depth_max_rc, min(self.depth_max_rc, base))
        self.depth_target = target
        limit = self.depth_slew*min(.1,dt)
        self.depth_output += max(-limit, min(limit, target-self.depth_output))

    def _field_feedback(self, span_px, dt, repeated):
        """Update pitch control and historical comparison metrics only."""
        if not repeated:
            self._update_field_depth(span_px, dt)
            if self.depth_valid:
                ratio = abs(self.depth_w_ema/self.depth_ref_w_px-1.)
                if ratio >= .07:
                    self.drift_s += min(dt,.1) * (4 if ratio >= .10 else 1)
                else:
                    self.drift_s = 0.
        elif self.control_alpha:
            # Keep the output on duplicate frames without inventing measurements.
            self.width_clock += dt
        if not self.depth_enabled or self.phase == MissionPhase.TAKEOFF_HOVER:
            return
        if self.depth_valid and abs(self.depth_output) >= self.depth_max_rc - .5:
            self.saturation_s += dt
        else:
            self.saturation_s = max(0., self.saturation_s - 2*dt)

    def _compute_depth_u_y(self) -> float:
        return self.depth_output if self.depth_enabled and self.depth_valid else 0.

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
        span_px: Optional[float] = None,
        repeated: bool = False,
        span_issue: str = "",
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
        diagnostic = ""
        down_rate = None
        correction_rc = 0.
        finish_scale = 1.
        finish_z_scale = 1.
        finish_lead_delta = 0.
        right_z = left_x = left_z = right_roll = 0.
        if self.right_entry and self.phase in (
                MissionPhase.WAIT_START, MissionPhase.TAKEOFF_HOVER, MissionPhase.GO_TO_START):
            self._right_clock += dt
            z = drone_px[1] if drone_px is not None and span_px is not None and not span_issue else None
            self._right_vz = self._vertical_rate(self._right_z_history,self._right_clock,z,repeated)
        lead_x = lead_z = 0.
        arc_trim = 0.
        descent_blend = roll_before_preview = 0.
        path_x_rc = path_z_rc = 0.
        err_scale = 1.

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
                "diagnostic": "",
                "depth_enabled": self.depth_enabled,
                "field_profile": self.cfg["project"].get("field_profile"),
                "trial": self.cfg["project"].get("trial"),
                "depth_w_px": self.depth_w_ema,
                "depth_ref_w_px": self.depth_ref_w_px,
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
        self._field_feedback(span_px, dt, repeated)
        if self.depth_gap >= 1.:
            diagnostic = span_issue or "width_lost"
        elif self.drift_s >= 1.5:
            diagnostic = "persistent_scale_error"
        elif self.saturation_s >= 2.5:
            diagnostic = "pitch_saturated"

        if self.descent_feedback and self.phase == MissionPhase.TRACKING:
            usable = drone_px is not None and span_px is not None and self.depth_valid
            down_rate = self._down_rate(drone_px[1] if usable else None, repeated)

        # Use fall-through transitions (TAKEOFF_HOVER -> GO_TO_START -> TRACKING) for zero-frame latency
        if self.phase == MissionPhase.TAKEOFF_HOVER:
            waiting_for_width = self.depth_enabled and not self.depth_valid
            if waiting_for_width and self.phase_elapsed_s >= 2.0:
                diagnostic = span_issue or "width_reference"
            if not waiting_for_width and self.phase_elapsed_s >= self.takeoff_hover_s:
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
            if self.nearest_entry and drone_px is not None and self.depth_valid and not repeated:
                self.entry_idx = int(np.argmin(np.linalg.norm(self.waypoints_px-drone_px,axis=1)))
            target_px = tuple(self.waypoints_px[self.entry_idx])
            nearest_px = target_px
            ready_to_track = False
            if drone_px is not None:
                err_x_cm = (target_px[0] - drone_px[0]) * self.px2cm
                err_z_cm = (target_px[1] - drone_px[1]) * self.px2cm
                err_radial_cm = float(np.hypot(err_x_cm, err_z_cm))

                if err_radial_cm <= self.goto_start_tol_cm and (not self.nearest_entry or self.depth_valid):
                    if self.goto_start_hold_s <= 0.0:
                        ready_to_track = True
                    else:
                        if not self.nearest_entry or not repeated:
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
                    entry = self.cfg["controller"]["go_to_start"]
                    if (self.phase_elapsed_s < entry.get("boost_s",0.) and self.depth_valid
                            and abs(err_z_cm) > self.goto_start_tol_cm and not repeated):
                        limit = self.rc_limits["max_z"] * self.goto_start_kp_scale
                        u_z = max(-limit,min(limit,u_z + entry["boost_gain"]*err_z_cm))
                    rc = self._map_xz_to_rc(u_x, u_z, self._compute_depth_u_y())

            settled = ready_to_track or (self.goto_start_hold_s > 0.0 and self.start_hold_accum_s >= self.goto_start_hold_s)
            timeout = self.phase_elapsed_s >= self.goto_start_max_s
            if settled or timeout:
                if timeout and not settled:
                    diagnostic = "entry_timeout"
                self.phase = MissionPhase.TRACKING
                self.phase_elapsed_s = 0.0
                self.wp_idx = self.entry_idx
                self.progress_steps = 0
                self.pid_track_x.reset()
                self.pid_track_z.reset()
                self.x_damper.reset()

        if self.phase == MissionPhase.TRACKING:
            if drone_px is None:
                self._path_samples.clear()
                self._arc_positions.clear()
                self.arc_vx = None
                self.arc_assist_rc = 0.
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
                required_steps = int(round(self.laps * self.num_wp))
                dist_to_start_cm = float(
                    np.linalg.norm(np.array(drone_px) - self.waypoints_px[self.entry_idx]) * self.px2cm
                )
                if self.ref.closed_loop and self.finish_brake_cm > 0.0:
                    if self.progress_steps >= max(10, int(required_steps * 0.80)) and dist_to_start_cm < self.finish_brake_cm:
                        finish_scale = max(self.finish_min_scale, dist_to_start_cm / self.finish_brake_cm)

                eff_scale = err_scale * turn_scale * finish_scale
                ff_x_raw = float(unit_tan[0]) * self.ff_x_rc * eff_scale
                ff_z_raw = float(unit_tan[1]) * self.ff_z_rc * eff_scale
                finish_z_scale = self._finish_z_scale(finish_scale, float(unit_tan[1]))
                if finish_z_scale != finish_scale and finish_scale > 0.:
                    ff_z_raw *= finish_z_scale / finish_scale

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
                adjusted_lead = self._finish_z_lead(lead_z, finish_scale, float(unit_tan[1]))
                finish_lead_delta = adjusted_lead - lead_z
                lead_z = adjusted_lead
                arc_trim = self._arc_trim(drone_px)
                ff_x = ff_x_raw + lead_x + arc_trim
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
                roll_before_preview = u_x
                u_x, descent_blend = self._down_arc(drone_px, u_x, err_x_cm)
                path_x_rc,path_z_rc = self._path_correction(
                    drone_px, nearest_px, span_px is not None and self.depth_valid, repeated)
                u_x += path_x_rc
                u_z += path_z_rc
                damped_z = self._damp_descent(u_z, down_rate, ff_z_raw, err_z_cm)
                correction_rc = u_z-damped_z
                if self.right_entry:
                    valid_entry = span_px is not None and self.depth_valid and not span_issue
                    right_z = self._right_entry(drone_px, damped_z, ff_z_raw, valid_entry)
                    left_x,left_z = self._left_offset(drone_px,valid_entry)
                    right_roll = self._right_roll(drone_px,valid_entry)
                rc = self._map_xz_to_rc(u_x+left_x+right_roll, damped_z+right_z+left_z, self._compute_depth_u_y())

                # Completion check
                if self.ref.closed_loop:
                    finished = (self.progress_steps >= max(10, required_steps - 6)
                                and dist_to_start_cm <= self.finish_tol_cm)
                    if self.trial_circle:
                        # Do not count the final alignment as part of a full turn.
                        if span_px is not None and self.depth_valid and not repeated:
                            self._record_circle_angle(drone_px)
                        complete = self.lap_deg >= self.laps * 360.
                        # Keep following the circle until we return to the
                        # entry zone. Alignment must never count toward 360°.
                        finished = complete and dist_to_start_cm <= self.finish_tol_cm
                        if complete and not finished:
                            diagnostic = "finish_offset"
                    if finished:
                        self.phase = MissionPhase.LAND_ALIGN
                        self.phase_elapsed_s = 0.0
                        self.align_hold_accum_s = 0.0
                        self.pid_track_x.integral = 0.0
                        self.pid_track_z.integral = 0.0
        elif self.phase == MissionPhase.LAND_ALIGN:
            target_px = tuple(self.waypoints_px[self.entry_idx])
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

        if self.depth_enabled and self.depth_gap >= .2:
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
            "diagnostic": diagnostic,
            "lap_deg": self.lap_deg,
            "down_rate_cm_s": down_rate,
            "descent_correction_rc": correction_rc,
            "finish_scale": finish_scale,
            "finish_z_scale": finish_z_scale,
            "finish_lead_delta_rc": finish_lead_delta,
            "right_up_reduction_rc": right_z,
            "right_initial_up_cm_s": -self._right_initial_vz if self._right_initial_vz is not None else None,
            "right_initial_reduction": self._right_ratio,
            "left_offset_x_rc": left_x,
            "left_offset_z_rc": left_z,
            "right_roll_trim_rc": right_roll,
            "lead_x_rc": lead_x,
            "lead_z_rc": lead_z,
            "arc_trim_rc": arc_trim,
            "roll_before_preview_rc": roll_before_preview,
            "descent_blend": descent_blend,
            "path_x_rc": path_x_rc,
            "path_z_rc": path_z_rc,
            "crest_vx_cm_s": self.arc_vx if self.phase == MissionPhase.TRACKING else None,
            "crest_assist_rc": self.arc_assist_rc if self.phase == MissionPhase.TRACKING else 0.,
            "error_speed_scale": err_scale,
            "depth_enabled": self.depth_enabled,
            "field_profile": self.cfg["project"].get("field_profile"),
            "trial": self.cfg["project"].get("trial"),
            "depth_w_px": self.depth_w_ema,
            "depth_ref_w_px": self.depth_ref_w_px,
            "ff_x_rc": self.ff_x_rc,
            "ff_z_rc": self.ff_z_rc,
            "max_x_rc": int(self.rc_limits["max_x"]),
            "max_z_rc": int(self.rc_limits["max_z"]),
        }
