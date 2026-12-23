"""Predictive square controller with right-edge entry."""
from collections import deque
import math
from typing import Dict, Any, List, Optional, Tuple
import numpy as np

from pid_controller import BiquadCompensator, PIDFController, PIDFParams
from mission_manager import MissionPhase
from square_predict import PredictiveSquare
from square_track import SceneReference


class MissionManager:
    """Track four legs predictively, then align for landing using PIDF."""

    # Retained for scripts reading legacy sessions. Diagnostics never set this.
    abort_reason = ""

    def __init__(self, cfg: Dict[str, Any], ref: SceneReference, px2cm: float):
        self.cfg = cfg
        self.px2cm = float(px2cm)

        tcfg = cfg["vision_track"]
        self.finish_tol_cm = float(tcfg.get("finish_tolerance_cm", 16.0))

        ccfg = cfg["controller"]
        self.pid_track_x = PIDFController(PIDFParams.from_dict(ccfg["track_pid"]["x"]))
        self.pid_track_z = PIDFController(PIDFParams.from_dict(ccfg["track_pid"]["z"]))
        self.x_damper = BiquadCompensator.from_dict(ccfg.get("x_damping_filter"))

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
        predictor = ccfg["square"]["predict"]
        self.pitch_lead = predictor.get("pitch_lead",0.)
        self.bottom_pitch_lead = predictor.get("bottom_pitch_lead",0.)
        self.width_confirmed = False
        self.climb_entry = predictor.get("climb_entry",False)
        self.width_votes = deque(maxlen=3)
        self.width_mode = "pending"
        self.pose_fresh = False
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
        self.align_hold_accum_s = 0.0
        self.depth_ref_samples: List[float] = []
        self.depth_ref_w_px: Optional[float] = self.depth_ref_manual if self.depth_ref_manual > 0 else None
        self.depth_w_ema: Optional[float] = None
        self.waypoints_px = ref.waypoints_px
        self.ascent_samples = deque(maxlen=16)
        self.ascent_ref = None
        # The waypoint list retains its bottom-centred storage order.
        side = len(self.waypoints_px)//4
        self.entry_choices = side//2 + np.arange(side//2+1)
        right = self.waypoints_px[self.entry_choices]*self.px2cm
        self.default_entry = int(self.entry_choices[np.argmin(abs(right[:,1]+80.))])
        self.entry_idx = self.default_entry
        self.square = PredictiveSquare(ref.corners_px*self.px2cm, ccfg["square"], self.rc_limits)

    def observe_ascent(self, width, tof, fresh, pending):
        """Acquire a reference while the SDK is busy. Never send a command here."""
        if self.phase != MissionPhase.WAIT_START:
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
            # Keep 16 fresh samples. Four isolated silhouette errors need
            # not postpone a stable median throughout an otherwise good climb.
            consensus = (self.climb_entry and
                         sum(abs(w-ref)<=.035*ref for w in self.ascent_samples)>=12)
            if consensus or np.ptp(np.percentile(self.ascent_samples,[10,90])) <= .06*ref:
                self.ascent_ref = ref

    def start_mission(self) -> None:
        self.square.reset()
        self.width_votes.clear()
        self.width_mode = "pending"
        self.entry_idx = self.default_entry
        self.drift_s = 0.
        if self.takeoff_hover_s <= 0.0:
            self.phase = MissionPhase.TRACKING
        else:
            self.phase = MissionPhase.TAKEOFF_HOVER
        self.phase_elapsed_s = 0.0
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
        if self.ascent_ref is not None and self.depth_ref_w_px is None:
            self.depth_ref_w_px = self.ascent_ref
            self.ascent_ref = None
            self.ascent_samples.clear()
        self.pid_track_x.reset()
        self.pid_track_z.reset()
        self.x_damper.reset()

    def trigger_land(self) -> None:
        self.phase = MissionPhase.LANDED
        self.phase_elapsed_s = 0.0

    def _reset_depth_predictor(self):
        self.fast_samples = deque(maxlen=3)
        self.width_history = deque(maxlen=64)
        self.width_clock = 0.
        self.control_width = None
        self.width_rate = self.depth_target = self.bottom_advance = 0.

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

    def _verified_width(self, width, corroborated):
        """Keep the ascent reference. Outside its calibrated range use only
        the sign of a sustained excursion, never a new absolute distance."""
        ref = self.depth_ref_w_px
        if width is None or not math.isfinite(width) or width < 12:
            self.width_votes.clear()
            self.width_mode = "missing"
            return None
        if not ref or .80*ref <= width <= 1.20*ref:
            self.width_votes.clear()
            self.width_mode = "normal"
            return width
        ratio = width/ref
        self.width_mode = "unverified"
        if not corroborated or not .65<=ratio<=1.55:
            self.width_votes.clear()
            return None
        self.width_votes.append(ratio)
        if len(self.width_votes)<3 or max(self.width_votes)-min(self.width_votes)>.085:
            return None
        self.width_mode = "recover"
        return ref*(1.20 if ratio>1 else .80)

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
        if self.pitch_lead and self.width_mode=="normal":
            # Account for pitch latency without reversing on a single width step.
            advance = self.pitch_lead*self.width_rate/ref
            advance = float(np.clip(advance,-.032,.032))
            # Bottom leg only, with a fresh matching silhouette. Lead a growing
            # deviation in either direction. Never change the reference or limits.
            if (self.bottom_pitch_lead and self.phase == MissionPhase.TRACKING
                    and self.square.leg == 3 and self.width_confirmed
                    and abs(error)>self.depth_deadband and self.width_rate*error>0):
                self.bottom_advance = float(np.clip(
                    self.bottom_pitch_lead*self.width_rate/ref, -.016, .016))
            error += advance + self.bottom_advance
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

    def step(
        self,
        dt: float,
        drone_px: Optional[Tuple[float, float]],
        span_px: Optional[float] = None,
        repeated: bool = False,
        span_issue: str = "",
        width_confirmed: bool = False,
    ) -> Dict[str, Any]:
        """Advance state machine by dt and compute RC commands + telemetry."""
        self.bottom_advance = 0.
        self.width_confirmed = width_confirmed and not repeated
        self.square.metrics["square_sample"] = 0
        self.phase_elapsed_s += dt
        rc = (0, 0, 0, 0)
        target_px: Optional[Tuple[float, float]] = None
        nearest_px: Optional[Tuple[float, float]] = None
        err_x_cm = 0.0
        err_z_cm = 0.0
        err_radial_cm = 0.0
        should_land = False
        diagnostic = ""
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
                "max_x_rc": int(self.rc_limits["max_x"]),
                "max_z_rc": int(self.rc_limits["max_z"]),
            }

        # Collect depth reference samples immediately once airborne until locked (no wasted hover delay)
        pose_ok = drone_px is not None and span_issue not in (
            "tracking_lost","camera_stale","telemetry_stale")
        self.pose_fresh = pose_ok and not repeated
        if not repeated:
            if dt>.15:
                self.width_votes.clear()
            span_px = self._verified_width(span_px if pose_ok else None,width_confirmed)
        self._field_feedback(span_px, dt, repeated)
        if self.width_mode=="recover":
            diagnostic = "depth_recovery"
        elif self.depth_gap >= 1.:
            diagnostic = span_issue or "width_lost"
        elif self.drift_s >= 1.5:
            diagnostic = "persistent_scale_error"
        elif self.saturation_s >= 2.5:
            diagnostic = "pitch_saturated"

        # Use fall-through transitions (TAKEOFF_HOVER -> TRACKING) for zero-frame latency
        if self.phase == MissionPhase.TAKEOFF_HOVER:
            waiting_for_width = self.depth_enabled and not self.depth_valid
            if waiting_for_width and self.phase_elapsed_s >= 2.0:
                diagnostic = span_issue or "width_reference"
            # Stay neutral while acquiring the initial reference. The same
            # hover can resume on fresh observations, even after a long gap.
            if not waiting_for_width and self.phase_elapsed_s >= self.takeoff_hover_s:
                self.phase_elapsed_s = 0.0
                self.pid_track_x.reset()
                self.pid_track_z.reset()
                self.phase = MissionPhase.TRACKING

        if self.phase == MissionPhase.TRACKING:
            # A valid centroid remains useful on the last trusted plane even
            # when silhouette width is unavailable. Never advance on a coast.
            fresh = self.pose_fresh
            if not pose_ok:
                drone_px = None
            if self.square.goal is None and fresh and drone_px is not None:
                right = self.waypoints_px[self.entry_choices]
                self.entry_idx = int(self.entry_choices[np.argmin(np.linalg.norm(right-drone_px,axis=1))])
            entry = self.waypoints_px[self.entry_idx]*self.px2cm
            point = np.asarray(drone_px)*self.px2cm if drone_px is not None else None
            result = self.square.update(point, dt, fresh, entry)
            if result is not None:
                foot, err_radial_cm, desired, (u_x, u_z) = result
                nearest_px = tuple(foot/self.px2cm)
                target_px = tuple(desired/self.px2cm)
                err_x_cm, err_z_cm = desired-point
                rc = self._map_xz_to_rc(u_x, u_z, self._compute_depth_u_y())
                if fresh and self.square.complete:
                    finish = self.square.anchor
                    if np.linalg.norm(point-finish) <= self.finish_tol_cm:
                        self.phase = MissionPhase.LAND_ALIGN
                        self.phase_elapsed_s = 0.0
                        self.align_hold_accum_s = 0.0
                        self.pid_track_x.integral = 0.0
                        self.pid_track_z.integral = 0.0
                    else:
                        diagnostic = "finish_offset"
        elif self.phase == MissionPhase.LAND_ALIGN:
            target_px = tuple(self.square.anchor/self.px2cm)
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

        if not pose_ok:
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
            **self.square.metrics,
            "depth_enabled": self.depth_enabled,
            "field_profile": self.cfg["project"].get("field_profile"),
            "trial": self.cfg["project"].get("trial"),
            "depth_w_px": self.depth_w_ema,
            "depth_ref_w_px": self.depth_ref_w_px,
            "max_x_rc": int(self.rc_limits["max_x"]),
            "max_z_rc": int(self.rc_limits["max_z"]),
        }
