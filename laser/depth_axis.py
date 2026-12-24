"""Single pitch loop for the laser course. No dependency on a driver or SIM state.

Positive Y points from camera to board. A fixed optical scale converts front
span into apparent cm relative to H. The launch-to-H transition moves the
setpoint, never the measurement. The motion model is a prior, not odometry.
"""
from collections import deque
from math import exp, isfinite, sqrt
from statistics import median

from landing_motion import clip


def ramp(x):
    return max(0., min(1., x))


class DepthAxis:
    def __init__(self, r, cfg):
        self.back_limit = r.depth.depth_max_rc
        self.depth = r.deck_depth
        self.scale = r.pad.scale
        self.product = self.scale * self.depth
        self.plane_ref = self.product / r.c.nominal
        self.launch = None
        self.ready = False
        # Unit steady velocity gain for this course. Predict the velocity
        # response of *past integer RC*, including its remaining acceleration.
        _, self.a1, self.a0 = cfg["lab1_lab3_reference"]["Gy_den"]
        self.velocity = self.accel = 0.
        self.y = self.bias = self.u = 0.
        self.p, self.cross, self.var = 49., 0., 64.
        self.last = self.good_at = None
        self.rear_s = 0.
        self.widths = deque(maxlen=3)

    def projection_ref(self, mix):
        # Keep optical projection anchored to the nominal plane, even with
        # an off-centre H. Early projection retains ascent-relative depth.
        return self.launch + mix * (self.plane_ref - self.launch)

    def predict(self, dt, sent):
        # State = apparent depth and residual drift. A decaying drift prior
        # lets the light leg reverse the sign acquired during the red leg.
        alpha = exp(-dt / 2.4)
        self.accel += dt * (self.a0 * (sent - self.velocity) - self.a1 * self.accel)
        self.velocity += dt * self.accel
        self.y += dt * (self.velocity + self.bias)
        self.bias *= alpha
        self.p += dt * (2 * self.cross + dt * self.var + 8.)
        self.cross = alpha * (self.cross + dt * self.var)
        self.var = alpha * alpha * self.var + 115. * dt

    def correct(self, observation, noise, log):
        # One innovation per frame. Width and guard come from the same
        # image, so never multiply them as independent likelihoods.
        residual = observation - self.y
        s = self.p + noise * noise
        innovation = clip(residual, 1.8 * sqrt(s))
        ky, kb = self.p / s, self.cross / s
        self.y += ky * innovation
        self.bias = clip(self.bias + kb * innovation, 19.)
        self.var -= kb * self.cross
        self.cross *= 1. - ky
        self.p *= 1. - ky
        log.axis_meas = observation
        log.axis_innovation = residual

    def measurement(self, r, width):
        log = r.pad.log
        self.widths.append(width)
        w = median(self.widths)
        obs = self.product / w - self.depth
        # One px is roughly 7 cm. Inflate for correlation, oblique views
        # and quantisation. A recovered width encodes direction only.
        noise = max(6., 1.30 * self.product / (w * w))
        if r.depth.width_mode == "recover":
            log.axis_mode = "bound"
            bound = max(obs, self.y) if w < self.scale else min(obs, self.y)
            return bound, 2. * noise
        log.axis_mode = "span"
        if not r.pad.ready or r.pos is None or log.pad_raw_y is None:
            return obs, noise
        # Near D a lit H can corrupt the silhouette. Use a second colour
        # extraction as a bounded adjustment of this same observation.
        height = -r.pos[1]
        low = ramp((95. - height) / 30.)
        red = log.pad_red_px
        if red and abs(red - w) < 2.5:
            obs += .35 * low * clip(self.product / red - self.depth - obs, 9.)
        guard = log.pad_guard_y
        if guard is not None and height < 60.:
            # T2 guard matching aliases at steep angles. Fuse only near the
            # measured view, and soften a contradictory or poor match.
            weight = .80 * ramp((60. - height) / 13.) * ramp((log.pad_quality - .57) / .15)
            weight *= ramp((34. - abs(guard - obs)) / 17.)
            log.pad_weight = weight
            log.pad_active_y = guard
            if weight > 0:
                obs += weight * clip(guard - obs, 17.)
                noise *= 1. - .28 * weight
                log.axis_mode = "guard"
                r.pad.uses += 1
        return obs, noise

    def update(self, r, t, dt, span, mix):
        d, log = r.depth, r.pad.log
        if not self.ready:
            if not d.depth_ref_w_px:
                # Same initial reference acquisition as the legacy profiles.
                d._update_field_depth(span, dt)
                d.depth_output = 0.
                if not d.depth_ref_w_px:
                    return
            self.launch = r.ascent_width = d.depth_ref_w_px
            self.y = self.product / self.launch - self.depth
            self.ready = True
        elapsed = dt if self.last is None else max(.0, t - self.last)
        self.last = t
        if elapsed > .15:
            # The camera loop emits neutral RC after a gap. Do not continue
            # integrating the previous pitch as if it were still being sent.
            self.velocity = self.accel = self.bias = self.u = 0.
            self.p, self.cross, self.var = 64., 0., 64.
            self.widths.clear()
        else:
            self.predict(min(.1, elapsed), r.rc[1])
        d.depth_ref_w_px = self.launch + mix * (self.scale - self.launch)
        target = self.product / d.depth_ref_w_px - self.depth
        valid = span is not None and isfinite(span) and span > 0 and r.last_valid
        d.depth_valid = valid
        if valid:
            self.good_at = t
            obs, noise = self.measurement(r, span)
            self.correct(obs, noise, log)
        else:
            log.axis_mode = "missing"
            self.widths.clear()
            if self.good_at is None or t - self.good_at > .2:
                self.bias = 0.
                self.cross = 0.
        self.y = clip(self.y, .40 * self.depth)
        d.depth_w_ema = self.product / (self.depth + self.y)
        log.axis_y = self.y
        log.axis_bias, log.axis_sigma = self.bias, sqrt(max(0., self.p))
        log.axis_speed, log.axis_acc = self.velocity + log.axis_bias, self.accel
        # The original reserve permission always uses the untrimmed error.
        nominal_error = self.y - target
        if r.tune.landing_y:
            target += r.landing_motion.depth_target(r,t,dt,valid)
        log.axis_target = target
        forward = d.depth_max_rc
        error = self.y - target
        # Grant the extra rearward authority only on sustained boardward error.
        rear = r.phase in ("GUIDE", "ALIGN") and valid and nominal_error > 5.
        self.rear_s = self.rear_s + min(.1, dt) if rear else 0.
        back = r.tune.back_limit if self.rear_s >= .25 else forward
        self.back_limit = back
        ff = -clip(log.axis_bias, 13.)
        # With nominal Gy the unbounded characteristic polynomial is
        # s^3 + 4.2 s^2 + 8.4 s + 5.6. Account for acceleration already
        # queued in the plant when approaching D from either direction.
        request = -1.40 * error - 1.10 * log.axis_speed - .45 * self.accel + ff
        log.axis_request, log.axis_ff = request, ff
        demand = max(-back, min(forward, request))
        self.u += clip(demand - self.u, d.depth_slew * min(.1, dt))
        self.u = max(-back, min(forward, self.u)) if valid and d.depth_enabled else 0.
        d.depth_output = self.u
