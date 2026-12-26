"""Single pitch loop for the laser course. No dependency on a driver or SIM state.

Positive Y points from camera to board. A fixed optical scale converts front
span into apparent cm relative to H. The launch-to-H transition moves the
setpoint, never the measurement. The motion model is a prior, not odometry.
"""
from collections import deque
from math import exp, isfinite, sqrt
from statistics import median

import numpy as np

from landing_motion import clip


def ramp(x):
    return max(0., min(1., x))


FOCAL_PX = 968.             # StreamCam at 1280 px, same value as geometry.focal_px of the lap program


def size_at_nominal(c, drone_cm, old):
    """Width of the drone in the picture [px] when it is body_board (65 cm) from the board.

    Until L67 this was one number from an earlier room (55.65 px) times the size of the board in the picture. Side videos
    of 2026-12-25: the drone was 30-45 cm nearer to the camera than the program believed, on the whole route. The width of
    the drone from range finder and picture is 17.85 +- 0.12 cm in 45 flights, both drones, four camera places.
    """
    x, y = c.roi[:2]
    full = np.array([[1, 0, x], [0, 1, y], [0, 0, 1.]]) @ c.matrix
    rays = np.linalg.inv(np.array([[FOCAL_PX, 0, 640.], [0, FOCAL_PX, 360.], [0, 0, 1.]])) @ full
    a, b, t = rays.T
    rays = rays * 2. / (np.linalg.norm(a) + np.linalg.norm(b))
    a, b, t = rays.T
    distance = abs(np.linalg.solve(np.c_[a, b, np.cross(a, b)], t)[2])
    if not 330. < distance < 600.:
        return old
    # Never far from the old value: a wrong board calibration must not send the drone to the board
    return float(np.clip(FOCAL_PX * drone_cm / (distance - c.gap_cm), .84 * old, 1.03 * old))


class DepthAxis:
    LAUNCH = -7.            # launch place: 72 cm from the board, the course is flown at 65 cm
    BIAS, COUNTER = 19., 13.  # largest drift that is estimated, and that the pitch command cancels [cm/s]

    def __init__(self, r, cfg):
        self.back_limit = r.depth.depth_max_rc
        self.depth = r.deck_depth
        self.scale = r.pad.scale
        self.product = self.scale * self.depth
        self.plane_ref = self.product / r.c.nominal
        self.launch = None
        self.absolute = bool(r.tune.drone_cm)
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
        self.push = 0.

    def projection_ref(self, mix):
        # Keep optical projection anchored to the nominal plane, even with
        # an off-centre H. Early projection retains ascent-relative depth.
        return self.plane_ref if self.absolute else self.launch + mix * (self.plane_ref - self.launch)

    def expected(self, r):
        # Drift that comes back in every flight (26 of them, 2026-12-25), known from the
        # direction of flight. Commands lead the motion, as the pitch response needs.
        first, left, down, hover = r.depth_push
        if r.phase == "LEFT":
            return first * ramp(-r.rc[0] / 30.)
        if r.phase == "GUIDE" and r.pos is not None:
            # The push of the descent is gone about 90 cm above the floor
            height = -r.pos[1]
            falling = ramp(-r.rc[2] / 50.)
            level = ramp((height - 140.) / 30.) * (1. - falling)
            return down * falling * ramp((height - 95.) / 40.) + left * ramp(-r.rc[0] / 30.) * level
        return hover if r.phase == "ALIGN" else 0.

    def predict(self, dt, sent):
        # State = apparent depth and residual drift. A decaying drift prior
        # lets the light leg reverse the sign acquired during the red leg.
        alpha = exp(-dt / 2.4)
        self.accel += dt * (self.a0 * (sent - self.velocity) - self.a1 * self.accel)
        self.velocity += dt * self.accel
        self.y += dt * (self.velocity + self.bias + self.push)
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
        self.bias = clip(self.bias + kb * innovation, self.BIAS)
        self.var -= kb * self.cross
        self.cross *= 1. - ky
        self.p *= 1. - ky
        log.axis_meas = observation
        log.axis_innovation = residual

    def measurement(self, r, width):
        log = r.pad.log
        self.widths.append(width)
        w = median(self.widths)
        product = self.product
        if self.absolute and r.pos is not None:
            product *= 1. + r.tune.far_side_growth * ramp((-r.pos[0] - 30.) / 40.)
        obs = product / w - self.depth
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
            obs += .35 * low * clip(product / red - self.depth - obs, 9.)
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
        # For L70 with auto-detected platform depth, y=0 is the real platform while y=nominal_y is 65 cm from the board.
        nominal_y = (r.c.nominal - self.depth) if r.tune.auto_camera_pose else 0.
        if not self.ready:
            if not d.depth_ref_w_px:
                # Same initial reference acquisition as the legacy profiles.
                d._update_field_depth(span, dt)
                d.depth_output = 0.
                if not d.depth_ref_w_px:
                    return
            self.launch = r.ascent_width = d.depth_ref_w_px
            # The launch width is uncertain by 2 px (15 cm). The launch place, 72 cm from the board, is known better.
            self.y = (nominal_y + self.LAUNCH) if self.absolute else self.product / self.launch - self.depth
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
            expected = self.expected(r) if r.depth_push else 0.
            self.push += (expected - self.push) * min(1., elapsed / .4)
            self.predict(min(.1, elapsed), r.rc[1])
        d.depth_ref_w_px = self.launch + mix * (self.scale - self.launch)
        target = self.product / d.depth_ref_w_px - self.depth
        if self.absolute:
            # Stay at the distance of the launch place on the first bars, they push the drone to the board.
            # When the platform is not at 65 cm (L70), stay at 65 cm on the red course and glide smoothly to the pad in GUIDE.
            d.depth_ref_w_px = self.scale
            if r.tune.auto_camera_pose and abs(nominal_y) > 0.1:
                if r.phase == "ALIGN":
                    plane_offset = 0.
                elif r.phase == "GUIDE":
                    h_now = -r.pos[1] if r.pos is not None else 200.
                    plane_offset = nominal_y * ramp((h_now - 90.) / 120.)
                else:
                    plane_offset = nominal_y
            else:
                plane_offset = 0.
            target = plane_offset + self.LAUNCH * (1. - mix)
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
        # Bias in the log = all of the drift, expected part included
        log.axis_bias, log.axis_sigma = self.bias + self.push, sqrt(max(0., self.p))
        log.axis_speed, log.axis_acc = self.velocity + log.axis_bias, self.accel
        # The original reserve permission always uses the untrimmed error.
        nominal_error = self.y - target
        if r.tune.landing_y:
            target += r.landing_motion.depth_target(r,t,dt,valid)
        if r.edges:
            target += r.edges.update(r,t,dt)
        log.axis_target = target
        error = self.y - target
        back, forward, slew = self.limits(r, dt, valid, nominal_error, error)
        ff = -clip(log.axis_bias, self.COUNTER)
        if r.depth_push:
            ff = -clip(self.bias + self.expected(r), 18.)
        # With nominal Gy the unbounded characteristic polynomial is
        # s^3 + 4.2 s^2 + 8.4 s + 5.6. Account for acceleration already
        # queued in the plant when approaching D from either direction.
        request = -1.40 * error - 1.10 * log.axis_speed - .45 * self.accel + ff
        log.axis_request, log.axis_ff = request, ff
        demand = max(-back, min(forward, request))
        self.u += clip(demand - self.u, slew * min(.1, dt))
        self.u = max(-back, min(forward, self.u)) if valid and d.depth_enabled else 0.
        d.depth_output = self.u

    def limits(self, r, dt, valid, nominal_error, error):
        """Largest pitch command away from the board and to the board, and how fast it may change."""
        d = r.depth
        forward = d.depth_max_rc
        # Grant the extra rearward authority only on sustained boardward error.
        rear = r.phase in ("GUIDE", "ALIGN") and valid and nominal_error > 5.
        self.rear_s = self.rear_s + min(.1, dt) if rear else 0.
        back = r.tune.back_limit if self.rear_s >= .25 else forward
        slew = d.depth_slew
        if r.tune.pitch_back:
            back, slew = r.tune.pitch_back, r.tune.pitch_slew
            if r.phase in ("GUIDE", "ALIGN"):
                forward = r.tune.pitch_forward
        self.back_limit = back
        return back, forward, slew


class WideDepthAxis(DepthAxis):
    """L69: the distance control keeps working when the drone is far from where it should be.

    Until L68 a drone more than 20 percent nearer to the camera than planned was treated as a picture error: the pitch
    command stayed at 14 of 100 and then became 0. Flight 212733 (open window) was blown 1.5 m to the camera like that.
    In 38,600 frames of 2026-12-25 the width was wrong 26 times, nearly always for a single frame. So believe it as long
    as it changes no faster than a drone can fly, and use more pitch the farther the drone is from its place.
    """
    BIAS, COUNTER = 34., 28.
    NEAR = (30., 24.)       # away from the board, to the board: as L68 between B and the platform
    FULL = 48.
    JUMP, OPEN = .10, .30   # a width may differ from the expected one by this part, and by so much more every second without one

    def __init__(self, r, cfg):
        super().__init__(r, cfg)
        self.seen_at = None

    def gate(self, r, t, width):
        """The measured width, or None when the drone cannot have moved so fast."""
        d = r.depth
        ok = width is not None and isfinite(width) and 12. <= width <= 130. and r.last_valid
        if ok and self.ready:
            expected = self.product / (self.depth + self.y)
            blind = 0. if self.seen_at is None else t - self.seen_at
            ok = abs(width / expected - 1.) <= self.JUMP + self.OPEN * blind
        d.width_mode = "normal" if ok else "missing"
        if not ok:
            return None
        self.seen_at = t
        return width

    def limits(self, r, dt, valid, nominal_error, error):
        far = ramp((abs(error) - 7.) / 13.)
        back, forward = self.NEAR
        if error > 0.:
            back += far * (self.FULL - back)
        else:
            forward += far * (self.FULL - forward)
        self.back_limit = back
        return back, forward, r.tune.pitch_slew * (1. + far)
