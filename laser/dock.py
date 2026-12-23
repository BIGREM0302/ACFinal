"""Pitch-only experiments. Neither geometry nor landing criteria are modified."""
from collections import deque
from math import copysign, exp
from statistics import median


def clip(x, limit):
    return min(limit, max(-limit, x))


class Dock:
    def __init__(self, tune, standard):
        self.tune = tune
        self.standard = standard
        self.history = deque(maxlen=100)
        self.reset()

    def reset(self):
        self.history.clear()
        self.rate = self.trim = self.small_s = self.reserve = 0.
        self.back_limit = self.standard

    def apply(self, d, t, dt, previous, sent, aligning):
        if (not d.depth_valid or not d.depth_enabled or d.width_mode != "normal"
                or d.control_width is None or not d.depth_ref_w_px):
            self.reset()
            return
        h = self.history
        if h and not 0 < t-h[-1][0] <= .14:
            self.reset()
        ref = d.depth_ref_w_px
        width = d.control_width
        h.append((t, width, sent))
        while h and t-h[0][0] > 1.55:
            h.popleft()
        # Keep the more restrictive boardward limit. Only a sustained small
        # silhouette can unlock additional pitch away from the board.
        err = width-ref
        threshold = -.25 if self.small_s >= .25 else -.85
        self.small_s = self.small_s + min(.1, dt) if err < threshold else 0.
        self.back_limit = self.tune.back_limit if self.small_s >= .25 else self.standard
        if not (self.tune.drift_trim or self.tune.damping or self.tune.back_limit > self.standard):
            return

        now = [w for s,w,_ in h if t-s < .16]
        past = [w for s,w,_ in h if .47 <= t-s < .63]
        if min(len(now), len(past)) >= 3:
            delta = median(now)-median(past)
            rate = copysign(max(0., abs(delta)-.25), delta)/.47
            self.rate += (1-exp(-dt/.12))*(clip(rate, 5.)-self.rate)
        if self.tune.drift_trim:
            # Estimate constant opposing input from the delayed command and
            # change of *measured* span, never the moving reference. One pixel
            # near D corresponds to about 6.5 cm. Bound this noisy estimate.
            prior = [w for s,w,_ in h if .93 <= t-s < 1.09]
            commands = [u for s,_,u in h if .62 <= t-s <= 1.55]
            if min(len(now), len(prior)) >= 3 and len(commands)>=14:
                est = sum(commands)/len(commands) + (median(now)-median(prior))*5.8/.93
                self.trim += (1-exp(-dt/.95))*(clip(est, 17.)-self.trim)

        lead = clip(.62*self.rate, 1.8) if self.tune.damping else clip(d.pitch_lead*d.width_rate, .032*ref)
        error = (err+lead)/ref
        p = d.depth_kp*copysign(max(0., abs(error)-d.depth_deadband), error)
        # Replace the integral as the drift estimate warms up. Do not add
        # two independent corrections for the same disturbance.
        mix = min(1., max(0., (t-h[0][0]-1.)/.5)) if self.tune.drift_trim else 0.
        target = p + (1-mix)*d.depth_bias + mix*self.trim
        # A small signed reserve for drift after the SDK takes over. Do not
        # bias camera-side cases, change the observer or send RC after LAND.
        if aligning:
            self.reserve = self.tune.landing_reserve*min(1.,max(0.,(-self.trim-6.)/6.))
        d.depth_target = min(self.standard, max(-self.back_limit, target-self.reserve))
        d.depth_output = previous + clip(d.depth_target-previous, d.depth_slew*min(.1, dt))
