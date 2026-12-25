"""Bounded landing setpoints for L63 and L65. No phase or LAND decisions here.

Camera right is +X, toward the board is +Y and downward is +Z. Predict
movement after neutralising RC from the measured closing speed, pending
motion and the load the controller has been holding against. Never use
post-LAND data online. All state belongs to one flight.
"""
from collections import deque
from math import exp, isfinite
from statistics import median


def clip(x, limit):
    return min(limit, max(-limit, x))


def ramp(x):
    return min(1., max(0., x))


def held_load(drift, motor):
    # A drift estimate on its own can be residual attitude/vision bias.
    # Only count the part the delayed motor response is actively resisting.
    if drift * motor >= 0.:
        return 0.
    return clip(drift, abs(motor))


class LandingMotion:
    def __init__(self):
        self.guard = deque(maxlen=25)
        self.x_time = self.y_time = None
        self.x_trim = self.y_trim = 0.

    def horizontal(self, race, t, dt, x, z):
        ax = race.axes[0]
        log = race.pad.log
        if self.x_time is None or not 0. < t - self.x_time < .14:
            self.x_trim = 0.
        self.x_time = t
        # pred_v includes commands still travelling through the roll delay.
        # Positive drift with sustained negative roll can reappear at LAND,
        # even if the body is nearly stationary at the handoff.
        held = held_load(ax.drift, ax.speed)
        coast = .33 * clip(ax.velocity, 9.) + .15 * clip(ax.pred_v, 9.) + .32 * clip(held, 10.)
        log.landing_coast_x = coast
        offset = x - race.D[0]
        projected = offset + coast
        # Only correct supported rightward travel. A leftward return with
        # enough room, or an already left-of-H projected landing, cancels it.
        start = (ramp((34. - (race.c.C[1] - z)) / 20.) if race.tune.quick_pad
                 else ramp((t - race.events["ALIGN"]) / .32))
        active = start * ramp((9. - abs(offset)) / 4.)
        # A fast return from the left may already have opposite roll
        # queued. Don't turn it around early solely on optical speed.
        support = max(ramp((held - 1.5) / 2.5), ramp((offset + .3) / 1.8),
                      ramp((ax.pred_v - 1.) / 3.) * ramp((offset + 2.) / 2.))
        amount = active * support * ramp((projected + .35) / 2.) * min(2.6, max(0., coast - .30))
        self.x_trim += (1. - exp(-dt / .15)) * (amount - self.x_trim)
        log.landing_x_shift = -self.x_trim
        if race.phase == "GUIDE":
            current = race.goal[0] - race.c.C[0]
            log.landing_x_shift = clip(current - self.x_trim, 4.) - current
        race.goal[0] += log.landing_x_shift

    def guard_rate(self, log, t, height):
        # The T2 match changes with viewpoint. Only use its *change* close
        # to the calibrated view. The absolute guard estimate is already
        # part of the main optical update.
        q = self.guard
        if (height > 54. or log.pad_guard_y is None or not isfinite(log.pad_guard_y)
                or (log.pad_quality or 0.) < .60 or log.pad_weight < .12):
            q.clear()
            return None
        if q and not 0. < t - q[-1][0] <= .12:
            q.clear()
        q.append((t, log.pad_guard_y))
        while q and t - q[0][0] > .48:
            q.popleft()
        if len(q) < 8 or t - q[0][0] < .34:
            return None
        before = list(q)[:4]
        after = list(q)[-4:]
        change = median(y for _,y in after) - median(y for _,y in before)
        duration = median(ts for ts,_ in after) - median(ts for ts,_ in before)
        return clip(change / max(.15, duration), 12.)

    def depth_target(self, race, t, dt, valid):
        log = race.pad.log
        if self.y_time is None or not 0. < t - self.y_time < .14:
            self.y_trim = 0.
            self.guard.clear()
        self.y_time = t
        # X/Z here uses the previous depth projection. Check the last
        # confirmed aim together with the current measured position.
        # L65 starts to brake only on a *confirmed* final C approach.
        approach = (race.tune.quick_pad and race.phase == "GUIDE" and race.approach
                    and race.guide.finished and race.pos is not None
                    and 0 < race.c.C[1] - race.pos[1] < 34
                    and abs(race.pos[0] - race.c.C[0]) < 8)
        if (not valid or not race.pad.ready or race.depth.width_mode != "normal"
                or race.pos is None or (race.phase != "ALIGN" and not approach)):
            self.guard.clear()
            self.y_trim = 0.
            return 0.
        h = -race.pos[1]
        rate = self.guard_rate(log, t, h)
        log.landing_guard_rate = rate
        hold = held_load(log.axis_bias, race.axis.velocity)
        speed = clip(log.axis_speed + .14 * log.axis_acc, 11.)
        coast = .33 * speed + .32 * clip(hold, 10.)
        # Weak corroboration only. A conflicting guard slope must not
        # independently reverse the correction direction.
        if rate is not None and rate * coast > 0:
            coast += .10 * rate
        log.landing_coast_y = coast
        error = log.axis_y
        # Allow either sign, but avoid fighting a correction still needed
        # from far away. Preserve L61's full return authority on large errors.
        agreement = 1. if error * coast >= 0. else ramp((4. - abs(error)) / 3.)
        active = ramp((15. - abs(error)) / 7.)
        approach_gain = ramp((99. - h) / 41.) if race.tune.quick_pad else ramp((72. - h) / 19.)
        desired = -clip(coast, 2.6) * agreement * active * approach_gain
        # Fast return from a large depth error. Integrating Gy to rest
        # gives (v' + a1*v)/a0 plus the area of RC ramping to zero.
        # Keep the same slew and RC bounds. Only bias the aim if the
        # pending travel actually threatens to carry us through H.
        axis = race.axis
        if axis.u * error < 0. and log.axis_speed * error < 0.:
            tail = ((axis.accel + axis.a1 * axis.velocity) / axis.a0
                    + .5 * axis.u * abs(axis.u) / race.depth.depth_slew)
            if tail * error < 0.:
                near = ramp((abs(tail) + 5. - abs(error)) / 6.)
                # A sustained opposing load spends some of that stopping
                # distance. Don't lift pitch early on a slow loaded return.
                fast = ramp((abs(log.axis_speed) - .5 * abs(hold) - 8.) / 5.)
                early = near * fast * ramp((abs(error) - 3.) / 5.)
                desired += early * (clip(-tail, 2.6) - desired)
        self.y_trim += (1. - exp(-dt / .16)) * (desired - self.y_trim)
        log.landing_y_shift = self.y_trim
        return self.y_trim

    @staticmethod
    def descent_limit(race, z):
        # Spend less time approaching the same hover height. Return to the
        # existing speed cap before the predicted stop and overcome a slow
        # final descent only when both measured/predicted positions are high.
        ax = race.axes[1]
        remaining = race.goal[1] - max(z, ax.position)
        speed = race.tune.dock_speed + 6. * ramp((remaining - 10.) / 11.)
        slow = ramp((16. - ax.velocity) / 10.) * ramp((28. - ax.pred_v) / 8.)
        high = ramp((remaining - 1.8) / 2.4) * ramp((race.goal[1] - z - 3.) / 4.)
        race.pad.log.landing_z_lead = 2. * slow * high
        race.pad.log.landing_speed_limit = speed
        return speed
