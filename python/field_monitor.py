"""R423 live flight monitor and airborne timing estimates, independent of the PID."""
from collections import deque
import math
from statistics import median


class DescentMonitor:
    def __init__(self, bottom_px, px2cm):
        self.bottom_px = bottom_px
        self.scale = px2cm
        self.history = deque()
        self.below_s = 0.
        self.reason = ""  # First observation for legacy offline reports.

    def check(self, now, state, center, throttle):
        """Label the measured descent interval for the HUD and log only.

        Only called after control starts. ToF and the external
        camera must agree. h alone varied by tens of cm at the same height.
        """
        tof = state.get("tof",0)
        if (center is None or state.get("state_age_ms",math.inf) > 500 or
                not 0 < tof < 500 or not math.isfinite(center[1])):
            self.history.clear()
            self.below_s = 0.
            return ""
        y = center[1]
        dt = now-self.history[-1][0] if self.history else 0.
        if dt > .15:
            self.history.clear()
            self.below_s = dt = 0.
        self.history.append((now, tof, y, throttle))
        while now-self.history[0][0] > .45:
            self.history.popleft()
        if tof <= 40 and (y-self.bottom_px)*self.scale > 15:
            self.below_s += dt
            if self.below_s >= .10:
                self.reason = self.reason or "unexpected_low_altitude"
                return "unexpected_low_altitude"
        else:
            self.below_s = 0.
        t0,z0,y0,_ = self.history[0]
        if (now-t0 >= .35 and z0-tof >= 17 and (y-y0)*self.scale >= 17
                and all(c >= 12 for _,_,_,c in self.history)):
            self.reason = self.reason or "uncommanded_descent"
            return "uncommanded_descent"
        return ""


def airborne_times(rows):
    """Estimate takeoff and touchdown from fresh telemetry, never from an ACK."""
    lift = touch = high = low = None
    for r in rows:
        if r["phase"] == "WAIT_START" and not int(r["takeoff_pending"]):
            continue
        try:
            t, tof, h, age = (float(r[k]) for k in ("video_s","tof_cm","h_cm","state_age_ms"))
        except (ValueError, TypeError, KeyError):
            continue
        if not (age <= 500 and 0 < tof < 500):
            low = high = None
            continue
        if lift is None:
            high = (t if high is None else high) if tof >= 15 else None
            if high is not None and t-high >= .12:
                lift = high
        elif t-lift > 1.:
            low = (t if low is None else low) if tof <= 23 and h <= 5 else None
            if low is not None and t-low >= .30:
                touch = low
                break
    return lift, touch


def flight_window(rows):
    """Offline only. Confirm floor departure and return even without a takeoff ACK.

    A moving centroid and low-range ToF alone can both occur on the floor.
    Require sustained vertical displacement and corroborating telemetry.
    """
    def number(row, key):
        try:
            return float(row.get(key))
        except (TypeError, ValueError):
            return math.nan

    fallback = airborne_times(rows)
    floor = [number(r,"floor_y_px") for r in rows if number(r,"video_s") < 1.
             and number(r,"floor_clipped") != 1 and math.isfinite(number(r,"floor_y_px"))]
    if len(floor) < 5:
        return fallback[0], fallback[1], "telemetry"
    base = median(floor)
    # Offline timing only. The landing footprint can move in perspective:
    # Y1a stopped ~25 px above its launch point while ToF still read 29 cm.
    # Use the final stable footprint only when the landing was observed and
    # fresh ground telemetry independently corroborates the end of the run.
    tail = [r for r in rows if r["phase"]=="LANDING_OBSERVE"][-24:]
    resting = [number(r,"px_y") for r in tail if math.isfinite(number(r,"px_y"))]
    resting_x = [number(r,"px_x") for r in tail if math.isfinite(number(r,"px_x"))]
    # Farther landings can reach the board seam. Accept a larger displacement
    # only for a stationary 2-D footprint with independent ground telemetry.
    stable_xy = len(resting_x)>=12 and max(resting_x)-min(resting_x)<=4
    final_y = base
    if (fallback[1] is not None and len(resting)>=8 and max(resting)-min(resting)<=4
            and abs(median(resting)-base)<=(60 if stable_xy else 32)):
        final_y = median(resting)
    candidate = lift = last = None
    still = deque()
    for r in rows:
        t, y, h, tof = (number(r,k) for k in ("video_s","px_y","h_cm","tof_cm"))
        if not (math.isfinite(t) and math.isfinite(y) and number(r,"state_age_ms") <= 500
                and 0 < tof < 500 and number(r,"coasting") != 1 and number(r,"duplicate_frame") != 1):
            continue
        if last is not None and t-last > .15:
            candidate = None
            still.clear()
        last = t
        if lift is None:
            if base-y < 5:
                candidate = None
            elif candidate is None or t-candidate > .7:
                candidate = t
            elif base-y > 35 and t-candidate >= .1 and (h >= 10 or tof >= 40):
                lift = candidate
        elif (t-lift >= 1. and h <= 15 and tof <= 35 and
              (abs(base-y) <= 20 or (r["phase"]=="LANDING_OBSERVE" and abs(final_y-y) <= 4))):
            still.append((t,y))
            while max(v for _,v in still)-min(v for _,v in still) > 4:
                still.popleft()
            if t-still[0][0] >= .25 and len(still) >= 5:
                return lift, still[0][0], "camera+telemetry"
        else:
            still.clear()
    if lift is None:
        return fallback[0], fallback[1], "telemetry"
    # After an intentional land the observation file only has telemetry.
    landing = [r for r in rows if r["phase"] == "LANDING_OBSERVE"]
    if landing and fallback[1] is not None and fallback[1] >= float(landing[0]["video_s"]):
        return lift, fallback[1], "camera+landing_telemetry"
    return lift, None, "camera+telemetry"
