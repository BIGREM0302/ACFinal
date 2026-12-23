"""Time-weighted post-flight observations for both board geometries."""
import math


def zone_seconds(samples, begin, end, inner=2.5, far=5.):
    """Integrate signed path error at timestamps, splitting threshold crossings.

    Only bridge closely spaced fresh observations. Unknown time remains in
    the denominator, breaks a streak, and never earns time in any zone.
    """
    if not (0 < inner < far and begin < end):
        raise ValueError("Invalid zone limits or flight window")
    secs = [0., 0., 0.]
    longest = streak = 0.
    prev = None
    for t, error in samples:
        if not (math.isfinite(t) and math.isfinite(error)):
            continue
        if prev is None:
            prev = t, error
            continue
        t0, e0 = prev
        if t <= t0:
            continue
        prev = t, error
        a, b = max(begin,t0), min(end,t)
        if a >= b:
            continue
        if t-t0 > .100001:
            streak = 0.
            continue
        cuts = [a, b]
        if error != e0:
            for threshold in (-far, -inner, inner, far):
                mid = t0+(t-t0)*(threshold-e0)/(error-e0)
                if a < mid < b:
                    cuts.append(mid)
        cuts.sort()
        for p, q in zip(cuts,cuts[1:]):
            e = abs(e0+(error-e0)*((p+q)*.5-t0)/(t-t0))
            zone = 0 if e <= inner else 2 if e >= far else 1
            secs[zone] += q-p
            streak = streak + q-p if zone else 0.
            longest = max(longest, streak)
    duration = end-begin
    return dict(duration_s=round(duration,4), in_s=round(secs[0],4), near_s=round(secs[1],4),
                far_s=round(secs[2],4), unknown_s=round(max(0.,duration-sum(secs)),4),
                in_pct=round(100*secs[0]/duration,2), longest_out_s=round(longest,4))


def number(row, key):
    try:
        return float(row.get(key))
    except (TypeError, ValueError):
        return math.nan
