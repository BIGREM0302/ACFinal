"""Offline estimates only. Read the logged lap completion and estimate first red contact."""
import math

import cv2
import numpy as np

from mission_manager import MissionPhase


def red_radii(mask, geometry):
    """Estimate inner and outer radii in board cm. Ignore the thin white seam."""
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    rings = []
    if hierarchy is not None:
        for child, (_, _, _, parent) in enumerate(hierarchy[0]):
            if parent < 0:
                continue
            radii = []
            for i in (child, parent):
                points = geometry.ray(contours[i][:, 0, :])
                radii.append(float(np.median(geometry.radial(points))) + geometry.radius)
            if 0 < radii[0] < geometry.radius < radii[1]:
                rings.append((cv2.contourArea(contours[child]), radii))
    if not rings:
        raise ValueError("Cannot locate both red band edges")
    return max(rings, key=lambda v: v[0])[1]


def _entry(a, b, radius):
    """First fraction of a segment inside a disk centered on the origin."""
    v = b-a
    c = a@a-radius**2
    if c <= 1.e-9:
        return 0.
    u, w = a@v, v@v
    disc = u*u-w*c
    if w <= 1.e-12 or u >= 0 or disc < 0:
        return None
    p = (-u-math.sqrt(disc))/w
    return min(1., p) if 0 <= p <= 1.+1.e-10 else None


def controller_finish(t, phases):
    """The controller alone decides completion, including its original entry check."""
    if len(t) != len(phases) or len(t) < 2:
        return None
    transitions = ((phases[:-1] == MissionPhase.TRACKING)
                   & (phases[1:] == MissionPhase.LAND_ALIGN))
    indices = np.flatnonzero(transitions)
    return float(t[indices[0]+1]) if indices.size else None


def lap_events(samples, lift, end, center_height, radii, finish):
    """Interpolate the first inbound red edge. A second crossing never resets it."""
    inner, outer = radii
    if not 0 < inner < outer:
        raise ValueError("Invalid scoring geometry")
    result = dict(red_inner_cm=round(inner, 3), red_outer_cm=round(outer, 3),
                  score_status="no_first_red")
    prev = prev_t = None
    for row in samples:
        t, x, h = row[0], row[5], row[6]
        if not (lift <= t <= end and math.isfinite(x) and math.isfinite(h)):
            continue
        point = np.array([x, center_height-h])
        if prev is None:
            if np.linalg.norm(point) <= outer or t-lift > .100001:
                return dict(result, score_status="unobserved_start")
        elif t <= prev_t:
            continue
        elif t-prev_t > .100001:
            return dict(result, score_status="gap_before_red")
        else:
            frac = _entry(prev, point, outer)
            if frac is not None:
                origin = prev + frac*(point-prev)
                start = float(prev_t + frac*(t-prev_t))
                result.update(red_start_s=start, red_start_x_cm=float(origin[0]),
                              red_start_height_cm=float(center_height-origin[1]),
                              red_from_lift_s=start-lift, score_status="turn_incomplete")
                if finish is not None and start < finish <= end:
                    result.update(red_finish_s=finish, score_status="estimated",
                                  score_duration_s=round(finish-start, 4),
                                  under_20s_est=bool(finish-start < 20.))
                return result
        prev, prev_t = point, t
    return result
