"""Post-flight only. Never called from the controller or used to request land."""
import csv
from collections import deque

import cv2
import numpy as np

from square_geometry import SquareGeometry
from square_track import extract_scene_reference
from zone_metrics import number, zone_seconds


def live_samples(rows,geo):
    """Recompute the flight plane using the same filter for every recording."""
    history = deque(maxlen=5)
    last = None
    filtered = None
    samples = []
    for r in rows:
        if (r.get("coasting") == "1" or r.get("duplicate_frame") == "1"
                or number(r,"capture_age_ms") >= 150):
            continue
        t, x, y = [number(r,k) for k in ("video_s","px_x","px_y")]
        if not np.isfinite([t,x,y]).all():
            continue
        dt = 0. if last is None else t-last
        last = t
        width = geo.front_span([x,y],number(r,"observed_span_px"))
        reference = number(r,"locked_ref_px")
        updated = False
        if not r.get("span_issue") and .8*reference <= width <= 1.2*reference:
            history.append(width)
            if len(history)>=3:
                median = float(np.median(history))
                alpha = 1-.76**(min(.1,dt)*30)
                filtered = median if filtered is None else filtered + alpha*(median-filtered)
                updated = geo.update_depth(dt,filtered,reference,True)
        else:
            history.clear()
            filtered = None
        point = geo.position([x,y])
        nominal = geo.position([x,y],geo.nominal)
        samples.append((t,geo.error(point),geo.error(nominal),geo.board_cm-geo.distance,
                        int(updated),point[0],-point[1]))
    return samples


def first_red(samples, lift, geometry, margin, right_margin=None):
    """First observed entry into the outer red rectangle, including from the right.

    The previous sample must be outside. Clip both coordinates on the same
    segment so that a diagonal near-miss at BR cannot start the clock.
    """
    half = geometry.half
    bounds = ((-half-margin,half+(margin if right_margin is None else right_margin)),
              (geometry.bottom-margin,geometry.bottom+2*half+margin))
    prev = None
    for row in samples:
        t,x,h = row[0],row[5],row[6]
        if t < lift:
            continue
        if not np.isfinite([t,x,h]).all():
            return None
        if prev is None:
            if t-lift > .100001 or all(lo<=p<=hi for (lo,hi),p in zip(bounds,(x,h))):
                return None
        elif t-prev[0] > .100001:
            return None
        elif t>prev[0]:
            enter,leave = 0.,1.
            for (lo,hi),p,q in zip(bounds,prev[1:],(x,h)):
                if q==p:
                    if not lo<=p<=hi:
                        leave = -1.
                        break
                else:
                    a,b = (lo-p)/(q-p),(hi-p)/(q-p)
                    enter,leave = max(enter,min(a,b)),min(leave,max(a,b))
            if enter<=leave:
                return prev[0]+enter*(t-prev[0])
        prev = (t,x,h)
    return None


def score(samples, lift, track, finish, geo, margin, settings, right_margin=None):
    """Score starts at first red, including any handoff and entry corrections."""
    if lift is None or track is None or finish is None or not lift < track < finish:
        return dict(score_status="incomplete")
    start = first_red(samples,lift,geo,margin,right_margin)
    if start is None or start >= finish:
        return dict(score_status="unobserved_start")
    out = dict(red_start_s=round(start,4), red_finish_s=round(finish,4),
               score_duration_s=round(finish-start,4), score_status="estimated",
               red_to_track_s=round(track-start,4), red_margin_cm=round(margin,3))
    for label,a,b in (("all",start,finish),("approach",start,track),("track",max(track,start),finish)):
        if a >= b:
            continue
        stats = zone_seconds(((r[0],r[1]) for r in samples), a,b,
                             settings["inner_inclusive_cm"],settings["far_inclusive_cm"])
        out.update({"zone_"+label+"_"+k:v for k,v in stats.items()})
    # Diagnostic split only. Waiting and correcting after first red always count.
    if right_margin is not None:
        out["red_right_margin_cm"] = round(right_margin,3)
    def joined(x,h):
        tol = settings["inner_inclusive_cm"]
        return abs(x-geo.half)<=tol and geo.bottom<=h<=geo.bottom+2*geo.half
    join = next((r[0] for r in samples if max(track,start)<=r[0]<finish
                 and joined(r[5],r[6])),None)
    if join is not None:
        out["red_to_right_s"] = round(join-start,4)
        for name,a,b in (("join",start,join),("after_join",join,finish)):
            if b>a:
                stats = zone_seconds(((r[0],r[1]) for r in samples),a,b,
                                     settings["inner_inclusive_cm"],settings["far_inclusive_cm"])
                out.update({"zone_"+name+"_"+k:v for k,v in stats.items()})
    observed = np.asarray([r for r in samples if max(track,start)<=r[0]<=finish])
    if len(observed):
        points = observed[:,[5,6]]*[1,-1]
        out["projected_track_rmse_cm"] = round(float(np.sqrt(np.mean(observed[:,1]**2))),2)
        out["projected_track_p95_cm"] = round(float(np.percentile(abs(observed[:,1]),95)),2)
        for name,vertex in zip(("BR","TR","TL","BL"),geo.vertices):
            nearest = np.linalg.norm(points-vertex,axis=1)
            out[name+"_projected_closest_cm"] = round(float(nearest.min()),2)
    return out


def evaluate(folder, cfg, rows, lift, mat, write=False):
    """Estimate LIVE from fresh observations. Use only simulated world positions for SIM."""
    if not rows:
        return {"score_status":"missing_timeline"}
    t, phases = (np.atleast_1d(mat[k]) for k in ("video_s","phase_id"))
    starts = np.flatnonzero(phases==2)
    ends = np.flatnonzero((phases[:-1]==2) & (phases[1:]==4))
    track = t[starts[0]] if starts.size else None
    finish = t[ends[0]+1] if ends.size else None
    bg = cv2.imread(str(folder/"bg.png"))
    if bg is None:
        return {"score_status":"missing_background"}
    ref = extract_scene_reference(bg,cfg)
    geo = SquareGeometry(cfg,ref)
    margin = geo.red_margin(ref.red_mask)
    sim = cfg["project"]["dry_run"]
    if sim:
        samples = []
        for row in rows:
            x,h = number(row,"sim_x_cm"),number(row,"sim_height_cm")
            if np.isfinite([x,h]).all():
                err = geo.error([x,-h])
                samples.append((number(row,"video_s"),err,err,number(row,"sim_gap_cm"),0,x,h))
        # The simulator waits on the floor before moving. Video-writer
        # startup hiccups on the ground cannot hide a first-red crossing.
        lift = next((r[0] for r in samples if r[6]>samples[0][6]+.01),None)
    else:
        samples = live_samples(rows,geo)
    right_margin = geo.red_margin(ref.red_mask,right=True)
    results = score(samples,lift,track,finish,geo,margin,cfg["square_zones"],right_margin)
    results["score_source"] = "sim_truth" if sim else "live_width_estimate"
    if sim and results["score_status"]=="estimated":
        results["score_status"] = "simulated"
    if write:
        with (folder/"projection.csv").open("w",encoding="utf-8-sig",newline="") as f:
            w = csv.writer(f)
            w.writerow(["video_s","signed_error_cm","fixed_error_cm","gap_cm",
                        "depth_updated","right_cm","height_cm"])
            w.writerows(samples)
        with (folder/"zones.csv").open("w",encoding="utf-8-sig",newline="") as f:
            w = csv.writer(f)
            keys = ["duration_s","in_s","near_s","far_s","unknown_s","in_pct","longest_out_s"]
            w.writerow(["window",*keys])
            for k in ("all","approach","track","join","after_join"):
                if "zone_"+k+"_duration_s" in results:
                    w.writerow([k,*[results["zone_"+k+"_"+key] for key in keys]])
    return results
