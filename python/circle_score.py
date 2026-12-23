"""Post-flight only. Never called from the controller or used to request land."""
import csv
import math
from collections import deque

import cv2
import numpy as np

from circle_geometry import CircleGeometry
from red_lap import controller_finish, lap_events, red_radii
from track_extractor import extract_scene_reference


def zone_seconds(samples, begin, end, inner=2.5, far=5.):
    """Integrate signed radial error at timestamps, splitting threshold crossings.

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


def landing_centers(folder, rows):
    """Follow the aircraft through the untracked descent in the raw recording."""
    tail = [r for r in rows if r["phase"] == "LANDING_OBSERVE" and
            number(r,"raw_frame") >= 0 and r.get("duplicate_frame") != "1"]
    measured = [r for r in rows if r["phase"] != "LANDING_OBSERVE" and
                r.get("coasting") != "1" and math.isfinite(number(r,"px_x"))]
    if not tail or not measured or not (folder/"raw.mp4").exists():
        return
    prev = np.array([number(measured[-1],k) for k in ("px_x","px_y")])
    cap = cv2.VideoCapture(str(folder/"raw.mp4"))
    try:
        # A temporal median removes the drone sometimes present in bg.png.
        backgrounds = []
        for r in measured[::max(1,len(measured)//7)]:
            idx = int(r["raw_frame"])
            if idx >= 0 and cap.set(cv2.CAP_PROP_POS_FRAMES,idx):
                ok, f = cap.read()
                if ok:
                    backgrounds.append(f[:,:,2])
        if len(backgrounds) < 3:
            return
        bg = np.median(backgrounds,axis=0).astype(np.uint8)
        for r in tail:
            idx = int(r["raw_frame"])
            if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != idx:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES,idx):
                    break
            ok, f = cap.read()
            if not ok:
                break
            x, y = np.rint(prev).astype(int)
            x0,y0 = max(0,x-70),max(0,y-60)
            box = np.s_[y0:y+61,x0:x+71]
            red = f[box][:,:,2]
            mask = (cv2.subtract(bg[box],red)>31) & (red<110)
            mask = cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,9),np.uint8))
            choices = []
            for xx,yy,w,h,area in cv2.connectedComponentsWithStats(mask)[2][1:]:
                center = np.array([x0+xx+(w-1)/2,y0+yy+(h-1)/2])
                dist = np.linalg.norm(center-prev)
                if 23<=w<=69 and 6<=h<=36 and area>=90 and dist<30:
                    choices.append((area-4*dist,center))
            if choices:
                _,prev = max(choices,key=lambda item:item[0])
                r["px_x"],r["px_y"] = prev
    finally:
        cap.release()


def live_samples(folder, cfg, rows, *, with_geometry=False):
    """Same offline estimator for all variants. Never use an in-loop path error as truth."""
    bg = cv2.imread(str(folder/"bg.png"))
    if bg is None:
        raise ValueError("Missing background for projection")
    ref = extract_scene_reference(bg,cfg)
    if ref.circle_params is None or any("WARNING" in s for s in ref.notes):
        raise ValueError("No measured circle for projection")
    geo = CircleGeometry.calibrate(cfg, ref, bg)
    landing_centers(folder, rows)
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
        samples.append((t,geo.radial(point),geo.radial(nominal),geo.board_cm-geo.distance,
                        int(updated),point[0],-point[1]))
    return (samples, geo, ref.red_mask) if with_geometry else samples


def simulated_lap(samples, finish, center, radius):
    """Synthetic truth only. Lab median red half-width, no inferred touchdown."""
    if not samples or finish is None:
        return {}
    events = lap_events(samples,samples[0][0],samples[-1][0],center,
                        (radius-9.45,radius+9.45),finish)
    if not events.get("score_duration_s"):
        return {}
    start = events["red_start_s"]
    z = zone_seconds(((r[0],r[1]) for r in samples),start,finish)
    return dict(sim_red_lap_s=z["duration_s"],sim_red_in_pct=z["in_pct"],
                sim_red_far_s=z["far_s"],sim_red_unknown_s=z["unknown_s"])


def evaluate(folder, cfg, rows, lift, touch, mat, write=False):
    """Return whole-window metrics and diagnostics. Never invent missing endpoints."""
    settings = cfg["circle_zones"]
    lo, hi = settings["inner_inclusive_cm"], settings["far_inclusive_cm"]
    t = np.atleast_1d(mat.get("video_s",[]))
    phases = np.atleast_1d(mat.get("phase_id",[]))
    sim = cfg["project"]["dry_run"]
    results = dict(assumed_inner_cm=lo, assumed_far_cm=hi)
    if sim:
        if "sim_signed_err_cm" not in mat or len(t)<2:
            return {}
        samples = list(zip(t,np.atleast_1d(mat["sim_signed_err_cm"])))
        lift, touch = t[0], t[-1]
        results.update(zone_window="sim_handoff_to_end",score_status="sim_no_takeoff")
        if cfg["project"].get("launch") and rows:
            radius = cfg["circle_geometry"]["diameter_cm"]/2
            center = cfg["circle_geometry"]["bottom_cm"]+radius
            truth = []
            for row in rows:
                x,h = number(row,"sim_launch_x_cm"),number(row,"sim_launch_h_cm")
                if math.isfinite(h) and math.isfinite(x):
                    truth.append((number(row,"video_s"),math.hypot(x,center-h)-radius,
                                  None,None,None,x,h))
            results.update(simulated_lap(truth,controller_finish(t,phases),center,radius))
            results["score_status"] = "sim_ascent_model"
        begin, finish = lift, touch
    else:
        if lift is None or not rows or (touch is not None and touch <= lift):
            return {"zone_window":"incomplete"}
        samples, geo, mask = live_samples(folder,cfg,rows,with_geometry=True)
        observed_end = touch if touch is not None else number(rows[-1],"video_s")
        events = lap_events(samples,lift,observed_end,geo.center_height,red_radii(mask,geo),
                            controller_finish(t,phases))
        results.update(events)
        begin, finish = events.get("red_start_s"), events.get("red_finish_s")
        results["zone_window"] = "first_red_to_controller_lap" if finish is not None else "incomplete"
    def stats(begin,end,index=1):
        return zone_seconds(((s[0],s[index]) for s in samples), begin, end, lo, hi)
    stages = {}
    if finish is not None:
        stages["all"] = stats(begin,finish)
        if not sim:
            stages["fixed_plane_all"] = stats(begin,finish,2)
            if begin < t[0]:
                stages["pre_control"] = stats(begin,min(finish,t[0]))
    if not sim and touch is not None:
        stages["airborne"] = stats(lift,touch)
    tracked = np.flatnonzero(phases==2)
    if tracked.size:
        start, end = t[tracked[0]], t[min(len(t)-1,tracked[-1]+1)]
        if begin is not None and not sim:
            results["red_to_track_s"] = round(float(start-begin),4)
            if len(t):
                results["red_to_active_s"] = round(float(t[0]-begin),4)
            heights = [r[6] for r in samples if begin<=r[0]<start]
            if heights:
                results["entry_peak_height_cm"] = round(float(max(heights)),2)
        if finish is not None:
            for label,a,b in (("approach",begin,min(finish,start)),
                              ("track",max(begin,start),min(finish,end)),
                              ("finish",max(begin,end),finish)):
                if b>a:
                    stages[label] = stats(a,b)
        if not sim and end>start:
            stages["control_track"] = stats(start,end)
        if cfg["project"].get("launch",{}).get("x_cm") and end>start:
            # A diagnostic subset of TRACKING, never added to the score window.
            stages["entry_1p6"] = stats(start,min(end,start+1.6))
            if sim:
                points = zip(t,np.atleast_1d(mat.get("sim_x_cm",[])),
                             np.atleast_1d(mat.get("sim_height_cm",[])))
            else:
                points = ((s[0],s[5],s[6]) for s in samples)
            pts = np.asarray([(ts,x,h) for ts,x,h in points
                              if start<=ts<=end and math.isfinite(x) and math.isfinite(h)])
            if len(pts)>=2 and pts[0,0]-start<=.10:
                ts,x,h = pts.T
                reached = np.flatnonzero(x>=x[0]+5.)
                if reached.size:
                    results["right_x5_s"] = round(float(ts[reached[0]]-start),3)
                center = cfg["circle_geometry"]["bottom_cm"]+cfg["circle_geometry"]["diameter_cm"]/2
                angle = np.degrees(np.unwrap(np.arctan2(x,center-h)))
                if 0.<angle[0]<90.:
                    progress = np.maximum.accumulate(angle)
                    for label,lo_deg,hi_deg in (("right_75_145",75.,145.),
                                                ("upper_left_220_255",220.,255.),
                                                ("left_220_285",220.,285.),
                                                ("exit_285_320",285.,320.)):
                        if progress[0]<=lo_deg and progress[-1]>=hi_deg:
                            a,b = np.interp([lo_deg,hi_deg],progress,ts)
                            if a<b:
                                stages[label] = stats(a,b)
    for stage, values in stages.items():
        results.update({f"zone_{stage}_{k}":v for k,v in values.items()})
    if write:
        with (folder/"zones.csv").open("w",encoding="utf-8-sig",newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["window","stage","assumed_inner_cm","assumed_far_cm",
                             *zone_seconds([],0.,1.)])
            for stage, values in stages.items():
                window = {"airborne":"airborne_est","control_track":"controller",
                          "entry_1p6":"controller","left_220_285":"controller",
                          "right_75_145":"controller","upper_left_220_255":"controller",
                          "exit_285_320":"controller",
                          "pre_control":"first_red_to_active"}.get(
                    stage,results["zone_window"])
                writer.writerow([window,stage,lo,hi,*values.values()])
        if not sim:
            with (folder/"projection.csv").open("w",encoding="utf-8-sig",newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["video_s","estimated_signed_cm","fixed_signed_cm","gap_est_cm",
                                 "width_update","x_est_cm","height_est_cm"])
                writer.writerows(s for s in samples if lift<=s[0]<=observed_end)
    return results
