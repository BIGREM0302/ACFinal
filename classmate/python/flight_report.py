"""Post-flight review. All video processing and estimates run after control ends."""
import csv
import cv2
import numpy as np
from scipy.io import loadmat
from field_profile import floor_hint
from field_monitor import flight_window


def landing_pixels(folder, rows, landing):
    """Offline only. Try to see touchdown in the recorded tail, even if ToF lags."""
    video = folder / "raw.mp4"
    if not video.exists() or not landing or not rows:
        return
    xs = [float(r["floor_x_px"]) for r in rows[:25] if r.get("floor_x_px")]
    if not xs or not np.isfinite(np.median(xs)):
        return
    center = float(np.median(xs))
    cap = cv2.VideoCapture(str(video))
    try:
        for r in landing:
            if not cap.isOpened() or not r.get("raw_frame"):
                break
            index = int(r["raw_frame"])
            if index < 0:
                continue
            if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != index:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES,index):
                    break
            ok, frame = cap.read()
            if not ok:
                break
            # At longer landing distances the aircraft overlaps the top of
            # the floor crop. Retry above the seam for offline timing only.
            hint = floor_hint(frame,center) or floor_hint(frame,center,include_board_edge=True,half_width=140)
            if hint and not hint[2]:
                r["px_x"],r["px_y"] = hint[:2]
    except cv2.error:
        # A missing or damaged video must not prevent the telemetry report.
        return
    finally:
        cap.release()


def summarize(folder, cfg, *, write_zones=False):
    project = cfg["project"]
    track = cfg["vision_track"]
    sim = project["dry_run"]
    outcome = folder / "outcome.txt"
    status = dict(line.split("=", 1) for line in outcome.read_text(encoding="utf8").splitlines()
                  if "=" in line) if outcome.exists() else {}
    row = dict(session=project["session_id"], run=folder.name, trial=project["trial"],
               diagnostics_only=project.get("field_diagnostics_only",False),
               mode="SIM" if sim else "LIVE", reason=status.get("reason","incomplete"),
               land_reply=status.get("land_reply_ok",""), kp=cfg["controller"]["depth_hold"]["kp"],
               ground_check=status.get("ground_check",""),
               manual_land_retries=status.get("manual_land_retries",""),
               ff_x=track["tangent_feedforward_x_rc"], ff_z=track["tangent_feedforward_z_rc"],
               px2cm=cfg["camera"]["px2cm"], side_file=next((f.name for f in folder.glob("side.*")), ""))
    lift = touch = None
    rows = []
    events = {}
    if sim and project.get("launch") and (folder/"timeline.csv").exists():
        with (folder/"timeline.csv").open(encoding="utf8") as stream:
            rows = list(csv.DictReader(stream))
    if not sim and (folder/"timeline.csv").exists():
        for file in (folder/"timeline.csv",folder/"landing.csv"):
            if file.exists():
                with file.open(encoding="utf8") as stream:
                    segment = list(csv.DictReader(stream))
                    if file.name == "landing.csv" and status.get("reason") == "path_end":
                        landing_pixels(folder,rows,segment)
                    rows.extend(segment)
        if (folder/"commands.csv").exists():
            with (folder/"commands.csv").open(encoding="utf8") as stream:
                command_rows = list(csv.DictReader(stream))
                events = {(e["command"],e["event"]):float(e["video_s"]) for e in command_rows}
            handoff = events.get(("takeoff","early_handoff"))
            reply = events.get(("takeoff","reply"))
            start = events.get(("takeoff","sent"))
            motion = events.get(("rc","first_nonzero"))
            candidate = events.get(("takeoff","candidate"))
            row["handoff"] = "EARLY" if handoff is not None else "ACK" if reply is not None else "NONE"
            if start is not None:
                if handoff is not None or reply is not None:
                    row["handoff_from_send_s"] = round((handoff if handoff is not None else reply)-start,3)
                if motion is not None:
                    row["motion_from_send_s"] = round(motion-start,3)
                if candidate is not None:
                    row["candidate_from_send_s"] = round(candidate-start,3)
                    row["candidate_detail"] = next(e["detail"] for e in command_rows
                        if e["command"]=="takeoff" and e["event"]=="candidate")
                    if motion is not None:
                        row["motion_lead_s"] = round(candidate-motion,3)
            if ("takeoff","reply") in events and ("takeoff","sent") in events:
                row["takeoff_reply_s"] = round(events["takeoff","reply"]-events["takeoff","sent"],3)
                if ("rc","first_sent") in events:
                    row["reply_to_rc_ms"] = round(1000*(events["rc","first_sent"]-events["takeoff","reply"]),2)
        lift,touch,row["timing_source"] = flight_window(rows)
        if lift is not None:
            row["lift_video_s_est"] = round(lift,2)
            if ("takeoff","sent") in events:
                row["command_to_lift_s"] = round(lift-events["takeoff","sent"],3)
            if ("takeoff","reply") in events:
                row["lift_to_reply_s"] = round(events["takeoff","reply"]-lift,3)
            row["air_without_tracking_ack"] = not any(
                r["phase"] not in ("WAIT_START","LANDING_OBSERVE") for r in rows)
            if touch is not None:
                row["touch_video_s_est"] = round(touch,2)
                row["airborne_s_est"] = round(touch-lift,2)
                if ("land","requested") in events:
                    row["land_to_touch_s"] = round(touch-events["land","requested"],3)
    has_data = (folder/"data.mat").exists()
    m = loadmat(folder/"data.mat", squeeze_me=True) if has_data else {}
    if "circle_zones" in cfg:
        from circle_score import evaluate
        try:
            row.update(evaluate(folder, cfg, rows, lift, touch, m, write=write_zones))
        except (OSError, ValueError, KeyError, IndexError, cv2.error, np.linalg.LinAlgError) as exc:
            row["zone_window"] = "unavailable"
            print("[Zones] Unable to score this window:", exc)
    if not has_data:
        return row
    limit = None
    if touch is not None and "video_s" in m:
        limit = int(np.searchsorted(np.atleast_1d(m["video_s"]),touch,side="right"))
        nonzero = np.logical_or.reduce([np.atleast_1d(m["rc_"+a])[limit:] != 0 for a in "abcd"])
        row["post_touch_rc_frames"] = int(nonzero.sum())
        if not limit:
            return row
    def get(name):
        return np.atleast_1d(m[name])[:limit]
    phase = get("phase_id")
    time = get("time_s")
    launch = project.get("launch")
    if launch:
        row["launch_x_cm"] = launch["x_cm"]
        if launch["x_cm"]:
            row["right_mode"] = cfg["controller"].get("right_entry",{}).get("mode","baseline")
            if sim:
                row["sim_start"] = project.get("sim_start","normal")
            for key in ("right_initial_up_cm_s","right_initial_reduction","left_offset_x_rc",
                        "left_offset_z_rc","right_roll_trim_rc"):
                if key in m:
                    values = get(key)
                    values = values[np.isfinite(values)]
                    if values.size:
                        peak = key.endswith("_rc")
                        row[key+"_peak_abs" if peak else key] = round(
                            float(np.max(abs(values)) if peak else values[0]),3)
            if "right_up_reduction_rc" in m and len(get("right_up_reduction_rc")):
                row["right_up_reduction_rc_peak"] = round(float(np.max(get("right_up_reduction_rc"))),2)
    valid = np.isfinite(get("px_x")) & np.isfinite(get("px_y"))
    tracking = (phase == 2) & valid
    if (row.get("handoff") == "EARLY" and ("takeoff","candidate") in events
            and ("rc","first_nonzero") in events and "video_s" in m):
        # A UDP candidate has no command ID. Measure what the camera actually
        # saw before that packet, without attributing motion to the command.
        cutoff = events["takeoff","candidate"]
        first = events["rc","first_nonzero"]
        observed = (valid & (get("video_s")>=first) & (get("video_s")<cutoff)
                    & (get("coasting")==0) & (get("duplicate_frame")==0)
                    & (get("capture_age_ms")<150) & (get("span_valid")==1))
        idx = np.flatnonzero(observed)
        if len(idx)>=3:
            a,b = idx[0],idx[-1]
            row["pre_candidate_dx_cm"] = round(float(get("real_x_cm")[b]-get("real_x_cm")[a]),2)
            row["pre_candidate_up_cm"] = round(float(get("real_y_cm")[a]-get("real_y_cm")[b]),2)
            row["pre_candidate_deg"] = round(float(get("lap_deg")[b]),1)
            row["pre_candidate_frames"] = int(len(idx))
        if tracking.any():
            row["track_lead_s"] = round(cutoff-float(get("video_s")[np.argmax(tracking)]),3)
    row["active_from_s"] = round(float(time[0]),2)
    if lift is not None and "video_s" in m:
        row["air_to_active_s_est"] = round(float(get("video_s")[0])-lift,2)
        if tracking.any():
            row["air_to_track_s_est"] = round(float(get("video_s")[np.argmax(tracking)])-lift,2)
            first_motion = np.flatnonzero((get("rc_a")!=0)|(get("rc_b")!=0)|(get("rc_c")!=0))
            if first_motion.size and ("takeoff","reply") in events:
                row["reply_to_motion_cmd_s"] = round(float(get("video_s")[first_motion[0]])-events["takeoff","reply"],3)
    metric = np.c_[get("real_x_cm"),get("real_y_cm")]
    path = m["waypoints_cm"]
    if valid[0]:
        row["initial_offset_cm"] = round(float(np.linalg.norm(metric[0]-path[0])),2)
    if "body_board_est_cm" in m:
        row["projection"] = project["projection"]
        row["fit"] = project["projection_fit"]["fit"]
        gaps = get("body_board_est_cm")
        row["gap_est_min_cm"] = round(float(gaps.min()),2)
        row["gap_est_max_cm"] = round(float(gaps.max()),2)
        if sim and tracking.any():
            truth = get("sim_signed_err_cm")[tracking]
            row["sim_true_rmse_cm"] = round(float(np.sqrt(np.mean(truth**2))),2)
            depth_error = get("camera_body_est_cm")[tracking] - get("sim_depth_cm")[tracking]
            row["sim_depth_mae_cm"] = round(float(np.mean(abs(depth_error))),2)
    if "span_search_radius" in m:
        row["wide_attempts"] = int((get("span_search_radius") > 33).sum())
        row["last_rc_errno"] = int(get("last_rc_errno")[-1])
    if not sim and "state_age_ms" in m and np.any(np.isfinite(get("state_age_ms"))):
        row["max_state_age_ms"] = round(float(np.nanmax(get("state_age_ms"))),1)
    if get("span_valid").any():
        row["first_valid_span_s"] = round(float(time[np.argmax(get("span_valid"))]-time[0]),2)
    if "scale_guard_score" in m:
        row["scale_peak_score"] = round(float(np.max(get("scale_guard_score"))),3)
    for key in ("uncommanded_descent","unexpected_low_altitude"):
        if key in m:
            row[key+"_frames"] = int(np.count_nonzero(get(key)))
    entry = phase == 6
    if entry.any():
        roll = get("rc_a")[entry]
        row["entry_roll_abs_mean"] = round(float(np.mean(abs(roll))),2)
        row["entry_roll_reversals"] = int(np.count_nonzero(np.diff(np.sign(roll[roll!=0]))))
    row.update(bat_start=int(get("bat")[0]), bat_end=int(get("bat")[-1]),
               tracking_s=round(float(get("dt_ms")[phase == 2].sum())/1000, 2),
               lost_frames=int(((phase == 2) & ~valid).sum()),
               coast_frames=int(get("coasting").sum()),
               max_gap_s=round(float(get("span_gap_s").max()),3),
               max_sat_s=round(float(get("pitch_saturation_s").max()),3),
               send_errors="" if sim else int(np.nanmax(get("rc_send_errors"))),
               last_control_s=round(float(time[-1]),2))
    if tracking.any():
        row["setup_after_active_s"] = round(float(time[np.argmax(tracking)]-time[0]),2)
        roll_limit = cfg["drone"]["rc_limits"]["max_x"]
        row["roll_limit_pct"] = round(float(np.mean(abs(get("rc_a")[tracking]) >= roll_limit))*100,1)
        b_limit = cfg["controller"]["depth_hold"]["max_rc"]
        row["pitch_limit_pct"] = round(float(np.mean(abs(get("rc_b")[tracking]) >= b_limit))*100,1)
        err = get("err_radial_cm")[tracking]
        row.update(rmse_cm=round(float(np.mean(err**2)**.5),2),
                   p95_cm=round(float(np.percentile(err,95)),2))
        dx, dz = (metric[tracking] - path.mean(axis=0)).T
        angle = np.degrees(np.arctan2(dx,dz)) % 360.
        for sector,mid in (("right",90.),("crest",180.),("left",270.)):
            mask = abs(angle-mid) <= 18.
            if mask.any():
                row[sector+"_rmse_cm"] = round(float(np.sqrt(np.mean(err[mask]**2))),2)
                row[sector+"_s"] = round(float(get("dt_ms")[tracking][mask].sum())/1000,3)
        if "error_speed_scale" in m:
            row["min_error_scale"] = round(float(np.min(get("error_speed_scale")[tracking])),3)
        if "crest_assist_rc" in m:
            row["peak_assist_rc"] = round(float(np.max(abs(get("crest_assist_rc")[tracking]))),2)
        if "lap_deg" in m:
            # Do not include the initial approach when it begins just before 0°.
            for label,subset in (("upper_left",(angle>=220)&(angle<270)),
                                 ("turn_left",(angle>=220)&(angle<250)),
                                 ("down_arc",(angle>=220)&(angle<300)),
                                 ("first20",get("lap_deg")[tracking]<20),
                                 ("last20",get("lap_deg")[tracking]>=340),
                                 ("return",(angle>=320)&(get("lap_deg")[tracking]>180))):
                if subset.any():
                    row[label+"_rmse_cm"] = round(float(np.sqrt(np.mean(err[subset]**2))),2)
            for key in ("finish_lead_delta_rc","finish_z_scale"):
                if key in m:
                    values=get(key)[tracking]
                    if key=="finish_z_scale":
                        values=values-get("finish_scale")[tracking]
                    row[key+"_peak_change"]=round(float(np.max(abs(values))),3)
        circle = valid & np.isin(phase, (2,4,5))
        delta = metric[circle] - path.mean(axis=0)
        theta = np.unwrap(np.arctan2(delta[:,1],delta[:,0]))
        net = get("lap_deg")[-1] if "lap_deg" in m else abs(np.degrees(theta[-1]-theta[0]))
        row["net_deg"] = round(float(net),1)
        if "lap_deg" in m:
            lap = get("lap_deg")[tracking]
            if "video_s" in m:
                clock = get("video_s")[tracking]
                for milestone in (5,10,90):
                    reached = np.flatnonzero(lap >= milestone)
                    if reached.size:
                        t = float(clock[reached[0]])
                        row[f"track_to_{milestone}deg_s"] = round(t-float(clock[0]),3)
                        if lift is not None:
                            row[f"lift_to_{milestone}deg_s"] = round(t-lift,3)
            for name, subset in (("first_half_cm",lap<180),("second_half_cm",lap>=180)):
                if subset.any():
                    row[name] = round(float(np.sqrt(np.mean(err[subset]**2))),2)
            if "descent_blend" in m:
                row["max_blend"] = round(float(np.max(get("descent_blend")[tracking])),2)
            roll = get("rc_a")[tracking]
            if len(roll)>1:
                row["roll_step_rc"] = round(float(np.mean(abs(np.diff(roll)))),3)
        if "lap_deg" in m and net >= 360 and "video_s" in m:
            idx = np.flatnonzero(tracking & (get("lap_deg") >= 355.))
            if idx.size:
                row["last_5deg_s"] = round(float(get("video_s")[np.flatnonzero(tracking)[-1]] -
                                                 get("video_s")[idx[0]]),2)
        if touch is not None and row["reason"] == "path_end" and net >= 360:
            row["airborne_under_20s_est"] = touch-lift < 20.
    if "rc_gap_ms" in m and not sim:
        row["max_rc_gap_ms"] = round(float(get("rc_gap_ms").max()),2)
    if "descent_correction_rc" in m:
        row["damping_frames"] = int((get("descent_correction_rc") > 0).sum())
    good = np.isfinite(get("depth_ratio")) & (get("span_valid") == 1)
    if good.any():
        row["span_error_p95_pct"] = round(float(np.percentile(abs(get("depth_ratio")[good]),95))*100,2)
        row["ref_px"] = round(float(np.nanmedian(get("depth_ref_w_px")[good])),2)
    return row


def report_run(folder, cfg):
    row = summarize(folder, cfg, write_zones=True)
    with (folder / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    print(f"[{row['mode']} {row['trial']}] {row['reason']} | "
          f"track {row.get('tracking_s','--')} s | lap {row.get('net_deg','--')} deg")
    if "zone_all_in_pct" in row:
        if "score_duration_s" in row:
            print(f"[Estimate] First red -> lap complete {row['score_duration_s']:.2f} s | "
                  f"first red -> tracking {row['red_to_track_s']:.2f} s")
        print(f"[Zones] {row['zone_window']} | assumed I <= {row['assumed_inner_cm']} cm, "
              f"III >= {row['assumed_far_cm']} cm")
        print(f"I {row['zone_all_in_s']:.2f}s ({row['zone_all_in_pct']:.1f}%) | "
              f"II {row['zone_all_near_s']:.2f}s | III {row['zone_all_far_s']:.2f}s | "
              f"unknown {row['zone_all_unknown_s']:.2f}s | longest out {row['zone_all_longest_out_s']:.2f}s")
    elif row["mode"] == "LIVE":
        print("[Zones] Missing first red or lap completion:",row.get("score_status","unavailable"))
    print(f"Diagnostic tracking RMSE {row.get('rmse_cm','--')} cm")
    if "zone_entry_1p6_in_pct" in row:
        print(f"[Right entry] First {row['zone_entry_1p6_duration_s']:.2f} s of tracking | "
              f"I {row['zone_entry_1p6_in_pct']:.1f}% | III {row['zone_entry_1p6_far_s']:.2f} s")
        print(f"[R] X +5 cm in {row.get('right_x5_s','--')} s | "
              f"left 220-285 deg I {row.get('zone_left_220_285_in_pct','--')}%")
        print(f"[Arc I] right 75-145 {row.get('zone_right_75_145_in_pct','--')}% | "
              f"upper left 220-255 {row.get('zone_upper_left_220_255_in_pct','--')}% | "
              f"exit 285-320 {row.get('zone_exit_285_320_in_pct','--')}%")
    if "sim_red_lap_s" in row:
        print(f"[SIM model] First red -> complete {row['sim_red_lap_s']:.2f} s | "
              f"I {row['sim_red_in_pct']:.1f}% | III {row['sim_red_far_s']:.2f} s")
    if "sim_true_rmse_cm" in row:
        print(f"[SIM] Plant RMSE {row['sim_true_rmse_cm']} cm | "
              f"depth estimate MAE {row['sim_depth_mae_cm']} cm (tracking only)")
    if row["mode"] == "LIVE":
        print(f"Estimated lift to touchdown {row.get('airborne_s_est','--')} s | "
              f"land reply {row['land_reply']} | {row['ground_check']}")
    print("Log:", folder)
