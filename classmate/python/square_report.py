"""Post-flight review. All video processing and estimates run after control ends."""
import csv
import cv2
import numpy as np
from scipy.io import loadmat
from field_monitor import flight_window
from square_score import evaluate
from flight_report import landing_pixels


def summarize(folder, cfg, write=False):
    project = cfg["project"]
    tune = cfg["controller"]["square"]
    sim = project["dry_run"]
    outcome = folder / "outcome.txt"
    status = dict(line.split("=", 1) for line in outcome.read_text(encoding="utf8").splitlines()
                  if "=" in line) if outcome.exists() else {}
    row = dict(session=project["session_id"], run=folder.name, trial=project["trial"],
               launch_edge=project["launch_edge"],
               diagnostics_only=project.get("field_diagnostics_only",False),
               mode="SIM" if sim else "LIVE", reason=status.get("reason","incomplete"),
               land_reply=status.get("land_reply_ok",""), kp=cfg["controller"]["depth_hold"]["kp"],
               ground_check=status.get("ground_check",""),
               manual_land_retries=status.get("manual_land_retries",""),
               gap_s=tune["corner_gap_s"], speed_x=tune["speed_cm_s"][0], speed_z=tune["speed_cm_s"][1],
               px2cm=cfg["camera"]["px2cm"], side_file=next((f.name for f in folder.glob("side.*")), ""))
    pred = tune["predict"]
    row["variant"] = pred["label"]
    for name,lead in zip(("BR","TR","TL","BL"),pred["lead_s"]):
        row[name+"_lead_s"] = lead
    lift = touch = None
    rows = []
    events = {}
    if sim and (folder/"timeline.csv").exists():
        with (folder/"timeline.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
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
    if not (folder/"data.mat").exists():
        return row
    m = loadmat(folder/"data.mat", squeeze_me=True)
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
            row["pre_candidate_cm"] = round(float(get("lap_cm")[b]),1)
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
    measured = np.flatnonzero(valid & (get("square_sample")==1))
    if measured.size:
        # Report only measured positions. These fields never feed back into flight.
        if "apex_handoff" in m:
            row["apex_handoff"] = bool(get("apex_handoff").any())
        if "bottom_advance_ratio" in m:
            used = np.abs(get("bottom_advance_ratio"))>0
            row["bottom_lead_s"] = round(float(get("dt_ms")[used].sum()/1000),3)
        if "goal_leg" in m and "video_s" in m:
            legs = get("goal_leg")[measured]
            for i,corner in enumerate(("TR","TL","BL","BR"),1):
                hit = measured[legs==i]
                if hit.size:
                    row[corner+"_switch_remaining_cm"] = round(float(get("turn_remaining_cm")[hit[0]]),2)
            near = measured[(legs>=3) & (get("real_x_cm")[measured]>=m["corners_cm"][0,0]-10.)]
            rising = measured[legs==4]
            if near.size and rising.size:
                delta = get("video_s")[rising[0]]-get("video_s")[near[0]]
                row["br10_to_switch_s"] = round(max(0.,float(delta)),3)
        # entry_idx is the nearest HUD waypoint, quantized every 2.5 cm.
        # Recover the continuous controller anchor from its first sample.
        first = measured[0]
        br,tr = m["corners_cm"][:2]
        x,z = get("real_x_cm")[first], get("real_y_cm")[first]
        z0 = np.clip(z,(br[1]+tr[1])*.5,br[1])
        row.update(entry_x_cm=round(float(br[0]),2),entry_height_cm=round(float(-z0),2),
                   entry_dx_cm=round(float(x-br[0]),2),
                   initial_offset_cm=round(float(np.hypot(x-br[0],z-z0)),2))
        if phase[measured[-1]]==4:
            last = measured[-1]
            row.update(return_dx_cm=round(float(get("real_x_cm")[last]-br[0]),2),
                       return_dh_cm=round(float(z0-get("real_y_cm")[last]),2))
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
        # Include the fresh sample that triggered LAND_ALIGN. Exclude repeated
        # and predicted frames. Compute distance to the original straight lines.
        sample = valid & (get("square_sample") == 1)
        row["observations"] = int(sample.sum())
        row["fresh_pct"] = round(float(100*sample.sum()/((phase == 2) | sample).sum()),1)
        row["corners"] = int(get("corners_passed")[-1])
        row["progress_cm"] = round(float(get("lap_cm")[-1]),2)
        row["lap_pct"] = round(float(100*get("lap_cm")[-1]/get("perimeter_cm")[-1]),2)
        row["lap_complete"] = bool(row["corners"] == 4 and np.isin(phase,[4,5]).any()
                                   and get("lap_cm")[-1] >= get("perimeter_cm")[-1]-1e-6)
        if sample.any():
            err = get("err_radial_cm")[sample]
            row.update(rmse_cm=round(float(np.mean(err**2)**.5),2),
                       p95_cm=round(float(np.percentile(err,95)),2))
            near = get("to_vertex_cm")[sample] <= 20.
            positions = np.c_[get("real_x_cm")[sample], get("real_y_cm")[sample]]
            vertices = m["corners_cm"] if "corners_cm" in m else m["corners_px"]*float(m["px2cm"])
            def segment(label, mask):
                if mask.any():
                    row[label+"_rmse_cm"] = round(float(np.mean(err[mask]**2)**.5),2)
                    row[label+"_max_cm"] = round(float(err[mask].max()),2)
            segment("straight",~near)
            segment("corner",near)
            for i, name in enumerate(("BR","TR","TL","BL")):
                mask = near & (get("nearest_corner")[sample] == i)
                segment(name, mask)
                if mask.any():
                    row[name+"_closest_cm"] = round(float(get("vertex_gap_cm")[sample][mask].min()),2)
                    # Positive overshoot means continuing past the vertex
                    # along the incoming direction in control coordinates.
                    tangent = vertices[i]-vertices[i-1]
                    tangent /= np.linalg.norm(tangent)
                    over = (positions[mask]-vertices[i]) @ tangent
                    row[name+"_overshoot_cm"] = round(max(0.,float(over.max())),2)
            for i, name in enumerate(("bottom","right","top","left")):
                segment(name,(~near) & (get("edge_id")[sample] == i))
        if touch is not None and row["reason"] == "path_end" and row["lap_complete"]:
            row["under_20s_est"] = touch-lift < 20.
    if "width_recovery" in m:
        for field in ("width_recovery","pose_only"):
            row[field+"_s"] = round(float(get("dt_ms")[get(field)==1].sum()/1000),3)
        # The reported depth is limited by the projection model, so indicate
        # separately how much of the run was spent close to that limit.
        gap = cfg["square_geometry"]["body_board_cm"]
        clipped = tracking & (abs(get("body_board_est_cm")-gap)>=34.)
        row["plane_near_limit_s"] = round(float(get("dt_ms")[clipped].sum()/1000),3)
    if "rc_gap_ms" in m and not sim:
        row["max_rc_gap_ms"] = round(float(get("rc_gap_ms").max()),2)
    good = np.isfinite(get("depth_ratio")) & (get("span_valid") == 1)
    if good.any():
        row["span_error_p95_pct"] = round(float(np.percentile(abs(get("depth_ratio")[good]),95))*100,2)
        row["ref_px"] = round(float(np.nanmedian(get("depth_ref_w_px")[good])),2)
    try:
        row.update(evaluate(folder,cfg,rows,lift,m,write=write))
    except (ValueError,KeyError,cv2.error,np.linalg.LinAlgError) as exc:
        row.update(score_status="unavailable",score_error=str(exc))
    if "body_board_est_cm" in m and tracking.any():
        gaps = get("body_board_est_cm")[tracking]
        row.update(gap_min_est_cm=round(float(gaps.min()),2),gap_max_est_cm=round(float(gaps.max()),2))
    return row


def report_run(folder, cfg):
    row = summarize(folder, cfg, write=True)
    with (folder / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    print(f"[{row['mode']} {row['trial']}] {row['reason']} | "
          f"track {row.get('tracking_s','--')} s | RMSE {row.get('rmse_cm','--')} cm | "
          f"lap {row.get('lap_pct','--')}% | turns {row.get('corners',0)}/4")
    print(f"Straight / corner RMSE {row.get('straight_rmse_cm','--')} / "
          f"{row.get('corner_rmse_cm','--')} cm")
    if row["mode"] == "LIVE":
        print(f"Estimated lift to touchdown {row.get('airborne_s_est','--')} s | "
              f"land reply {row['land_reply']} | {row['ground_check']}")
    if "score_duration_s" in row:
        print(f"[{row['score_source']}] Red to lap {row['score_duration_s']:.2f}s | "
              f"I {row['zone_all_in_pct']:.1f}% | I/II/III {row['zone_all_in_s']:.2f}/"
              f"{row['zone_all_near_s']:.2f}/{row['zone_all_far_s']:.2f}s | "
              f"unknown {row['zone_all_unknown_s']:.2f}s")
    else:
        print("[Score]",row.get("score_status","incomplete"),row.get("score_error",""))
    if "width_recovery_s" in row:
        print(f"[Depth] recovery {row['width_recovery_s']:.2f}s | "
              f"position only {row['pose_only_s']:.2f}s | near limit {row['plane_near_limit_s']:.2f}s")
    if "br10_to_switch_s" in row and "apex_handoff" in row:
        print(f"[Turn] BR last 10 cm to switch {row['br10_to_switch_s']:.2f}s | "
              f"bottom lead {row.get('bottom_lead_s',0.):.2f}s | apex {row['apex_handoff']}")
    print("Log:", folder)
