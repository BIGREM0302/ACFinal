"""A-D camera sessions. Only LIVE constructs a UDP driver. SPACE authorizes one launch."""
import argparse
from dataclasses import asdict
import csv
from datetime import datetime
import json
import threading
import time

import cv2 as cv
import numpy as np
import yaml
from course import ROOT,CAL,setup,Course,Sensor
from capture import select
from config_loader import open_camera_capture
from camera_health import capture_details
from platform_marker import PadLight
from race import Race, PROFILES, launch_observer
from field_profile import LASER_PROFILES, draw_field_drone
from pad_control import COLUMNS
import pad_survey
from display import WIN,render,show,label,YELLOW,feedback
from main import AsyncVideoWriter,ThreadedCamera,on_ground
from tello_driver import TelloUDPDriver
from simulation import advance, demo, FieldModel, touchdown

EXIT=(27,ord("q"))
clock=time.perf_counter


def save_yaml(file,data):
    file.write_text(yaml.safe_dump(data,allow_unicode=True,sort_keys=False),encoding="utf8")


def prepare_scene(cfg,cal,bg,folder):
    """Keep rejected B frames as evidence. Never substitute an earlier scene."""
    try:
        return pad_survey.prepare(cfg,cal,bg)
    except ValueError as exc:
        saved=cv.imwrite(str(folder/"rejected_bg.png"),bg)
        _,registration=pad_survey.register(cal,bg,pad_survey.REF)
        info=dict(error=str(exc),board_lock=registration,background_saved=bool(saved))
        (folder/"preflight_error.json").write_text(json.dumps(info,indent=2),encoding="utf8")
        print("Before takeoff:",exc)
        print("Board registration:",registration)
        print("Clear the scene and retry B. If repeated, check T 1 then 2. Diagnostics:",folder)
        return None


def announce(msg):
    """All audio runs off the camera/control thread; the HUD is authoritative."""
    tones={"GREEN ON  |  HOLD B":(750,), "LIGHT B FIRST":(750,),
           "GO  |  Trace to C":(1150,1150), "C SEEN  |  LASER OFF":(620,470,330)}
    if msg not in tones:
        return
    def play():
        try:
            import winsound
            for frequency in tones[msg]:
                winsound.Beep(frequency,125)
                time.sleep(.06)
        except (ImportError,RuntimeError,OSError):
            pass
    threading.Thread(target=play,daemon=True).start()


def align():
    cfg=setup()
    idx=cfg["camera"]["index"]
    try:
        devices=getattr(cv.videoio_registry,"enumerateDevices",lambda:[])()
        ids=[d.cam_idx for d in devices if d.backend==cv.CAP_DSHOW and "streamcam" in d.cam_name.lower()]
        if len(ids)==1:
            idx=int(ids[0])
    except cv.error:
        pass
    print("Laser OFF. Auto-detecting board (red/blue/black). SPACE accepts, M switches to manual 4-corner click.")
    while True:
        cfg["camera"]["index"]=idx
        cap=open_camera_capture(idx,cfg,preflight=True,allow_fail=True)
        try:
            if not cap.isOpened():
                other=input(f"Camera #{idx} unavailable. Number 0-9 or Enter to exit: ").strip()
                if len(other)==1 and other.isdigit():
                    idx=int(other)
                    continue
                return
            cfg["readback"]=capture_details(cap)
            choice=select(cap,cfg)
            if choice is None:
                return
            if isinstance(choice,int):
                idx=choice
                continue
            ok,frame=cap.read()
            if not ok:
                raise RuntimeError("Cannot verify board")
            x,y,w,h=choice["roi"]
            c=Course(cfg,choice,frame[y:y+h,x:x+w])
            save_yaml(CAL,dict(index=idx,size=cfg["observed_size"],calibration=choice))
            print(f"ALIGN saved. Actual B margin {c.margin:.0f}px, floor at A {c.floor_margin:.0f}px")
            return
        finally:
            cap.release()
            cv.destroyAllWindows()


def background(camera,cal,cfg):
    x,y,w,h=cal["calibration"]["roi"]
    frames=[]
    while True:
        ok,frame=camera.read()
        if not ok:
            raise RuntimeError("Check camera")
        if list(frame.shape[1::-1])!=cal["size"]:
            raise ValueError("Camera size changed. Repeat ALIGN.")
        roi=frame[y:y+h,x:x+w]
        preview=roi.copy()
        label(preview,"Laser OFF, H visible, operator out of view",8,35,YELLOW,.65,2)
        label(preview,"B capture  |  SIM empty  |  LIVE parked at A OK  |  Q exit",8,65,YELLOW,.56,2)
        key=show(preview)
        if key in EXIT:
            return None
        if key==ord("b"):
            for _ in range(cfg["vision_drone"]["bg_learn_frames"]):
                ok,frame=camera.read()
                if not ok:
                    raise RuntimeError("Camera failed during background")
                frames.append(frame[y:y+h,x:x+w])
            return np.rint(np.mean(frames,axis=0)).astype("uint8")


def numbers(p):
    return (None,None) if p is None else tuple(map(float,p))


class Recorder:
    def __init__(self,folder,bg):
        self.folder=folder
        cv.imwrite(str(folder/"bg.png"),bg)
        self.raw=AsyncVideoWriter(str(folder/"raw.mp4"),30,bg.shape[1::-1])
        self.hud=AsyncVideoWriter(str(folder/"hud.mp4"),30,(1100,720))
        self.csv=(folder/"data.csv").open("w",newline="",encoding="utf8")
        self.writer=csv.writer(self.csv)
        self.writer.writerow(("video_s race_s captured_s age_ms raw_i hud_i phase valid u v span ref ema "
           "x z depth_est goal_x goal_z light_x light_z peak guide points cursor rc_a rc_b rc_c rc_d "
           "red_error gap width_mode vx vz pred_x pred_z landing bat tof h pitch roll yaw vgx vgy vgz "
            "state_age_ms rc_send_errors rc_gap_ms takeoff_result sim_x sim_z sim_depth "
            "ascent_ref_px deck_ref_px deck_width_error_px tof_surface_proxy_cm fast_descent "
            "dock_back_limit guide_buffered deck_target_x deck_target_depth deck_error_cm c_approach "
            "ascent_sample_px handoff_claimed launch_u launch_v transit "
            "post_u post_v post_span post_guard_px post_guard_quality").split()+list(COLUMNS))
        self.t0=clock()
        self.rows=[]

    def write(self,raw,hud,t,captured,r,m,d,landing=False,post=None):
        s=d.get_state()
        now=clock()
        pos=r.pos if not landing else None
        good=m[2] and not landing
        err=r.c.error_cm(pos) if good else None
        self.writer.writerow([round(now-self.t0,6),round(t,6),round(captured-self.t0,6),
            round((now-captured)*1000,2),self.raw.write(raw),self.hud.write(hud),
            "LANDING" if landing else r.phase,int(good),*numbers(m[0]),m[1],
            r.depth.depth_ref_w_px,r.depth.depth_w_ema,*numbers(pos),r.c.distance,
            *r.goal,*numbers(m[3]),m[4],r.guide.status,len(r.guide.path),r.guide.index,*r.rc,err,
            r.c.gap(pos) if good else None,r.depth.width_mode,*[a.velocity for a in r.axes],
            *[getattr(a,"position",None) for a in r.axes],int(landing),
            *[s.get(k) for k in "bat tof h pitch roll yaw vgx vgy vgz state_age_ms rc_send_errors rc_gap_ms".split()],
            d.takeoff_result,*[getattr(d,k,None) for k in ("x_cm","y_cm","depth_cm")],
            r.ascent_width,r.deck_ref,m[1]-r.deck_ref if m[1] else None,
            -pos[1]-s["tof"] if good and 0<s.get("tof",0)<300 else None,
            int(bool(good and r.fast_descent(pos))),r.axis.back_limit,r.buffered,
            r.D[0],r.deck_depth,r.c.distance-r.deck_depth if good else None,
            int(r.approach and not landing),r.depth.ascent_ref,int(d.early_lap.claimed_at is not None),
            *numbers(r.placement if t==0 and not landing else None),int(good and r.transit),
            *(post or (None,)*5),
            *[getattr(r.pad.log,k) if good else None for k in COLUMNS]])
        if t>0 and not landing:
            self.rows.append((t,err,-pos[1] if good else None,r.c.gap(pos) if good else None))

    def close(self,r,out):
        self.raw.release()
        self.hud.release()
        self.csv.close()
        out.update(guide_rejoins=r.guide.rejoins,marker=asdict(r.marker) if r.marker else None,
                   marker_used=bool(r.marker),deck_right_cm=r.D[0],
                   depth_mode="observer",
                   coarse_lock=bool(r.c.marker),dense_lock=bool(r.c.refined_marker),
                   handoff_eligible_s=r.tune.handoff_s,placement_target_px=r.placement_target.tolist(),
                   deck_depth_cm=r.deck_depth,events=r.events,trail_raw=[q.tolist() for q in r.guide.raw],
                   trail_aim=[q.tolist() for q in r.guide.path],deck_ref_px=r.deck_ref,
                   ascent_ref_px=r.ascent_width)
        out.update(pad_status=r.pad.status,pad_calibration=r.pad.reference,
                   pad_frames=r.pad.uses,guard_frames=r.pad.matches)
        valid=[x for x in self.rows if x[1] is not None]
        if valid:
            out["min_guard_gap_est_cm"]=min(x[3] for x in valid)
        if "GUIDE" in r.events:
            track=[x for x in self.rows if x[0]<=r.events["GUIDE"]]
            first=next((i for i,a in enumerate(track) if a[2] is not None and a[2]>=r.c.bottom),None)
            if first is not None:
                area=duration=0.
                for a,b in zip(track[first:],track[first+1:]):
                    dt=b[0]-a[0]
                    if dt<.15 and a[1] is not None and b[1] is not None:
                        area+=dt*(a[1]**2+b[1]**2)/2
                        duration+=dt
                if duration:
                    out.update(red_rmse_est_cm=(area/duration)**.5,measured_s=duration,
                               red_unknown_s=track[-1][0]-track[first][0]-duration)
        (self.folder/"summary.json").write_text(json.dumps(out,indent=2,default=float),encoding="utf8")


def landing(driver,r,rec,cam,start,out,sensor=None):
    """Keep L/E available even while waiting for the SDK reply."""
    r.rc=(0,0,0,0)
    out["land_attempts"]=[]
    def ask():
        record={"sent_s":clock()-start}
        out["land_attempts"].append(record)
        out["land_reply"]=record["reply"]=driver.land()
        record["reply_s"]=clock()-start
    worker=threading.Thread(target=ask)
    worker.start()
    last=clock()
    previous=0.
    light=PadLight()
    try:
        while True:
            ok,frame=cam.read()
            now=clock()
            if not ok:
                frame=np.zeros((*r.c.cam_shape,3),np.uint8)
            hud=np.zeros((720,1100,3),np.uint8)
            hud[:,:min(700,frame.shape[1])]=frame[:,:700]
            label(hud,"AUTO LAND SENT" if out.get("reason")=="after_C" else "LAND SENT",715,70,YELLOW,.72,2)
            label(hud,"Waiting for reply..." if worker.is_alive() else
                  "Land reply: "+("OK" if out.get("land_reply") else "UNCONFIRMED"),715,122)
            label(hud,"G = BACK TO MENU" if not worker.is_alive() else "Wait for G prompt",
                  715,178,YELLOW,.78,2)
            label(hud,"Only after props STOP",715,218,YELLOW,.65,2)
            label(hud,"F flag timestamp (optional)" if "flag_key_s" not in out else
                  f"Flag key {out['flag_key_s']:.2f} s",715,260)
            label(hud,"L = LAND AGAIN, only if it hovers",715,376)
            label(hud,"E emergency motor cut",715,419)
            key=show(hud)
            if ok and cam.read_at!=previous:
                previous=cam.read_at
                post=None
                if sensor is not None and now-start-out["land_request_s"]<2.3:
                    # Passive data only. Do not advance the controller or send RC.
                    try:
                        uv,width,valid,_,_=sensor.read(frame,1/30,False)
                        if valid and uv is not None:
                            g,score=(pad_survey.guards(r.pad.data[1],pad_survey.patch(frame,uv))
                                     if r.pad.ready else (None,None))
                            post=(*uv,width,r.c.front_span(uv,g),score)
                    except (cv.error,ValueError,ArithmeticError,IndexError) as exc:
                        # A failed optional measurement must not interrupt the LAND UI.
                        out["post_measurement_error"]=str(exc)
                        sensor=None
                rec.write(frame,hud,now-start,previous,r,(None,None,False,None,0),driver,True,post)
                light.observe(previous-start,frame,r.marker)
            if key==ord("e"):
                driver.emergency()
                out["reason"]="emergency_during_land"
                return
            if key==ord("f"):
                out.setdefault("flag_key_s",now-start)
            # A second "land" during the descent cancels the landing and the drone hovers (seen on 2026-12-25)
            if key==ord("l") and now-last>5:
                if worker.is_alive():
                    driver.retry_pending_land()
                else:
                    worker=threading.Thread(target=ask)
                    worker.start()
                last=now
            if key==ord("g") and not worker.is_alive():
                out.update(confirmed_after_s=now-start,ground_telemetry=on_ground(driver.get_state()))
                return
            time.sleep(.012)
    finally:
        worker.join()
        out.update(pad_flash_s=light.flash,pad_light_s=light.confirmed)


def race_loop(cfg,cal,course,bg,live,code,driver,cam,rec,out):
    r=Race(cfg,course,code)
    r.body_in_background=bool(out.get("body_candidate_in_background"))
    sensor=Sensor(cfg,course,bg)
    model=FieldModel(r) if not live and r.pad.ready else None
    mode="LIVE" if live else "SIM"
    prev=0.
    last_rc=0.
    last_hud=None
    start=None
    hz=30.
    handled=False
    try:
        while True:
            ok,frame=cam.read()
            stamp=cam.read_at
            now=clock()
            t=0. if start is None else now-start
            if ok and stamp>prev:
                dt=min(.1,max(.001,stamp-prev)) if prev else 1/30
                hz=.93*hz+.07/dt
                prev=stamp
                if start is not None and not live:
                    px,width=advance(driver,r,dt)
                    draw_field_drone(frame,*px,width)
                if start is None:
                    spot,peak=course.spot(frame)
                    m=(None,None,False,spot,peak)
                    r.placement=course.launch_center(frame) if live else None
                    if r.placement is not None:
                        out["last_placement_px"]=r.placement
                        out["placement_target_px"]=r.placement_target.tolist()
                else:
                    m=sensor.read(frame,dt,not r.started)
                    old=feedback(r)
                    obs=None
                    if model and r.phase in ("GUIDE","ALIGN"):
                        _,obs=model.sample(driver,course,t,m[1],r.pad.reference["guard_px"])
                    r.update(t,dt,driver,stamp if live else driver.last_t,m,frame=frame,observation=obs)
                    if driver.is_flying and not r.land:
                        driver.send_rc(*r.rc)
                        last_rc=clock()
                    if old!=feedback(r):
                        print(f"{t:.2f}   {feedback(r)}",flush=True)
                        announce(feedback(r))
                last_hud=render(frame,r,m,mode,t,driver.get_state(),start is not None,hz)
                rec.write(frame,last_hud,t,stamp,r,m,driver)
            else:
                if driver.is_flying and now-last_rc>=1/30 and not r.land:
                    driver.send_rc(*(r.rc if now-prev<.15 else (0,0,0,0)))
                    last_rc=now
                time.sleep(.002)
            if last_hud is None:
                key=cv.waitKey(1)&255
            else:
                key=show(last_hud)
            if key==ord("e") and start is not None:
                driver.emergency()
                handled=True
                out["reason"]="emergency"
                break
            if r.land or key in (*EXIT,ord("l")):
                out["reason"]="after_C" if r.land else "manual" if start is not None else "cancel"
                if start is not None:
                    out["land_request_s"]=clock()-start
                    if live:
                        landing(driver,r,rec,cam,start,out,sensor)
                    else:
                        if r.land:
                            extra,dx,dy=touchdown(driver,course,r.marker)
                            out.update(sim_touchdown_est_s=t+extra,dx_cm=dx,depth_error_cm=dy,
                                       whole_deck_est=bool(max(abs(dx),abs(dy))+course.guard<=course.deck_half))
                        driver.land()
                handled=True
                break
            if key==32 and start is None and last_hud is not None and ok:
                start=clock()
                out["space_video_s"]=start-rec.t0
                driver.takeoff_async(initial_up_cm=0)
    finally:
        if not handled and driver.takeoff_attempted:
            out["reason"]="interrupted"
            driver.land()
        rec.close(r,out)
        print({k:v for k,v in out.items() if not k.startswith("trail")})
        if out.get("reason")=="after_C":
            red=out.get("red_rmse_est_cm")
            value=f"{red:.2f} cm" if red is not None else "unknown"
            release="timeout" if r.events.get("alignment_timeout") else "aligned"
            print(f"{mode} {code} | SPACE to LAND request {out['land_request_s']:.2f} s"
                  f" | red RMSE estimate {value} | ALIGN {release}"
                  " | verify full landing separately.",flush=True)


def run(mode,profile,session,view="board"):
    live=mode=="LIVE"
    code=LASER_PROFILES[profile]
    if isinstance(PROFILES[code],str):
        raise ValueError(PROFILES[code])
    cfg=setup(live)
    if not CAL.exists():
        raise ValueError("First run 1 for ALIGN in the Laser menu.")
    cal=yaml.safe_load(CAL.read_text(encoding="utf8"))
    cfg["camera"].update(index=cal["index"],roi=cal["calibration"]["roi"])
    cfg["project"].update(trial=code,role=profile,session_id=session,launch_edge="below_A")
    cfg["project"]["early_after_send_s"]=PROFILES[code].handoff_s
    cfg["profile"]=asdict(PROFILES[code])
    cfg["project"]["scoring_view"]=view
    stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder=ROOT.parent/"logs"/f"{stamp}_laser_{profile}_{code}_{mode.lower()}"
    folder.mkdir(parents=True)
    print("Saving",folder)
    cap=open_camera_capture(cal["index"],cfg,preflight=True)
    d=rec=cam=None
    try:
        cfg["readback"]=capture_details(cap)
        cfg["alignment"]=cal
        save_yaml(folder/"config.yaml",cfg)
        cv.namedWindow(WIN,cv.WINDOW_AUTOSIZE)
        bg=background(cap,cal,cfg)
        if bg is None:
            return
        prepared=prepare_scene(cfg,cal,bg,folder)
        if prepared is None:
            return
        c,aligned=prepared
        auto_pose=None
        auto_pad=None
        if PROFILES[code].auto_camera_pose:
            from auto_align import pose_from_matrix
            a_cal=aligned["calibration"]
            pose=dict(a_cal.get("camera_pose") or pose_from_matrix(
                np.array(a_cal["board_cm_to_full_px"],float),cal["size"][0],cal["size"][1]))
            if (200.<=pose["camera_board"]<=800. and 30.<=pose["camera_height"]<=220.
                    and abs(pose["camera_right"])<=120.):
                c.apply_camera_pose(pose,cfg,bg)
                auto_pose=pose
                cfg["geometry"].update(camera_right=pose["camera_right"],
                                       camera_height=pose["camera_height"],
                                       camera_board=pose["camera_board"])
                if c.pad_ref is None and c.refined_marker is not None:
                    pad_survey.attach(cfg,cal,c,bg,aligned=aligned)
                print(f"L70 auto camera pose: dist={pose['camera_board']:.1f}cm  "
                      f"h={pose['camera_height']:.1f}cm  x={pose['camera_right']:+.1f}cm  "
                      f"({pose.get('source','homography')})")
                if c.refined_marker is not None:
                    m_pad=c.refined_marker
                    from_board=c.board_cm-m_pad.depth_cm
                    auto_pad=dict(right_cm=round(m_pad.right_cm,2),
                                  depth_cm=round(m_pad.depth_cm,2),
                                  from_board_cm=round(from_board,2),
                                  votes=m_pad.votes)
                    print(f"L70 auto pad: x={m_pad.right_cm:+.1f}cm  from_board={from_board:.1f}cm  "
                          f"(depth={m_pad.depth_cm:.1f}cm, votes={m_pad.votes})")
            else:
                print(f"L70 auto pose out of range {pose}; keeping geometry defaults.")
        if view=="camera":
            c.use_camera_view()
        cfg.update(alignment=aligned,original_alignment=cal,board_lock=c.board_lock,
                   marker_check=c.marker_check)
        if auto_pose is not None:
            cfg["auto_camera_pose"]=auto_pose
        if auto_pad is not None:
            cfg["auto_pad_pose"]=auto_pad
        save_yaml(folder/"config.yaml",cfg)
        print("Board registration:",c.board_lock,"H:",c.marker_check)
        print(f"B top {c.margin:.1f} px   floor {c.floor_margin:.1f} px")
        print(c.pad_status)
        if c.pad_ref:
            pad_survey.write_reference(*c.pad_ref,path=folder/"pad_used.npz")
        else:
            print("PAD BASE | no valid T2. Q then 1 / 2 to recalibrate.")
        if live:
            d=TelloUDPDriver(cfg)
            d.early_lap=launch_observer(code)
        else:
            d=demo(cfg,c,code)
        cam=ThreadedCamera(cap)
        if not d.connect():
            raise RuntimeError("No SDK link. Check Tello Wi-Fi.")
        bat=d.get_state().get("bat",0)
        if live and bat<cfg["drone"]["min_battery_pct"]:
            raise RuntimeError(f"Preflight battery {bat}%")
        rec=Recorder(folder,bg)
        out=dict(mode=mode,role=profile,code=code,pace=PROFILES[code].pace,view=view,session_id=session,reason="preflight",
                 board_lock=getattr(c,"board_lock",None),marker_check=c.marker_check,
                 auto_camera_pose=auto_pose,auto_pad_pose=auto_pad)
        if live:
            out["body_candidate_in_background"]=c.launch_center(bg) is not None
        if not rec.raw.writer.isOpened() or not rec.hud.writer.isOpened():
            rec.raw.release()
            rec.hud.release()
            rec.csv.close()
            raise RuntimeError("Video writer unavailable")
        class Crop:
            read_at=0.
            def read(self):
                ok,frame=cam.read()
                self.read_at=cam.read_at
                x,y,w,h=c.roi
                return ok,frame[y:y+h,x:x+w] if ok else None
        race_loop(cfg,cal,c,bg,live,code,d,Crop(),rec,out)
    finally:
        if d is not None:
            d.close()
            if live:
                d.save_command_log(folder/"commands.csv",rec.t0 if rec else clock())
        if cam:
            cam.release()
        else:
            cap.release()
        cv.destroyAllWindows()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["SIM","LIVE","ALIGN"])
    p.add_argument("profile",nargs="?",choices=LASER_PROFILES)
    p.add_argument("session",nargs="?")
    p.add_argument("--view",choices=["board","camera"],default="board",help="how the drone is scored: straight onto the board, or as the camera sees it")
    a=p.parse_args()
    if a.mode=="ALIGN":
        align()
    elif not a.profile or not a.session:
        p.error("Use ACFinal.cmd > T > SIM official or LIVE backup.")
    else:
        run(a.mode,a.profile,a.session,a.view)
