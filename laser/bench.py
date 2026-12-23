"""Reproducible offline A-D trials. No local logs, camera, SDK or operator required."""
import csv
import argparse
import numpy as np
from course import ROOT, setup, Course, Sensor
from race import Race, PROFILES, TRIALS
from tello_driver import SimulatedTelloDriver,FieldVelocity
from early_lap import EarlyLap
from field_profile import draw_field_drone

OUT=ROOT/"sim_results"

# Session 034320, chronological completed A-D attempts. First three columns
# are apparent ascent width (px), lateral offset (cm) and height at 2.5 s (cm).
# Next three are effective drift cm/s during GUIDE above/below 178 cm and
# ALIGN. Fitted from delta(365*(55.55/filtered_width-1))/dt minus mean rc_b
# lagged .70 s, assuming unit pitch gain. These absorb perspective, rotation,
# plant and measurement error. Last column is assumed residual drift after
# LAND, grouped by observed width change. Positive is toward the board.
CASES = (
    (52.20, 2.84, 59.6, -9.7,  0.0, -6.6, -2),
    (53.62, 5.57, 67.1,  5.9, 12.0, 12.9,  5),
    (53.21, 1.28, 74.0,  7.9, 15.8, 16.1,  5),
    (51.25, 2.62, 78.3,  6.8, 11.1, 16.0,  5),
    (55.08, 4.15, 73.8,  0.4, 14.2,  8.8,  5),
    (55.56, 4.04, 75.0, -1.9,  7.6, 14.1,  1),
    (56.04, 4.12, 75.3, -0.4, 11.5, -2.7,  5),
    (55.10, 2.95, 77.2,  2.6, 19.7, 11.3,  1),
    (54.22, 1.91, 78.0, -3.8,  9.4,  3.3,  5),
    (55.14, 2.10, 65.0, -3.6, 12.2,  2.0,  1),
    (55.07, 5.38, 68.1, -6.1, 15.1,  5.0,  5),
    (56.04, 5.68, 70.7, -1.5, 10.6,  7.0,  1),
)


def init_sim(cfg,course,seed=0):
    np.random.seed(seed)
    driver=SimulatedTelloDriver(cfg)
    driver.configure_projection(course)
    # Robust 0.4-s displacement fits, session 030750. Optical silhouette
    # scale reflects the successful D approaches, not the guard envelope.
    driver.plant.axes=[[.3943,.6357,1.7862,1.0795,1.5275,.8815],
                       [.2667,.2024,.4847,1.9155,.5112,.4962]]
    driver.plant.left_rate=driver.plant.turn_rate=[0.]*3  # remove square-specific legs
    driver.vx_filter,driver.vz_filter=[
        FieldVelocity(gain,delay,tau,power) for delay,tau,gain,power,_,_ in driver.plant.axes]
    driver.span_product=55.55*course.deck_scale*course.nominal
    driver.plant.depth_rate=[1.,-2.,2.,1.,0.]
    driver.depth_wind_cm_s=0.
    driver.drift_case=(3.,6.,4.,1.)
    driver.initial_drift=0.
    driver.early_lap=EarlyLap("S16")
    driver.plant.rng=np.random.default_rng(220301+seed)
    ix=(seed-1)%len(CASES)
    driver.rc_to_vel=1.
    # Measured heights at 2.5 s and ToF differ. Preserve that difference
    # so the normal image + telemetry handoff can be late for a low ascent.
    h=CASES[ix][2] if seed else 69.
    driver.plant.climb_cm=(np.asarray(driver.plant.climb_cm)*h/76.6).tolist()
    driver.plant.tof=np.maximum(10,np.asarray(driver.plant.climb_cm)+3.5).tolist()
    if seed:
        width,off,_,*driver.drift_case=CASES[ix]
        driver.initial_drift=course.nominal*(55.55/width-1.)
        driver.vx_filter.delay_s += (.055,-.035,.025)[seed%3]
        driver.vz_filter.delay_s += (.035,.012,-.025)[seed%3]
        driver.vx_filter.gain *= (.95,1.04,1.)[seed%3]
        # Apparent X on the nominal plane during 25-62 cm ascent. A coupled
        # placement / drift scenario, not a measurement of the physical start.
        driver.launch_x=(course.start_x+off)*(1.+driver.initial_drift/course.nominal)
    return driver


def advance(driver,race,dt):
    leg={"UP1":0,"LEFT":1,"UP2":1,"RIGHT":2,"ARC":2,"LIGHT B":3,"GUIDE":3,"ALIGN":4}.get(race.phase,0)
    before,late,align,_=driver.drift_case
    driver.plant.depth_rate[3]=late if driver.y_cm>-178. else before
    driver.plant.depth_rate[4]=align
    x,z=driver.step_physics(dt=dt,leg=leg)
    if driver.takeoff_pending and not driver.is_flying:
        driver.depth_cm=race.c.nominal+driver.initial_drift*np.clip((driver.climb_clock-.7)/.85,0.,1.)
    return race.c.pixels([x,z],driver.depth_cm),driver.projected_span_px()


def touchdown(driver,c):
    # Approximate observed 1.5-1.8 s from land send to touchdown at 40-45 cm.
    x,depth,h=driver.x_cm,driver.depth_cm,-driver.y_cm
    dt=1/30
    vx=driver.vx_filter.y
    vy=driver.vy_filter.y+driver.drift_case[2]
    ts=0.
    while h> -c.D[1]+2.5:
        vx*=np.exp(-dt/.32)
        vy*=np.exp(-dt/.35)
        x+=vx*dt
        depth+=(vy+driver.drift_case[3]*np.exp(-ts/1.5))*dt
        ts+=dt
        h-=dt*min(27.,max(0.,ts-.65)*95.)
    dx,dy=x-c.D[0],depth-c.deck_depth
    return ts,dx,dy


def simulate(cal,bg,code,fast,seed,vision=False,debug=False,span_offset=0.,centered=False,gain=1.):
    import fixtures
    cfg=setup()
    c=Course(cfg,cal,bg)
    race=Race(cfg,c,code)
    d=init_sim(cfg,c,seed)
    d.rc_to_vel=gain
    if centered:
        d.launch_x=(c.start_x+(-1.,1.,3.)[seed%3])*(1.+d.initial_drift/c.nominal)
    d.span_product+=span_offset*c.nominal
    sensor=Sensor(cfg,c,bg) if vision else None
    d.takeoff()
    rows=[]
    dt=1/30
    min_gap=1e3
    errors=[]
    projected=[]
    after_left=[]
    back_s=0.
    last=None
    # Offline horizon only. The LIVE controller has no race timeout.
    for i in range(1200):
        t=i*dt
        px,width=advance(d,race,dt)
        truth=np.array([d.x_cm,d.y_cm])
        spot=None
        if race.phase in ("LIGHT B","GUIDE"):
            elapsed=t-race.events["GUIDE"] if "GUIDE" in race.events else -1.
            spot=fixtures.pen(c,elapsed,fast,seed)
        if vision:
            frame=fixtures.dot(bg.copy(),c,spot)
            draw_field_drone(frame,*px,width)
            m=sensor.read(frame,dt,not race.started)
        else:
            m=(px,c.front_span(px,round(width)),True,spot,100)
        rc=race.update(t,dt,d,d.last_t,m)
        d.send_rc(*rc)
        if race.phase in ("GUIDE","ALIGN") and rc[1]<=-14:
            back_s+=dt
        gap=c.gap(truth)
        min_gap=min(gap,min_gap)
        if (-truth[1]>=c.bottom or errors) and "GUIDE" not in race.events:
            errors.append(c.error_cm(truth))
        if m[2] and race.pos is not None and (-race.pos[1]>=c.bottom or projected) and "GUIDE" not in race.events:
            projected.append(c.error_cm(race.pos))
            if "LEFT" in race.events:
                after_left.append(projected[-1])
        if debug and (race.phase!=last or (race.phase=="GUIDE" and i%15==0)):
            print(round(t,2),race.phase,truth.round(1),race.goal.round(1),race.guide.status,
                  race.guide.index,len(race.guide.path),round(gap,1),round(d.depth_cm-c.nominal,1))
        last=race.phase
        rows.append([t,race.phase,*truth,d.depth_cm,*race.goal,*rc,gap,*(
            m[3] if m[3] is not None else ("","")),race.guide.index,len(race.guide.path)])
        if race.land:
            break
    if debug or vision:
        with (OUT/f"round4_{code}_{int(fast)}_{seed}_{int(vision)}_{span_offset}_{gain}.csv").open("w",newline="") as f:
            w=csv.writer(f)
            w.writerow("time phase x z depth gx gz roll pitch throttle yaw clearance spotx spotz cursor trail".split())
            w.writerows(rows)
    land,dx,dy=touchdown(d,c) if race.land else (np.nan,)*3
    e=race.events
    passedB=any(r[1]=="GUIDE" and c.in_box(np.asarray(r[2:4]),c.B) for r in rows)
    passedC=any(r[1]=="ALIGN" and c.in_box(np.asarray(r[2:4]),c.C) for r in rows)
    if debug:
        print(e,"touchdown",round(t+land,2),round(dx,1),round(dy,1))
    return dict(code=code,fast=int(fast),seed=seed,vision=int(vision),phase=race.phase,offset=span_offset,gain=gain,
                left_s=e.get("LEFT"),B_s=e.get("GUIDE"),C_s=e.get("ALIGN"),land_cmd_s=e.get("LAND"),
                est_touch_s=t+land,rmse_cm=np.sqrt(np.mean(np.square(errors))),
                rmse_est_cm=np.sqrt(np.mean(np.square(projected))) if projected else None,
                later_est_cm=np.sqrt(np.mean(np.square(after_left))) if after_left else None,
                back_s=back_s,guard_gap_cm=min_gap,dx_cm=dx,depth_err_cm=dy,timeout=e.get("alignment_timeout"),
                B=passedB,C=passedC,whole_deck=bool(max(abs(dx),abs(dy))+c.guard<=c.deck_half),
                observed_B=any(c.in_box(np.array(r[2:4]),c.B) for r in rows),
                observed_C=any(c.in_box(np.array(r[2:4]),c.C) for r in rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--vision",action="store_true")
    parser.add_argument("--debug",action="store_true")
    parser.add_argument("--seeds",type=int,default=4)
    parser.add_argument("--codes",nargs="+",choices=PROFILES,default=list(TRIALS))
    parser.add_argument("--batch",action="store_true")
    parser.add_argument("--centered",action="store_true")
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--stress",action="store_true",help="perturb optical span by +/- 1 px")
    modes.add_argument("--transfer",action="store_true",help="faster pen, pitch gain 0.8 and 1.2")
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    import fixtures
    _,_,bg,cal=fixtures.scene()
    name="round4_"+("batch_" if args.batch else "demo_")+("centered_" if args.centered else "")+("vision_" if args.vision else "")+("stress.csv" if args.stress else "transfer.csv" if args.transfer else "results.csv")
    with (OUT/name).open("w",newline="") as f:
        w=None
        for code in args.codes:
            for seed in (range(1,len(CASES)+1) if args.batch else range(args.seeds)):
                trials=[(fast,ofs) for fast in ((False,) if args.batch else (False,True))
                         for ofs in ((-1.,1.) if args.stress else (0.,))]
                cases=[(True,0.,gain) for gain in (.8,1.2)] if args.transfer else [(fast,ofs,1.) for fast,ofs in trials]
                for fast,offset,gain in cases:
                    row=simulate(cal,bg,code,fast,seed,args.vision,args.debug,offset,args.centered,gain)
                    if w is None:
                        w=csv.DictWriter(f,fieldnames=list(row))
                        w.writeheader()
                    w.writerow(row)
                    f.flush()
                    print(" ".join(f"{v:.2f}" if isinstance(v,float) else str(v) for v in row.values()),flush=True)
