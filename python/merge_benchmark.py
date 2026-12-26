"""Monte-Carlo flights of the complete merged controller, faster than real time.

Figure on the board -> camera picture coordinates -> pose fit -> distance fusion -> mission -> simulated drone.
Both drones, both scoring views, all speeds and all figures; the errors are those of the TRUE simulated drone.
Example: python python/merge_benchmark.py --figures circle,square,hexagon --speeds fast,ultra --n 20
"""

from __future__ import annotations

import argparse
import copy
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import profiles
from board_geometry import BoardCamera
from depth_loop import SPAN_CM
from config_loader import load_config
from mission_manager import MissionManager, MissionPhase
from scene import FIGURES, BoardScene, figure
from score import score_lap
from tello_twin import TelloTwin, board_params, video_depth
from track_extractor import SceneReference, _orient_and_roll_closed_loop, _resample_by_spacing, _smooth_corners_within_band

FRAME_S, LATENCY_S = 1.0 / 29.97, 0.010
# What the narrow size measurement of P1 reports for the true distance (median of 55 laps, truth from the video)
TRUE_GAP = np.array([3.5, 17.8, 33.2, 48.6, 63.9, 77.2, 91.5, 105.2, 127.7, 191.8, 260.0])
SEEN_GAP = np.array([12.2, 27.0, 39.4, 53.9, 60.1, 64.0, 67.6, 70.2, 83.6, 116.7, 130.0])
_REF: Dict[Tuple[str, float, float], Tuple[SceneReference, BoardCamera]] = {}


def picture_reference(name: str, cfg: Dict[str, Any]) -> Tuple[SceneReference, BoardCamera]:
    """The centre line as the extraction delivers it, without drawing and analysing a picture."""
    key = (name, float(cfg["vision_track"]["corner_smooth_cm"]), float(cfg["vision_track"]["corner_smooth_max_offset_cm"]))
    if key not in _REF:
        import cv2

        cam = BoardCamera(968.0, 640.0, 360.0, pitch=np.radians(4.2))
        k = cam.distance / cam.focal_px
        t = cfg["vision_track"]
        pts = _resample_by_spacing(cam.to_picture(figure(name)), k, 2.5, closed=True, fallback_num_points=180)
        pts = _orient_and_roll_closed_loop(pts, "ccw", "bottom")
        mask = np.zeros((720, 1280), np.uint8)
        cv2.polylines(mask, [np.round(cam.to_picture(figure(name))).astype(np.int32).reshape(-1, 1, 2)], True, 255, int(20 / k))
        pts = _smooth_corners_within_band(pts, mask, k, True, float(t["corner_smooth_cm"]), float(t["corner_smooth_max_offset_cm"]), 2.5)
        _REF[key] = (SceneReference(waypoints_px=pts, closed_loop=True, red_mask=mask, sharp_px=cam.to_picture(figure(name))), cam)
    return _REF[key]


def polyline_distance(p: np.ndarray, line: np.ndarray) -> np.ndarray:
    a = np.vstack([line, line[:1]])
    seg = np.diff(a, axis=0)
    rel = p[:, None] - a[None, :-1]
    u = np.clip((rel * seg).sum(-1) / np.maximum(1e-9, (seg**2).sum(-1)), 0.0, 1.0)
    return np.sqrt(((rel - u[..., None] * seg) ** 2).sum(-1)).min(1)


def build(cfg: Dict[str, Any], opt: Dict[str, Any]) -> Dict[str, Any]:
    cfg = copy.deepcopy(cfg)
    cfg["camera"]["roi"] = [0, 0, 0, 0]  # the figures of this benchmark are given in the full picture
    profiles.apply_drone(cfg, f"drone{opt['drone']}")
    profiles.apply_view(cfg, opt["view"])
    profiles.apply_speed(cfg, opt["speed"])
    if opt.get("lap"):
        profiles.apply_lap(cfg, opt["lap"])
    if opt.get("experiment"):
        profiles.apply_experiment(cfg, opt["experiment"])
    for path, v in (opt.get("set") or {}).items():
        d = cfg
        keys = path.split(".")
        for k in keys[:-1]:
            d = d[k]
        d[keys[-1]] = v
    return cfg


def simulate(opt: Dict[str, Any], base: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = build(base or load_config(None), opt)
    ref, cam = picture_reference(opt["figure"], cfg)
    rng = np.random.default_rng(5000 + opt["seed"])
    p = board_params(rng, opt["drone"], opt.get("spread", 1.0))
    if opt.get("slip"):
        p = replace(p, slip_t=float(rng.uniform(5.0, 12.0)), slip_dv=float(opt["slip"]), slip_hold=float(opt.get("hold", 0.8)))
    video = opt.get("depth", "old") == "video"
    if video:
        p = video_depth(p, rng, opt.get("spread", 1.0))
    blank = np.zeros((720, 1280, 3), np.uint8)
    scene = BoardScene(cfg, ref, [blank])
    mission = opt["mission"](cfg, scene.ref, 1.0) if opt.get("mission") else MissionManager(cfg, scene.ref, 1.0)
    twin = TelloTwin(p, (scene.launch_x, -60.0), 0.0, -60.0, rng)
    handoff = float(cfg["drone"].get("early_takeoff_handoff_s", 2.3))
    k0 = float(cfg["drone"]["size_const"]) * (1.0 + float(rng.normal(0.0, 0.015)))
    tof_off, slow, t_prev, started, rows, i = float(rng.normal(1.0, 1.5)), 0.0, 0.0, False, [], 0
    first = float(rng.uniform(0, FRAME_S))
    # Errors of the distance sensors: view from below / above (size), offset and scale of the range finder
    view_bias, tof_scale = float(rng.normal(3.0, 6.0)), 1.0 + float(rng.normal(0.008, 0.012))
    hist: List[float] = []
    span_scale, blur, tof_slow = 1.0 + (float(np.clip(rng.normal(0.0, 0.02), -0.04, 0.04)) if video else 0.0), 0.0, 0.0
    scene.begin_takeoff()
    out: Dict[str, Any] = {}
    while True:
        t = first + i * FRAME_S
        i += 1
        if t > opt.get("t_max", 60.0):
            break
        twin.advance(t)
        h = -twin.y
        hist.append(h)
        x_m, y_m, _ = twin.measure()
        px = tuple(float(v) for v in cam.to_picture([(x_m, y_m)], cam.distance - twin.gap)[0])
        slow += -slow * FRAME_S / 1.5 + 4.0 * np.sqrt(2 * FRAME_S / 1.5) * float(rng.normal())
        seen_gap = twin.gap + view_bias * float(np.clip((h - 110.0) / 90.0, -0.8, 1.1)) + slow + float(rng.normal(0, 1.6))
        span = None
        if video:
            blur += -0.4 * blur + 4.2 * float(rng.normal())      # noise of the width: 5.7 cm, correlated over a few frames
            tof_slow += -tof_slow * FRAME_S / 1.0 + 2.0 * np.sqrt(2 * FRAME_S) * float(rng.normal())
            seen_gap = float(np.interp(twin.gap, TRUE_GAP, SEEN_GAP)) + 1.3 * slow + float(rng.normal(0, 1.6))
            ray = cam.R[2] @ np.array([x_m / ((cam.distance - twin.gap) / cam.distance), (y_m + 110.0) * cam.distance / (cam.distance - twin.gap), cam.distance])
            span = cam.focal_px * SPAN_CM * span_scale / (float(ray) * (1.0 - (twin.gap + blur) / cam.distance))
        size = k0 / max(200.0, cam.distance - seen_gap)
        tof = max(10.0, tof_scale * hist[max(0, len(hist) - 4)] - tof_off + tof_slow + float(rng.normal(0, 0.8))) if i % 3 == 0 else None
        dt = t - t_prev if t_prev else FRAME_S
        t_prev = t
        if t >= handoff and not started:
            scene.lock()
        scene.fuse(size, px, tof, dt, t > twin.p.lift_s, span)
        if t < handoff:
            continue
        if not started:
            mission.start_mission()
            started = True
        q = scene.to_mission(px)
        out = mission.step(dt, q, None, raw_wh_px=None, t_now=t, raw_px=q, gap_cm=scene.gap_cm, gap_rate_cm_s=scene.gap_rate, gap_loop=scene.loop)
        twin.command(t + LATENCY_S, out["rc"])
        mission.mark_sent(t + LATENCY_S)
        scene.sent(out["rc"])
        s = (cam.distance - twin.gap) / cam.distance
        rows.append((t, int(out["phase"]), twin.x, twin.y, twin.x / s, -110.0 + (twin.y + 110.0) / s, twin.gap, scene.gap_cm, out["rc"][0], out["rc"][1],
                     out["rc"][2], out.get("dbg", {}).get("lap", 0.0), float(out.get("guard", 0)), twin.vx, twin.vz, q[0], q[1]))
        if out["should_land"] or twin.crashed:
            break
    return dict(rows=np.array(rows), line=scene.line, white=scene.white, crashed=twin.crashed, wall=twin.wall_hit, mission=mission, scene=scene, twin=twin, last=out)


def fly(opt: Dict[str, Any]) -> Dict[str, float]:
    return measure(opt, simulate(opt))


def measure(opt: Dict[str, Any], r: Dict[str, Any]) -> Dict[str, float]:
    a = r["rows"]
    done = not r["crashed"] and a[-1, 0] < opt.get("t_max", 60.0) - 1.0
    col = (2, 3) if opt["view"] == "board" else (4, 5)
    if opt["view"] == "middle":          # the controller aims half-way between the two views
        a = a.copy()
        a[:, 2:4] = 0.5 * (a[:, 2:4] + a[:, 4:6])
        col = (2, 3)
    e = polyline_distance(a[:, list(col)], r["line"])
    trk = a[:, 1] == int(MissionPhase.TRACKING)
    # Part of the line that the drone never passed closer than 4 cm
    L = np.vstack([r["line"], r["line"][:1]])
    s_l = np.r_[0.0, np.cumsum(np.hypot(*np.diff(L, axis=0).T))]
    q = np.arange(0.0, s_l[-1], 1.0)
    pts = np.column_stack([np.interp(q, s_l, L[:, 0]), np.interp(q, s_l, L[:, 1])])
    way = a[:, list(col)]
    fine = np.arange(0, len(way) - 1, 0.25)
    way = np.column_stack([np.interp(fine, np.arange(len(way)), way[:, j]) for j in range(2)])
    miss = float((np.hypot(pts[:, None, 0] - way[None, :, 0], pts[:, None, 1] - way[None, :, 1]).min(1) > 4.0).sum())
    m = dict(ok=float(done), crash=float(r["crashed"]), wall=float(r["wall"]), total=float(a[-1, 0]), gap_min=float(a[:, 6].min()), gap_max=float(a[:, 6].max()),
             gap_rms=float(np.sqrt(np.mean((a[a[:, 1] == int(MissionPhase.TRACKING), 6] - 65.0) ** 2))) if (a[:, 1] == int(MissionPhase.TRACKING)).any() else np.nan,
             gap_top=float(np.median(a[a[:, 3] < -200.0, 6])) if (a[:, 3] < -200.0).any() else np.nan, gap_low=float(np.median(a[a[:, 3] > -72.0, 6])) if (a[:, 3] > -72.0).any() else np.nan,
             gap_err=float(np.sqrt(np.mean((a[:, 7] - a[:, 6]) ** 2))), guard=float(a[:, 12].sum()), min_h=float(-a[:, 3].max()), lap=float(a[-1, 11]), miss=miss)
    g = score_lap(a[:, 0], a[:, col[0]], a[:, col[1]], r["white"])
    m.update(grade=g["grade"] if g and not r["crashed"] else 0.0, g_rmse=g["rmse_cm"] if g else np.nan, g_time=g["time_s"] if g else np.nan, g_fin=float(bool(g and g["finished"])))
    if g:       # error of the first two seconds after the first touch of the red track, and of the rest
        w = (a[:, 0] >= g["start_s"]) & (a[:, 0] <= g["stop_s"])
        q = a[:, 0] < g["start_s"] + 2.0
        m.update(entry=float(np.sqrt(np.mean(e[w & q] ** 2))), rest=float(np.sqrt(np.mean(e[w & ~q] ** 2))) if (w & ~q).any() else np.nan)
    if trk.sum() > 10:
        on = trk | (a[:, 11] > 0.02)
        m.update(track=float(a[trk, 0][-1] - a[trk, 0][0]), rmse=float(np.sqrt(np.mean(e[trk] ** 2))), emax=float(e[trk].max()),
                 rmse_all=float(np.sqrt(np.mean(e[on] ** 2))), start=float(a[on, 0][0]), in25=float(np.mean(e[on] <= 2.5)), in5=float(np.mean(e[on] <= 5.0)),
                 vmax=float(np.hypot(a[trk, 13], a[trk, 14]).max()), vdown=float(a[trk, 14].max()))
    return m


def check_start(speeds: List[str]) -> List[str]:
    """A drone that still climbs fast when it begins to obey must start at the beginning of the lap, not near its end."""
    bad, base = [], load_config(None)
    for fig in ("circle", "square"):
        for sp in speeds:
            cfg = build(base, dict(drone=1, view="board", speed=sp))
            scene = BoardScene(cfg, picture_reference(fig, cfg)[0], [np.zeros((720, 1280, 3), np.uint8)])
            scene.lock()
            pc = MissionManager(cfg, scene.ref, 1.0).pc
            for v in (10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 80.0):
                pc.t = None
                for k in range(8):
                    pc.observe(k / 30.0, (scene.launch_x, -118.0 - v * k / 30.0))
                pc.begin(7 / 30.0)
                pc._wake_up(7 / 30.0, 0.0, -50.0, v, False)
                along = pc.ref.s_at(pc.th)
                if along > 90.0:
                    bad.append(f"{fig} {sp}: wakes up with {v:.0f} cm/s and starts {along:.0f} cm along the plan")
    return bad


def show(label: str, f: List[Dict[str, float]]) -> None:
    g = [q for q in f if q["ok"] and "rmse" in q] or [dict(total=np.nan, track=np.nan, rmse=np.nan, emax=np.nan, rmse_all=np.nan, in25=np.nan, in5=np.nan, start=np.nan, gap_err=np.nan, vmax=np.nan, vdown=np.nan, miss=np.nan)]
    c = lambda k: np.array([q[k] for q in g])
    q = [q for q in f if "grade" in q]
    v = lambda k: np.array([r.get(k, np.nan) for r in q])
    if q:
        print(f"{label:28s} 成績 {v('grade').mean():5.1f}（最低 {v('grade').min():5.1f}）RMSE {np.nanmean(v('g_rmse')):4.2f} cm，{np.nanmean(v('g_time')):4.1f} 秒，飛滿一圈 {v('g_fin').sum():.0f}/{len(q)}")
    if q:
        print(f"{'':28s} 離板 偏差 {np.nanmean(v('gap_rms')):4.1f} cm｜上邊 {np.nanmedian(v('gap_top')):3.0f}、底邊 {np.nanmedian(v('gap_low')):3.0f}｜最近 {np.nanmin(v('gap_min')):3.0f}、最遠 {np.nanmax(v('gap_max')):3.0f}｜前 2 秒 {np.nanmean(v('entry')):3.1f}、之後 {np.nanmean(v('rest')):3.1f} cm｜最低 5 % 的成績 {np.percentile(v('grade'), 5):5.1f}")
    print(f"{label:40s} ok {len([q for q in f if q['ok']]):3d}/{len(f):3d} crash {sum(q['crash'] for q in f):.0f} wall {sum(q['wall'] for q in f):.0f} | total {c('total').mean():5.1f} (p95 {np.percentile(c('total'), 95):5.1f}) "
          f"join {c('start').mean():4.1f} | RMSE {c('rmse_all').mean():4.2f} (p95 {np.percentile(c('rmse_all'), 95):4.2f}) max {c('emax').mean():4.1f} (p95 {np.percentile(c('emax'), 95):4.1f}) | <=2.5 {100 * c('in25').mean():3.0f}% <=5 {100 * c('in5').mean():3.0f}% | not flown {c('miss').mean():3.0f} cm (max {c('miss').max():3.0f}) | "
          f"gap min {min(q['gap_min'] for q in f):3.0f} err {c('gap_err').mean():4.1f} | v {c('vmax').mean():3.0f} down {c('vdown').mean():3.0f} low {min(q['min_h'] for q in f):3.0f} guard {np.mean([q['guard'] for q in f]):.1f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", default="circle,square")
    ap.add_argument("--speeds", default="safe,fast,ultra")
    ap.add_argument("--views", default="board,camera")
    ap.add_argument("--drones", default="1,2")
    ap.add_argument("--experiments", default="")
    ap.add_argument("--laps", default="P1", help="versions of the lap controller, e.g. P1,P2")
    ap.add_argument("--depth", default="video", choices=("video", "old"), help="forward / backward motion of the simulated drone")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--slip", type=float, default=0.0)
    ap.add_argument("--hold", type=float, default=0.8)
    ap.add_argument("--set", action="append", default=[], help="setting to override, e.g. controller.gap_hold.kp=0.5")
    ap.add_argument("--check", action="store_true", help="short standard set for run_tests.py: exit code 1 when a flight falls or is too inaccurate")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    a = ap.parse_args()
    if a.check:
        a.speeds, a.views, a.n, a.laps = ",".join(profiles.SPEEDS), "board", 6, ",".join(profiles.LAPS)
    import yaml

    extra = {k: yaml.safe_load(v) for k, v in (q.split("=", 1) for q in a.set)}
    t0 = time.time()
    figs = FIGURES if a.figures == "all" else a.figures.split(",")
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        todo = []
        for fig in figs:
            for speed in a.speeds.split(","):
                for view, lap in ((v, q) for v in a.views.split(",") for q in a.laps.split(",")):
                    for ex in a.experiments.split(","):
                        drones = [int(v) for v in a.drones.split(",")]
                        jobs = [dict(figure=fig, speed=speed, view=view, drone=drones[s % len(drones)], seed=s, experiment=ex, slip=a.slip, hold=a.hold, set=extra, lap=lap, depth="old" if a.check and lap == "P1" else a.depth) for s in range(a.n)]
                        todo.append((f"{fig} {speed} {view} {lap} {ex}", [pool.submit(fly, j) for j in jobs]))
        bad = 0
        for label, fs in todo:
            rs = [f.result() for f in fs]
            show(label, rs)
            bad += sum(not r["ok"] or r["crash"] > 0 or not r["g_fin"] or r["g_rmse"] > 9.0 for r in rs)
    print(f"elapsed {time.time() - t0:.0f}s")
    if a.check:
        wrong = check_start(a.speeds.split(","))
        print("\n".join(wrong) or "start of the lap: right for every speed of the drone")
        bad += len(wrong)
    if a.check and bad:
        raise SystemExit(f"{bad} simulated flights fell, did not finish the lap or were too far from the line")


if __name__ == "__main__":
    main()
