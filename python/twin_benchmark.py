"""Monte-Carlo benchmark of the complete MissionManager on the identified real-Tello twin (faster than real time).

Every flight runs the production state machine, controller and safety guard; only camera and drone are replaced by
`tello_twin.TelloTwin` with randomised plant parameters, take-off point, rc wake-up time, drafts and packet loss.

Examples (run inside Final/):
  python python/twin_benchmark.py                                  # circle + square + Theme 2, current config
  python python/twin_benchmark.py --controller legacy              # same flights with the controller flown on 12/22
  python python/twin_benchmark.py --tracks circle --slip --offsets # fall injection and take-off offset tests
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from config_loader import FINAL_DIR, load_config, load_photo_resized
from mission_manager import MissionManager, MissionPhase
from tello_twin import LaserOperator, TelloTwin, TwinParams, random_params

TRACKS = {
    # name: (mode, image, auto-calibrate: photos are resized on loading, so px2cm must be measured again)
    "circle": ("theme1", "logs/20261222_172748_theme1_live/bg.jpg", True),
    "square": ("theme1", "realPhotos/Square_crop.jpg", True),
    "theme2": ("theme2_race", "realPhotos/LaserDirect (1).jpg", True),
}
OFFSETS = [(0.0, -10.0), (0.0, -25.0), (11.0, -10.0), (0.0, 25.0), (-15.0, -15.0)]
FRAME_S = 1.0 / 29.97
LATENCY_S = 0.010  # frame arrival -> rc packet
_SCENES: Dict[Tuple[str, str], Any] = {}


class CentroidSmoother:
    """Kalman + adaptive EMA stage of the vision tracker (its output drives the legacy controller and the error log)."""

    def __init__(self, cfg: Dict[str, Any]):
        k, e = cfg["vision_drone"]["kalman"], cfg["vision_drone"]["adaptive_ema"]
        self.q = np.diag([float(k["q_pos"])] * 2 + [float(k["q_vel"])] * 2)
        self.r = np.eye(2) * float(k["r_pos"])
        self.lo, self.hi, self.step_px = float(e["alpha_min"]), float(e["alpha_max"]), float(e["vel_scale_px"])
        self.x: Optional[np.ndarray] = None

    def update(self, z: np.ndarray, dt: float) -> Tuple[float, float]:
        if self.x is None:
            self.x, self.p, self.out = np.r_[z, 0.0, 0.0], np.eye(4) * 50.0, z.copy()
        else:
            a = np.eye(4)
            a[0, 2] = a[1, 3] = dt
            p = a @ self.p @ a.T + self.q
            g = p[:, :2] @ np.linalg.inv(p[:2, :2] + self.r)
            x = a @ self.x
            self.x = x + g @ (z - x[:2])
            self.p = p - g @ p[:2]
            w = self.lo + (self.hi - self.lo) * min(1.0, float(np.linalg.norm(z - self.out)) / self.step_px)
            self.out = w * self.x[:2] + (1.0 - w) * self.out
        return float(self.out[0]), float(self.out[1])


def load_scene(name: str, config: Optional[str]) -> Tuple[Dict[str, Any], Any, float]:
    """Track extraction exactly as in main.py (photo -> optional auto-calibration -> waypoints)."""
    key = (name, str(config))
    if key not in _SCENES:
        from auto_calibrate import apply_auto_calibration_to_cfg, run_auto_calibration
        from track_extractor import extract_scene_reference

        mode, image, calibrate = TRACKS.get(name, ("theme1", name, True))
        cfg = load_config(config)
        cfg["project"].update(mode=mode, dry_run=True, sim_plant="real_tello")
        path = Path(image) if Path(image).is_absolute() else FINAL_DIR / image
        img = load_photo_resized(path, int(cfg["camera"]["width"]), int(cfg["camera"]["height"]))
        ref = None
        if calibrate:
            res = run_auto_calibration([img], cfg, mode=mode, known_cm=150.0, compute_roi=False)
            if res.ok:
                apply_auto_calibration_to_cfg(cfg, res, write_yaml=False)
                ref = res.ref
        _SCENES[key] = (cfg, ref if ref is not None else extract_scene_reference(img, cfg), float(cfg["camera"]["px2cm"]))
    return _SCENES[key]


def simulate(job: Tuple[str, int, Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, bool, TelloTwin]:
    """One simulated flight; returns rows (t, phase, x, y, vx, vz, gap), the centre line [cm], closed flag and the plant."""
    name, seed, opt = job
    cfg, ref, px2cm = load_scene(name, opt["config"])
    cfg = copy.deepcopy(cfg)
    cfg["controller"]["path_tracker"] = opt["controller"]
    if opt["controller"] == "predictive":
        cfg["controller"]["predictive"].update(opt["speeds"], **({"theme2_fast": None} if opt["speeds"] else {}))
    if opt.get("wall_guard") is False:  # as flown on 2026-12-22
        cfg["controller"].setdefault("wall_guard", {})["enabled"] = False
    rng = np.random.default_rng(1000 + seed)
    p = random_params(rng, opt["spread"])
    if opt.get("offset"):
        p = replace(p, hover_dx=opt["offset"][0], hover_dy=opt["offset"][1])
    if opt.get("battery"):  # sagging battery: weaker and slower response
        p = replace(p, kx=0.88 * p.kx, kz=0.85 * p.kz, wx=0.90 * p.wx, wz=0.90 * p.wz)
    if opt.get("slip"):
        p = replace(p, slip_t=float(rng.uniform(6.0, 15.0)), slip_dv=float(opt["slip"]))
    if opt.get("near_wall"):  # pad too close to the wall and a steady draft that pushes the drone toward it
        p = replace(p, wall_gap=float(rng.uniform(14.0, 45.0)), by=float(rng.uniform(1.0, 6.0)))
    mission = MissionManager(cfg, ref, px2cm)
    if opt["scale"] != 1.0:
        mission.set_speed_scale(opt["scale"])
    wps = ref.waypoints_px * px2cm
    y_low = float(wps[:, 1].max())
    twin = TelloTwin(p, (float(wps[0, 0]), float(wps[0, 1])), y_low + 60.0, y_low, rng)
    handoff = float(cfg["drone"].get("early_takeoff_handoff_s", 2.3))
    t_prev, started, rows, k, phase0 = 0.0, False, [], 0, float(rng.uniform(0, FRAME_S))
    smoother = CentroidSmoother(cfg)
    person: Optional[LaserOperator] = None
    if not ref.closed_loop:
        cm = lambda q: None if q is None else tuple(float(v) * px2cm for v in q)
        person = LaserOperator(cm(ref.zone_b_px), cm(ref.zone_c_px), cm(ref.obstacle_bbox), np.random.default_rng(seed), opt.get("lead", 40.0))
    hidden_px = float(cfg["vision_laser"].get("ignore_drone_radius_px", 35.0))  # the detector ignores spots on the drone
    while True:
        t = phase0 + k * FRAME_S
        k += 1
        if t > 60.0:
            break
        twin.advance(t)
        x, y, w = twin.measure()
        if t < handoff:
            continue
        if not started:
            mission.start_mission()
            started, t_prev = True, t - FRAME_S
        raw = (x / px2cm, y / px2cm)
        smooth = smoother.update(np.array(raw), t - t_prev)
        laser = None
        if person is not None and mission.phase == MissionPhase.LASER_GUIDANCE:
            spot = person.spot(t, (twin.x, twin.y))
            if spot is not None and np.hypot(spot[0] / px2cm - raw[0], spot[1] / px2cm - raw[1]) > hidden_px:
                laser = (spot[0] / px2cm, spot[1] / px2cm)
        wh = (w / px2cm, 0.55 * w / px2cm)
        shadow = twin.shadow_gap_cm()
        if opt.get("false_shadow"):  # lamp behind the camera: a dark rim that never leaves the drone
            shadow = 3.0
        out = mission.step(t - t_prev, smooth, laser, raw_wh_px=wh, t_now=t, raw_px=raw,
                           wall_gap_px=None if shadow is None else shadow / px2cm)
        t_prev = t
        twin.command(t + LATENCY_S, out["rc"])
        mission.mark_sent(t + LATENCY_S)
        rows.append((t, int(out["phase"]), twin.x, twin.y, twin.vx, twin.vz, twin.gap))
        if out["should_land"] or twin.crashed:
            break
    return np.array(rows), wps, ref.closed_loop, twin


def fly(job: Tuple[str, int, Dict[str, Any]]) -> Dict[str, float]:
    """One simulated flight; returns its performance figures."""
    return _metrics(*simulate(job))


def _metrics(rows: np.ndarray, wps: np.ndarray, closed: bool, twin: TelloTwin) -> Dict[str, float]:
    trk = rows[rows[:, 1] == int(MissionPhase.TRACKING)]
    landed = not twin.crashed and rows[-1, 0] < 59.0 and len(trk) > 20
    out = dict(ok=float(landed), crash=float(twin.crashed), wall=float(twin.wall_hit), total=float(rows[-1, 0]),
               gap_min=float(rows[:, 6].min()), gap_end=float(rows[-1, 6]), gap_max=float(rows[:, 6].max()),
               min_h=float(twin.floor - rows[:, 3].max()))
    if len(trk) < 5:
        return dict(out, track=np.nan, rmse=np.nan, rmse_all=np.nan, p90=np.nan, max=np.nan, start=np.nan, vx=np.nan, vdown=np.nan)
    a = np.vstack([wps, wps[:1]]) if closed else wps
    seg = np.diff(a, axis=0)

    def distance(r: np.ndarray) -> np.ndarray:
        rel = r[:, None, 2:4] - a[None, :-1]
        u = np.clip((rel * seg).sum(-1) / np.maximum(1e-9, (seg**2).sum(-1)), 0.0, 1.0)
        return np.sqrt(((rel - u[..., None] * seg) ** 2).sum(-1)).min(1)

    e = distance(trk)
    entry = rows[(rows[:, 0] >= twin.p.t_wake + 0.2) & (rows[:, 0] <= trk[-1, 0])]  # from the first reaction to rc
    return dict(out, track=float(trk[-1, 0] - trk[0, 0]), rmse=float(np.sqrt(np.mean(e**2))), p90=float(np.percentile(e, 90)),
                rmse_all=float(np.sqrt(np.mean(distance(entry) ** 2))),
                max=float(e.max()), start=float(trk[0, 0]), vx=float(np.abs(trk[:, 4]).max()), vdown=float(trk[:, 5].max()))


def report(label: str, flights: List[Dict[str, float]]) -> Dict[str, float]:
    good = [f for f in flights if f["ok"]]
    col = lambda k: np.array([f[k] for f in good]) if good else np.array([np.nan])
    row = dict(
        n=len(flights), done=100.0 * len(good) / max(1, len(flights)), crash=sum(f["crash"] for f in flights),
        wall=sum(f["wall"] for f in flights), total=col("total").mean(), total_p95=np.percentile(col("total"), 95),
        track=col("track").mean(), rmse=col("rmse").mean(), rmse_p95=np.percentile(col("rmse"), 95), p90=col("p90").mean(),
        rmse_all=col("rmse_all").mean(),
        max=col("max").mean(), max_p95=np.percentile(col("max"), 95), min_h=min(f["min_h"] for f in flights),
    )
    print(
        f"{label:34s} n={row['n']:3d} landed {row['done']:5.1f}% crash {row['crash']:.0f} wall {row['wall']:.0f} | "
        f"total {row['total']:5.2f}s (p95 {row['total_p95']:5.2f}) track {row['track']:5.2f}s | "
        f"RMSE {row['rmse']:4.2f} (p95 {row['rmse_p95']:4.2f}, with entry {row['rmse_all']:4.2f}) P90 {row['p90']:4.1f} max {row['max']:4.1f} (p95 {row['max_p95']:4.1f}) cm | "
        f"lowest {row['min_h']:.0f} cm",
        flush=True,
    )
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description="Monte-Carlo benchmark on the identified real-Tello twin")
    ap.add_argument("--config", default=None)
    ap.add_argument("--tracks", default="circle,square,theme2", help="comma list of circle, square, theme2 or image paths")
    ap.add_argument("--n", type=int, default=40, help="flights per scenario")
    ap.add_argument("--controller", choices=["predictive", "legacy"], default="predictive")
    ap.add_argument("--spread", type=float, default=1.0, help="plant variation (1 = spread seen between real flights)")
    ap.add_argument("--scale", type=float, default=1.0, help="speed scale (HUD keys [ and ])")
    ap.add_argument("--vx", type=float), ap.add_argument("--vup", type=float), ap.add_argument("--vdown", type=float)
    ap.add_argument("--slip", action="store_true", help="add fall-injection scenarios")
    ap.add_argument("--offsets", action="store_true", help="add the five take-off offsets of the handover report")
    ap.add_argument("--near-wall", action="store_true", help="add take-off too close to the wall with a draft toward it")
    ap.add_argument("--battery", action="store_true", help="add the sagging-battery scenario")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    args = ap.parse_args()

    speeds = {k: v for k, v in (("cruise_vx_cm_s", args.vx), ("climb_cm_s", args.vup), ("descent_cm_s", args.vdown)) if v}
    base = dict(config=args.config, controller=args.controller, speeds=speeds, spread=args.spread, scale=args.scale)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        todo = []
        for name in [s.strip() for s in args.tracks.split(",") if s.strip()]:
            short = Path(name).name
            cases = [(short, {})]
            if args.battery:
                cases.append((f"{short} low battery", {"battery": True}))
            if args.near_wall:
                cases.append((f"{short} near the wall", {"near_wall": True}))
            if args.offsets:
                cases += [(f"{short} offset ({dx:+.0f},{dy:+.0f}) cm", {"offset": (dx, dy)}) for dx, dy in OFFSETS]
            if args.slip:
                cases += [(f"{short} fall injection {dv:.0f} cm/s", {"slip": dv}) for dv in (50.0, 90.0)]
            for label, extra in cases:
                todo.append((label, [pool.submit(fly, (name, s, dict(base, **extra))) for s in range(args.n)]))
        for label, futures in todo:
            report(f"[{args.controller}] {label}", [f.result() for f in futures])
    print(f"elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
