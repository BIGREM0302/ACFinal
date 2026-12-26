"""第三關的批次模擬：一個版本真的上場前，先看它大約會拿幾分。

    python laser/race_bench.py L68 L69F            兩個版本各飛 60 趟（約 10 秒）
    python laser/race_bench.py L69F -n 200         趟數多一點，差 0.2 秒以內的比較才看得準
    python laser/race_bench.py L69F --wind         開窗、有風往鏡頭吹（2026-12-25 21:27 那一趟）
    python laser/race_bench.py L69F --view camera  評分修正關
    python laser/race_bench.py L69F --set light_limits=(50,60) dwell_s=.5     試參數，不改檔案

用的是真正的 Race 程式，只有飛機、雷射筆和相機是模擬的，數值取自 2026-12-25 的 46 趟實飛：
左右與上下的反應、起飛後多久才聽指令、前後漂移、量到的機身大小誤差、降落後的滑移。
分數 = 到 C 的秒數 + 出紅線次數 + 3 x 碰黑色 - 3（停在平台上）。模擬比較版本的好壞，不保證實飛的數字。
"""
import argparse
import ast
import contextlib
import copy
import io
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
HERE = Path(__file__).resolve().parent
LASER = Path(os.environ.get("LASER_DIR", HERE))         # another copy of the program, to compare with an older state
sys.path[:0] = [str(LASER), str(LASER.parent / "python")]
import numpy as np

DT = 1 / 30
# x = left/right, z = up/down: gain [cm/s per RC], dead zone [RC], natural frequency, damping, delay [s]; y: forward/back
PLANT = {1: dict(x=(2.19, 5.7, 3.0, 1.28, .20), z=(1.14, 18., 4.5, .74, .10), y=(1.27, 3.7, 3.0, .9, .15)),
         2: dict(x=(1.98, 5.7, 3.0, 1.28, .20), z=(1.19, 18., 4.5, .74, .10), y=(1.15, 3.7, 3.0, .9, .15))}
# Drift to the board [cm/s] in the nine flights of L68, mean and spread
DRIFT = {"LEFT": (6, 5), "UP2": (3, 5), "RIGHT": (-6, 3), "ARC": (4, 4), "LIGHT B": (3, 5), "GUIDE": (0, 4), "ALIGN": (0, 3)}
WIND = {"RIGHT": -31, "ARC": -20, "LIGHT B": -14, "GUIDE": -14, "ALIGN": -8}
REAL_DRONE_CM = 17.85


class Plant:
    def __init__(self, rng, gain, dead, wn, zeta, delay):
        self.gain, self.dead = gain * rng.normal(1, .07), dead * rng.normal(1, .10)
        self.wn, self.zeta = wn * rng.normal(1, .08), zeta
        self.queue = [0.] * max(1, round((delay + rng.normal(0, .015)) / DT))
        self.v = self.a = 0.

    def step(self, rc):
        self.queue.append(rc)
        u = self.queue.pop(0)
        w = math.copysign(max(0., abs(u) - self.dead) * self.gain, u)
        for _ in range(4):
            self.a += DT / 4 * (self.wn ** 2 * (w - self.v) - 2 * self.zeta * self.wn * self.a)
            self.v += DT / 4 * self.a
        return self.v


class Drone:
    """What Race needs from the driver, plus the true state."""

    # Lap flights, commands from 2.3 s on (82 flights): when the drone begins to obey [s], height at that time [cm]
    OBEYS = ((0, .1, .25, .5, .75, .9, 1), (2.3, 2.42, 2.5, 2.7, 3.15, 3.7, 4.2))
    HEIGHT = ((0, .05, .1, .25, .5, .75, .9, .95, 1), (23, 51, 58, 72, 80, 84, 91, 95, 131))    # after 2.3 s, all 62 flights
    CLIMB = ((0, .05, .1, .25, .5, .75, .9, .95, 1), (-17, -11, -7, -1, 5, 9, 10, 11, 12))      # [cm/s] by itself until it obeys

    def __init__(self, c, rng, number, quick=False):
        self.c, self.rng, self.number, self.quick = c, rng, number, quick
        self.x_cm = c.start_x - 2. + rng.normal(0, 3.)
        self.y_cm = 0.
        self.depth_cm = c.nominal - 7. + rng.normal(0, 4.)
        self.top = rng.normal(98., 6.) if rng.random() < .08 else rng.normal(86.5, 4.)      # height of the first hover
        self.is_flying, self.takeoff_pending = False, True
        # When it obeys rc after the start: a quarter of the flights before 2.9 s, half before 3.4 s, one in ten after 5.3 s
        self.wake = 2.15 + max(.35, min(8., 1.2 * math.exp(.75 * rng.normal())))
        self.start = 2.15
        if quick:
            self.start, self.climb = 2.2, np.interp(rng.random(), *self.CLIMB)
            self.top, self.wake = np.interp(rng.random(), *self.HEIGHT), max(2.3, np.interp(rng.random(), *self.OBEYS))
        self.plants = [Plant(rng, *PLANT[number][k]) for k in "xzy"]
        self.rc = (0, 0, 0, 0)
        self.last_t = 0.
        self.age = 0.
        self.hover_drift = rng.normal(0, 3., 2)

    def get_state(self):
        return dict(bat=90, tof=round(max(10., -self.y_cm)), h=round(-self.y_cm), pitch=0, roll=0, yaw=0,
                    state_age_ms=self.age * 1e3 + 20.)

    def try_early_lap(self, *_):
        if self.last_t >= self.start:
            self.is_flying, self.takeoff_pending = True, False
            return True
        return False

    def send_rc(self, *rc):
        self.rc = rc

    def step(self, t, drift):
        self.last_t = t
        if t < 2.15:
            self.y_cm = -self.top * min(1., max(0., (t - .8) / 1.2)) ** .8
            return
        if t < self.wake:
            if self.quick:
                self.y_cm -= self.climb * DT
            self.x_cm += self.hover_drift[0] * DT
            self.depth_cm += self.hover_drift[1] * DT
            return
        a, b, c, _ = self.rc
        self.x_cm += self.plants[0].step(a) * DT
        self.y_cm += self.plants[1].step(-c) * DT
        self.depth_cm += (self.plants[2].step(b) + drift) * DT


def pen_path(c, rng):
    """The way of the green dot: left past the black block, down, back to C."""
    side = c.lo[0] - rng.uniform(9., 17.)
    b = c.B[1] + rng.normal(0, 2.)
    p = np.array([c.B, [side - 2, b], [side - 4, b + 15], [side - 4, c.C[1] - 25], c.C])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return s, p


def fly(job):
    code, seed, opt = job
    import fixtures
    import race as R
    from depth_axis import size_at_nominal
    from pad_control import Observation
    from simulation import FieldModel
    quiet = contextlib.redirect_stdout(io.StringIO())
    if not hasattr(fly, "scene"):
        with quiet:
            fly.scene = fixtures.scene(True, (3., -5.))
        fly.base = dict(R.PROFILES)
    cfg, c = copy.deepcopy(fly.scene[0]), copy.deepcopy(fly.scene[1])
    R.PROFILES[code] = replace(fly.base[code], **opt.get("set", {}))
    rng = np.random.default_rng(seed)
    number = 1 + seed % 2
    PLANT.update(opt.get("plant", {}))
    cfg["project"]["session_id"] = f"bench_drone{number}"
    H, Hx = c.refined_marker.depth_cm, c.refined_marker.right_cm
    c.pad_ref, c.pad_status = (dict(guard_px=37., scale_px=55.55 * c.deck_scale * c.nominal / H), None), "PAD OK"
    if opt.get("view") == "camera":
        c.use_camera_view()
    with quiet:
        r = R.Race(cfg, c, code)
    H, Hx = c.deck_depth, r.D[0]                            # true place of the platform = the one the program measured ...
    H, Hx = H + rng.normal(0, 3.), Hx + rng.normal(0, 1.5)  # ... with the error of that measurement
    d = Drone(c, rng, number, getattr(R.PROFILES[code], "quick_start", False))
    model = FieldModel(r)
    model.shift = (Hx - c.D[0], H - c.deck_depth)
    product = size_at_nominal(c, REAL_DRONE_CM, r.deck_ref) * c.nominal
    base, wander = rng.normal(-2., 5.), 0.                  # error of the measured distance [cm]: constant, and slowly moving
    drift = {k: rng.normal(m, s) for k, (m, s) in DRIFT.items()}
    if opt.get("wind"):
        drift.update({k: v + rng.normal(0, 4) for k, v in WIND.items()})
    s_pen, p_pen = pen_path(c, rng)
    pen_s, pen_from = 0., None
    deck, half = -c.D[1], c.deck_half
    push, t, log = 0., 0., []
    out = dict(code=code, seed=seed, drone=number, reason="", land=np.nan)
    while t < 45.:
        t += DT
        push += (drift.get(r.phase, 0.) - push) * DT / .5
        before = -d.y_cm
        d.step(t, push)
        x, y, h = d.x_cm - Hx, d.depth_cm - H, -d.y_cm
        over = abs(x) < half + 2 and abs(y) < half + 2
        ground = deck if over else 0.
        if r.phase in ("GUIDE", "ALIGN") and h < 90. and h - ground < 28.:   # the firmware stays about 30 cm above the ground
            d.y_cm = -max(h, min(before, ground + 28.)) - (22. * DT if h - ground < 24. else 0.)
        wander += -wander * DT / 1.2 + 4. * math.sqrt(2 * DT / 1.2) * rng.normal()
        far = 1. + .025 * min(1., max(0., (-d.x_cm - 30.) / 40.))
        width = round(product / (d.depth_cm + base + wander) * far + rng.normal(0, .35))
        px = c.pixels([d.x_cm, d.y_cm], d.depth_cm) + rng.normal(0, .5, 2)
        # The person with the pointer starts when the drone comes near B and waits when it is far behind
        spot = None
        if r.phase in ("ARC", "LIGHT B", "GUIDE"):
            if pen_from is None and (r.phase != "ARC" or opt.get("pen_early") and d.x_cm < 25. and d.y_cm < -205.):
                pen_from = t + rng.uniform(.1, .5)
            if pen_from is not None and t > pen_from:
                here = np.array([d.x_cm, d.y_cm])
                k = np.linspace(0, s_pen[-1], 60)
                way = np.c_[np.interp(k, s_pen, p_pen[:, 0]), np.interp(k, s_pen, p_pen[:, 1])]
                reached = k[np.argmin(np.linalg.norm(way - here, axis=1))]
                pen_s = min(s_pen[-1], max(pen_s, min(pen_s + 150. * DT, reached + opt.get("pen_lead", 80.))))
            spot = np.array([np.interp(pen_s, s_pen, p_pen[:, i]) for i in (0, 1)]) + rng.normal(0, .5, 2)
        seen = None
        if r.phase in ("GUIDE", "ALIGN"):
            _, seen = model.sample(d, c, t, width, 37.)
        r.update(t, DT, d, t, (tuple(px), float(width), True, spot, 0.), frame=None, observation=seen or Observation())
        if d.is_flying and not r.land:
            d.send_rc(*r.rc)
        log.append((t, d.x_cm, d.y_cm, d.depth_cm - c.nominal, r.phase, r.axis.y))
        if r.land:
            break
    # ---- score ----
    P = np.array([q[1:3] for q in log])
    T = np.array([q[0] for q in log])
    a, seg = c.red[:-1], np.diff(c.red, axis=0)
    u = np.clip(((P[:, None] - a) * seg).sum(2) / (seg ** 2).sum(1), 0, 1)
    err = np.linalg.norm(P[:, None] - a - u[..., None] * seg, axis=2).min(1)
    box = lambda q: np.abs(P - q).max(1) <= c.blue
    start = np.flatnonzero((err <= 10.) & (P[:, 1] < -28.))
    at_B = np.flatnonzero(box(c.B) & (T > 3.))
    out.update(exits=0, black=0, t_B=np.nan, t_C=np.nan, rms=np.nan, pad=False, score=np.nan)
    if len(start) and len(at_B):
        b = at_B[0]
        outside = (err[start[0]:b] > 10.) & ~box(c.B)[start[0]:b]
        out.update(exits=int((np.diff(np.r_[0, outside.astype(int)]) > 0).sum()), t_B=T[b],
                   rms=float(np.sqrt(np.mean(err[start[0]:b] ** 2))))
        at_C = np.flatnonzero(box(c.C) & (np.arange(len(T)) > b))
        end = at_C[0] if len(at_C) else len(T)
        gap = np.maximum(c.lo - P[b:end], P[b:end] - c.hi) - [8.5, 4.]           # body with guards against the block
        touch = (gap.max(1) < 0).astype(int)
        out.update(black=int((np.diff(np.r_[0, touch]) > 0).sum()), gap=float((gap[:, 0]).max()) if len(gap) else np.nan)
        if len(at_C):
            out["t_C"] = T[end]
    ev = r.events
    names = ["UP1", "LEFT", "UP2", "RIGHT", "ARC", "LIGHT B", "GUIDE", "ALIGN", "LAND"]
    out["legs"] = {n: ev[m] - ev[n] for n, m in zip(names, names[1:]) if n in ev and m in ev}
    out["depth"] = float(np.min([q[3] for q in log]))
    if r.land:
        vx, vy = d.plants[0].v, d.plants[2].v + push
        out["dx"] = d.x_cm - Hx + .30 * vx + rng.normal(1.5, 2.)
        out["dy"] = d.depth_cm - H + .35 * vy + rng.normal(0., 2.5)
        out["land"] = ev["LAND"] - ev["ALIGN"]
        stands = max(abs(out["dx"]), abs(out["dy"])) < half - 2.5
        out["pad"] = bool(stands and T[-1] + 5. - out["t_C"] < 20.)
    if out["t_C"] == out["t_C"]:
        out["score"] = out["t_C"] + out["exits"] + 3 * out["black"] - 3 * out["pad"]
    out["pen"] = pen_from - out["t_B"] if pen_from is not None else np.nan      # the pointer starts so long before (-) or after the arrival at B
    if opt.get("trace"):
        out["log"], out["race"] = log, r.events
    return out


def run(codes, n, opt, workers=12, first=0):
    jobs = [(code, first + s, opt) for code in codes for s in range(n)]
    with ProcessPoolExecutor(min(workers, os.cpu_count() or 4)) as pool:
        return list(pool.map(fly, jobs, chunksize=4))


def table(results, codes):
    print("版本   分數(平均/中位)  到C秒數  完成    出紅線/趟  碰黑色  停在平台  紅線誤差  C到降落  最遠離板")
    for code in codes:
        q = [r for r in results if r["code"] == code]
        ok = [r for r in q if r["score"] == r["score"]]
        f = lambda k: np.array([r[k] for r in ok], float)
        if not ok:
            print(code, "沒有一趟完成")
            continue
        print(f"{code:6s} {f('score').mean():6.2f} /{np.median(f('score')):6.2f}   {np.median(f('t_C')):6.2f}  {len(ok):3d}/{len(q):<3d} "
              f"{f('exits').mean():8.2f}  {f('black').mean():7.2f}  {f('pad').mean() * 100:6.0f} %  {f('rms').mean():5.1f} cm  "
              f"{np.nanmean(f('land')):5.1f} 秒  {np.mean([-min(0., r['depth']) for r in q]):5.0f} cm")
        legs = {}
        for r in ok:
            for k, v in r["legs"].items():
                legs.setdefault(k, []).append(v)
        print("       各段秒數 " + "  ".join(f"{k} {np.median(v):.2f}" for k, v in legs.items())
              + f"   降落偏移 前後 {np.nanmean(f('dy')):+.1f}±{np.nanstd(f('dy')):.1f}  左右 {np.nanmean(f('dx')):+.1f}±{np.nanstd(f('dx')):.1f} cm")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codes", nargs="+")
    p.add_argument("-n", type=int, default=60)
    p.add_argument("--wind", action="store_true")
    p.add_argument("--view", choices=("board", "camera"), default="board")
    p.add_argument("--pen-early", action="store_true", help="雷射點在飛機飛到圓弧後段時就開始往左帶")
    p.add_argument("--set", nargs="*", default=[], metavar="名稱=值")
    p.add_argument("--json", help="每一趟的結果另存成這個檔案")
    a = p.parse_args()
    values = {k: ast.literal_eval(v) for k, v in (q.split("=", 1) for q in a.set)}
    import race
    for code in a.codes:
        if code not in race.PROFILES or isinstance(race.PROFILES[code], str):
            p.error(race.PROFILES.get(code) or f"沒有 {code}，可以用：{'、'.join(race.PROFILES)}")
    began = time.time()
    flown = run(a.codes, a.n, dict(wind=a.wind, view=a.view, pen_early=a.pen_early, set=values))
    table(flown, a.codes)
    if a.json:
        import json
        plain = lambda v: {k: plain(q) for k, q in v.items()} if isinstance(v, dict) else None if isinstance(v, float) and v != v else v.item() if hasattr(v, "item") else v
        Path(a.json).write_text(json.dumps([plain(q) for q in flown]), encoding="utf-8")
    print(f"{a.n} 趟／版本，{time.time() - began:.0f} 秒")
