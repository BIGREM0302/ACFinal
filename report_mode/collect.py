"""Numbers for the report: every experiment of report_mode/logs, the same tests in the simulation, and the theory.

    python report_mode/collect.py            real flights + theory (about 20 s)
    python report_mode/collect.py --sim      also fly every test in the simulation again (about 3 min)
    python report_mode/collect.py --third FOLDER     also use third-course flights from this folder (logs of a teammate)

Writes report_mode/output/results.json (read by figures.py), tables.xlsx and the plain text files data/*.txt.
Nothing is read off a picture: rise time, overshoot, settling time, poles, gain and phase are all computed here.
Laps are measured as they are scored: distance from the board out of the video, white line with its real corners.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "python"), str(HERE)]

import control_theory as ct  # noqa: E402
import score  # noqa: E402
from flight_report import Flight, path_stats, response  # noqa: E402
from path_controller import AxisModel  # noqa: E402

LOGS, OUT = HERE / "logs", HERE / "output"
HOVER: Dict[str, Any] = yaml.safe_load((HERE / "hover_tests.yaml").read_text(encoding="utf-8"))
SPECS = ("t_r_s", "t_p_s", "M_p_pct", "t_s_s")
STEPS, SIGNALS = ("A1", "A2", "A7", "A8", "A9"), ("A3", "A4", "A5", "A6")
FIT_FROM = {"x": 0.9, "z": 0.45}     # the damped sine is fitted from here on [s after the jump]: first the delay and the limits act
WINDOWS_OPEN = ("20261225_212407", "20261225_212508", "20261225_212733", "20261225_212826", "20261225_212910", "20261225_212954")     # written down by hand
THIRD = ("L66", "L67", "L68", "L70F", "L70U")          # versions of the third course in the simulation
nan = math.nan


# ---------------------------------------------------------------- measuring
def damped_sine(t: np.ndarray, y: np.ndarray, w0: float) -> Tuple[float, float, float]:
    """y = c + exp(-s t)(a cos wt + b sin wt) -> (s, w, c). Independent of where and how fast the drone was at the start."""
    from scipy.optimize import least_squares

    def linear(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        e = np.exp(-p[0] * t)
        a = np.column_stack([np.ones_like(t), e * np.cos(p[1] * t), e * np.sin(p[1] * t)])
        c = np.linalg.lstsq(a, y, rcond=None)[0]
        return a @ c, c

    best = min((least_squares(lambda p: linear(p)[0] - y, [s, min(13.0, max(0.35, w))], bounds=([-1.0, 0.3], [6.0, 14.0]))
                for w in (0.7 * w0, w0, 1.3 * w0) for s in (0.1, 0.6, 1.5)), key=lambda r: r.cost)
    return float(best.x[0]), float(best.x[1]), float(linear(best.x)[1][0])


def wave(t: np.ndarray, y: np.ndarray, w: float) -> complex:
    """Amplitude and phase of the part of y with the frequency w (offset and slow drift removed)."""
    a = np.column_stack([np.cos(w * t), np.sin(w * t), np.ones_like(t), t])
    c = np.linalg.lstsq(a, y, rcond=None)[0]
    return complex(c[0], -c[1])


def dominant(m: AxisModel, q: Dict[str, Any]) -> Dict[str, float]:
    """Dominant poles of the linear model and what the formulas for a second-order system say about them."""
    p = ct.closed_loop_poles(m, q["kp"], q["ki"], q["kd"], 0.0 if q.get("pred") else m.delay_s + 0.5 * ct.DT + 0.001 * q.get("lag_ms", 0.0))
    p = p[np.abs(p) < 25.0]
    o = p[p.imag > 0.3]
    if not len(o):
        return {"sigma": nan, "wd": nan, "zeta": nan, "wn": nan, "formula_Mp": 0.0, "formula_tr": nan, "formula_ts": nan, "extra": nan}
    d = o[np.argmax(o.real)]
    z, wn = -d.real / abs(d), abs(d)
    slow = -max((r.real for r in p if abs(r.imag) <= 0.3), default=-nan)     # nearest pole on the real axis
    return {"sigma": float(-d.real), "wd": float(d.imag), "zeta": float(z), "wn": float(wn),
            "formula_Mp": 100.0 * math.exp(-math.pi * z / math.sqrt(1.0 - z * z)) if 0 < z < 1 else nan,
            "formula_tr": 1.8 / wn, "formula_ts": 3.0 / -d.real if d.real < 0 else nan, "extra": float(slow / -d.real) if d.real < 0 else nan}


def step_responses(t: np.ndarray, no: np.ndarray, pos: np.ndarray, ref: np.ndarray, first: int, size: float, axis: str, w0: float,
                   keep: bool = True) -> List[Dict[str, Any]]:
    """The two jumps (there and back) of one gain set."""
    out = []
    for n in (first, first + 1):
        sel = (no == n) & np.isfinite(pos)
        if sel.sum() < 20:
            continue
        tt, y, goal = t[sel] - t[sel][0], pos[sel], float(np.nanmedian(ref[sel]))
        sign = 1.0 if goal > y[0] else -1.0
        y = sign * (y - goal) + size                # 0 = planned start, size = target
        s = ct.step_specs(tt, y, size)
        late = tt >= FIT_FROM[axis]
        sig, wd, c = damped_sine(tt[late], y[late], w0)
        r = {**{k: s[k] for k in SPECS}, "e_ss": s["e_ss_cm"], "sigma": sig, "wd": wd, "centre": c - size}
        if keep:
            r["t"], r["y"] = np.round(tt, 3).tolist(), np.round(y / size, 4).tolist()
        out.append(r)
    return out


def disturbance(t: np.ndarray, e: np.ndarray, q: Dict[str, Any]) -> Dict[str, float]:
    """e = target - position; the disturbance acts from 1.0 s to 1.0 + on_s."""
    on, off = 1.0, 1.0 + q["on_s"]
    part = lambda a, b: e[(t >= a) & (t < b) & np.isfinite(e)]
    before, held, end = part(0.0, on).mean(), part(off - 2.0, off).mean(), part(off + q["off_s"] - 1.5, 1e9).mean()
    d = part(on, off) - before
    return {"steady": float(held - before), "peak": float(d[np.argmax(np.abs(d))]), "after": float(end - before)}


def ramp(t: np.ndarray, e: np.ndarray, q: Dict[str, Any]) -> Dict[str, float]:
    """How far the drone stays behind in the last 1.6 s of the ramp; the mean of both directions, so that a drift cancels."""
    run = 2.0 * q["half"] / q["v"]
    period = run + q["dwell_s"]
    lag = [float(np.nanmean(e[(t // period == k) & (t % period > run - 1.6) & (t % period < run - 0.05)])) for k in (0, 1)]
    return {"lag": 0.5 * (lag[0] - lag[1]), "one_way": lag[0], "other_way": -lag[1]}


# ---------------------------------------------------------------- real flights
def hover_flight(job: Tuple[str, str, List[Dict[str, str]]]) -> List[Dict[str, Any]]:
    name, run, rows = job
    f = Flight(LOGS / name / run)
    tests = {(q["axis"], q["label"]): q for q in f.info["step_test"]["tests"]}
    out = []
    for r in rows:
        k, q = r["axis"], tests[(r["axis"], r["test"])]
        m, first = f.models[k], int(r["test_no_first"])
        pos, ref = f["raw_x_cm" if k == "x" else "raw_y_cm"], f[f"{k}_ref"]
        base = {"exp": name, "axis": k, "label": r["test"], "run": run, "battery": int(r["battery_start"]),
                **{g: q.get(g) for g in ("kp", "ki", "kd", "pred", "lag_ms", "dz", "d", "v", "w", "ff", "amp")}}
        if name in STEPS:
            d = dominant(m, q)
            w0 = d["wd"] if math.isfinite(d["wd"]) else 1.0
            for side, s in enumerate(step_responses(f.t, f["test_no"], pos, ref, first, float(f.info["step_test"][f"{k}_step_cm"]), k, w0)):
                out.append({**base, "side": side, **s})
            continue
        sel = np.isin(f["test_no"], (first, first + 1)) & np.isfinite(pos)
        t, up = f.t[sel] - f.t[sel][0], 1.0 if k == "x" else -1.0
        e = up * (ref[sel] - pos[sel])
        if q["type"] == "dist":
            base.update(disturbance(t, e, q), t=np.round(t, 3).tolist(), e=np.round(e, 2).tolist())
        elif q["type"] == "ramp":
            base.update(ramp(t, e, q), t=np.round(t, 3).tolist(), y=np.round(up * (pos[sel] - np.nanmean(ref[sel])), 2).tolist(),
                        r=np.round(up * (ref[sel] - np.nanmean(ref[sel])), 2).tolist())
        else:
            late = t > 2.0 * math.pi / q["w"]                 # the first period still contains the transient
            sign = float(f.cfg["drone"]["axis_mapping"]["x_sign" if k == "x" else "z_sign"])
            rc = f["rc_a" if k == "x" else "rc_c"][sel] * sign
            u = m.gain * np.sign(rc) * np.maximum(0.0, np.abs(rc) - m.deadzone_rc)     # velocity command that was really sent
            y_, u_, r_ = (wave(t[late], v[late], q["w"]) for v in (pos[sel], u, ref[sel]))
            g, c = y_ / u_, m.gain * (q["kp"] + 1j * q["w"] * q["kd"])
            base.update(G=[abs(g), math.degrees(np.angle(g))], L=[abs(c * g), math.degrees(np.angle(c * g))], T=[abs(y_ / r_), math.degrees(np.angle(y_ / r_))])
        out.append(base)
    return out


def lap_record(run: Path, name: str = "") -> Optional[Dict[str, Any]]:
    """RMSE, time and grade as the teaching assistants compute them, plus what only our own record can show."""
    f = Flight(run, real=True)
    g = score.lap_flight(run)
    if g is None:
        return None
    view = "camera" if f.info.get("view") == "camera" else "board"
    s = g[view]
    tr = f.track & np.isfinite(f.p[view][:, 0])
    late = lambda k: np.interp(f.t, (f.t + f.models[k].delay_s)[np.isfinite(f[f"{k}_ref"])], f[f"{k}_ref"][np.isfinite(f[f"{k}_ref"])])
    has_ref = "x_ref" in f.col and np.isfinite(f["x_ref"][tr]).any()         # not in the records of the two older programs
    # Behind the moving target: with the position that the controller knew
    lag = np.hypot(late("x") - f[f"x_{view}_cm"], late("z") - f[f"y_{view}_cm"])[tr] if has_ref else np.array([nan])
    r = response(f, view)
    q = r["specs"]
    # Across the line: while joining (Tello's own climb, then our controller) and during the lap, where it comes from cutting the corners
    joined = f.t[f.track][0]
    over = lambda part: 100.0 * max(0.0, float(r["c"][part].max()) - 1.0) if part.any() else nan
    seen = np.diff(r["c"])[1:].max(initial=0.0) < 0.5               # otherwise the camera found the drone too late: no rise time
    q["t_r_s"] = q["t_r_s"] if seen else nan
    rc = lambda k: np.abs(np.diff(f[k][tr])).sum() / max(1e-3, f.t[tr][-1] - f.t[tr][0])
    gap = f.gap[(f.t >= s["start_s"]) & (f.t <= s["stop_s"])] if f.gap is not None else np.array([nan])
    gap = gap[np.isfinite(gap)] if np.isfinite(gap).any() else np.array([nan])
    # What the controller itself saw: its own position against the line that it followed. Only this shows the control in the plane;
    # the difference to the real path is the error of the distance that it believed in
    own = score.lap_flight(run, measured=False)
    known = np.column_stack([f[f"x_{view}_cm"], f[f"y_{view}_cm"]])
    lap = (f.t >= s["start_s"]) & (f.t <= s["stop_s"])
    return {"exp": name, "run": run.name, "drone": f.info["drone"], "figure": f.info["figure"], "speed": f.info["speed"], "view": view,
            "version": {"classmate": "V0", "claude": "V0"}.get(f.info.get("old_version"), f.info.get("lap_version") or "P1"), "exact": bool(g["exact"]),
            "rmse_own": own[view]["rmse_cm"] if own and own[view] else nan, "projection": float(np.sqrt(np.nanmean(((f.p[view] - known)[lap] ** 2).sum(1)))),
            "gap_rms": float(np.sqrt(np.mean((gap - 65.0) ** 2))), "gap_min": float(gap.min()), "gap_max": float(gap.max()),
            "experiment": f.info.get("experiment", "full"), "battery": f.info.get("battery_start"), "finished": s["finished"], "rmse": s["rmse_cm"],
            "time": s["time_s"], "grade": s["grade"], "max": s["max_cm"], "mean": s["mean_cm"], "lag": float(np.sqrt(np.nanmean(lag**2))) if has_ref else nan,
            "within_5": path_stats(f.e[view][tr]).get("within_5cm_pct"), "busy": float(rc("rc_a") + rc("rc_c")),
            "speed_mean": float(np.nanmean(np.hypot(f["x_vest"], f["z_vest"])[tr])) if has_ref else nan, **{k: q[k] for k in ("t_d_s", *SPECS, "e_ss_cm")},
            "Mp_entry_pct": over(r["t"] < joined), "Mp_lap_pct": over(r["t"] >= joined)}


def race_record(run: Path) -> Optional[Dict[str, Any]]:
    """Third course: clock and penalties of the assistants' rules, and the state of the drone when it was told to land."""
    g = score.flight(run)
    if g is None:
        return None
    b, s = g["board"], json.loads((run / "summary.json").read_text(encoding="utf-8"))
    out = {"run": run.name, "folder": str(run.resolve()), "drone": g["drone"][-1:], "version": g["setting"], "reason": s.get("reason"), "clock": g["board"]["score"], "to_b": b["b_s"], "to_c": b["c_s"],
           "left_red": b["left_red"], "black": b["black"], "platform": b["platform"], "red_rmse": b["red_rmse"], "windows_open": run.name[:15] in WINDOWS_OPEN}
    land = s.get("land_request_s")
    if land is None or b["c_s"] is None:
        return out
    with (run / "data.csv").open(encoding="utf-8") as f:
        rows = [q for q in csv.DictReader(f) if q["race_s"] and land - 0.35 < float(q["race_s"]) <= land]

    def mean(k: str) -> float:
        v = [float(q[k]) for q in rows if q.get(k) not in (None, "", "nan")]
        return float(np.mean(v)) if v else nan

    return {**out, "land": land, "after_c": land - b["c_s"], "land_speed": math.hypot(mean("vx"), mean("axis_speed") if rows and rows[0].get("axis_speed") else 0.0),
            "land_right": mean("x") - s.get("deck_right_cm", nan), "land_depth": mean("axis_y"), "land_height": mean("tof")}


def _lap_job(a: Tuple[Path, str]) -> Optional[Dict[str, Any]]:
    try:
        return race_record(a[0]) if a[1] == "race" else lap_record(*a)
    except Exception as exc:  # noqa: BLE001 - an aborted flight without a path
        print(f"  {a[0].name}: {type(exc).__name__} {exc}")
        return None


# ---------------------------------------------------------------- simulation: the same tests with the complete program
def frozen_settings() -> Dict[str, Any]:
    c = yaml.safe_load((HERE / "frozen.yaml").read_text(encoding="utf-8"))["controller"]
    return {f"controller.{part}.{k}": v for part, d in c.items() for k, v in d.items()}


class _Recorder:
    """Mission of a hover experiment that also writes down what the report needs."""

    def __init__(self, spec: Dict[str, Any]):
        self.spec = spec

    def __call__(self, cfg: Dict[str, Any], ref: Any, px2cm: float) -> Any:
        import experiments
        import profiles
        from signals import SignalMission, step_mission

        spec = self.spec
        if spec["kind"] == "signal":
            m = SignalMission(cfg, ref, px2cm, spec)
        else:
            read = profiles.read
            experiments.profiles.read = lambda p: spec if Path(p).name == "step_test.yaml" else read(p)
            m = step_mission(spec["tests"])(cfg, ref, px2cm)
            experiments.profiles.read = read
        m.record, step = [], m.step

        def recorded(dt: float, q: Any, *a: Any, **kw: Any) -> Dict[str, Any]:
            out = step(dt, q, *a, **kw)
            d = out.get("dbg", {})
            m.record.append((kw["t_now"], out["test_no"], q[0], q[1], d.get("x_ref", nan), d.get("z_ref", nan)))
            return out

        m.step = recorded
        return m


def sim_hover(job: Tuple[str, int, int, List[int]]) -> List[Dict[str, Any]]:
    import merge_benchmark as mb

    name, seed, drone, pick = job
    spec = {"experiment": name, **HOVER[name], "tests": [HOVER[name]["tests"][i] for i in pick]}
    r = mb.simulate(dict(figure="square", speed="safe", view="board", drone=drone, seed=seed, mission=_Recorder(spec), t_max=90.0, set=frozen_settings(), depth="video"))
    if r["crashed"]:
        return []
    a = np.array(r["mission"].record, float)
    t, no, out = a[:, 0], a[:, 1], []
    m = r["mission"].pc
    for n, q in enumerate(spec["tests"]):
        k, i = q["axis"], 0 if q["axis"] == "x" else 1
        model, up = (m.mx, m.mz)[i], (1.0, -1.0)[i]
        base = {"exp": name, "axis": k, "label": q["label"], "seed": seed}
        if spec["kind"] == "step":
            d = dominant(model, q)
            for s in step_responses(t, no, a[:, 2 + i], a[:, 4 + i], 2 * n, float(spec[f"{k}_step_cm"]), k, d["wd"] if math.isfinite(d["wd"]) else 1.0, keep=seed < 1):
                out.append({**base, **s})
            continue
        sel = np.isin(no, (2 * n, 2 * n + 1))
        tt = t[sel] - t[sel][0]
        e = up * (a[sel, 4 + i] - a[sel, 2 + i])
        if q["type"] == "dist":
            out.append({**base, **disturbance(tt, e, q), **({"t": np.round(tt, 3).tolist(), "e": np.round(e, 2).tolist()} if seed < 1 else {})})
        elif q["type"] == "ramp":
            out.append({**base, **ramp(tt, e, q)})
    return out


def sim_lap(job: Dict[str, Any]) -> Dict[str, Any]:
    """One simulated lap with the same scoring and the same specifications as a real one."""
    import merge_benchmark as mb
    from flight_report import deviation
    from mission_manager import MissionPhase

    r = mb.simulate(job)
    out = {"tag": job["tag"], "seed": job["seed"], **mb.measure(job, r)}
    a, t = r["rows"], r["rows"][:, 0]
    if job.get("keep"):          # course of a few flights for the figures and the video: time since SPACE, position, distance from the board
        out["course"] = {"t": np.round(t, 3).tolist(), "x": np.round(a[:, 2], 2).tolist(), "y": np.round(a[:, 3], 2).tolist(), "gap": np.round(a[:, 6], 2).tolist(),
                         "track": (a[:, 1] == int(MissionPhase.TRACKING)).tolist()}
    if r["crashed"] or not out["g_fin"]:
        return out
    p = a[:, 2:4]
    e = deviation(p, np.asarray(r["white"], float))
    own = score.score_lap(t, a[:, 15], a[:, 16], np.asarray(r["line"], float))
    g = score.score_lap(t, p[:, 0], p[:, 1], np.asarray(r["white"], float))
    lap = (t >= g["start_s"]) & (t <= g["stop_s"])
    out.update(rmse_own=own["rmse_cm"] if own else nan, projection=float(np.sqrt(np.nanmean(((a[:, 15:17] - p)[lap] ** 2).sum(1)))))
    phase = np.array([MissionPhase(int(v)).name for v in a[:, 1]])
    f = SimpleNamespace(e={"board": e}, t=t, phase=phase, info={"launch": {"board": r["scene"].launch_x}}, p={"board": p}, line=np.asarray(r["white"], float))
    q = response(f, "board")
    track = t[phase == "TRACKING"]
    over = lambda part: 100.0 * max(0.0, float(q["c"][part].max()) - 1.0) if part.any() else nan
    out.update({k: q["specs"][k] for k in ("t_r_s", "t_s_s", "e_ss_cm")}, Mp_entry_pct=over(q["t"] < track[0]), Mp_lap_pct=over(q["t"] >= track[0]))
    return out


def pieces(name: str) -> List[List[int]]:
    """The flights of one experiment, cut into short hovers as on the real drone."""
    from lab import PIECE_S, seconds

    out: List[List[int]] = [[]]
    total = 0.0
    for i, q in enumerate(HOVER[name]["tests"]):
        if out[-1] and total + seconds(name, q) > PIECE_S:
            out.append([])
            total = 0.0
        out[-1].append(i)
        total += seconds(name, q)
    return out


def simulations(n: int, workers: int) -> Dict[str, Any]:
    fixed = frozen_settings()
    names = {"B0": "", "B1": "no_ff", "B2": "no_pred", "B3": "kp_low", "B4": "no_kd", "B5": "no_ki", "B6": "kp_high"}
    base = dict(figure="square", speed="safe", view="board", drone=1, depth="video")       # "video": forward / backward motion as measured
    final = dict(base, lap="P3", speed="ultra")
    laps = [dict(base, tag=f"lap/{k}", lap="P1", experiment=e, seed=s, set=fixed) for k, e in names.items() for s in range(2 * n)]
    # The three versions as they were flown, both drones
    for v in ("P1", "P2", "P3"):
        for fig in ("circle", "square"):
            for sp in ("safe", "fast", "ultra"):
                laps += [dict(base, tag=f"version/{v}/{fig}/{sp}/drone{1 + s % 2}", lap=v, figure=fig, speed=sp, seed=s, drone=1 + s % 2,
                              keep=s < 12 and (fig, sp) in (("circle", "fast"), ("square", "ultra"))) for s in range(2 * n)]
    # Speed against accuracy with the final version, down to a speed that nobody flew
    for fig in ("circle", "square"):
        laps += [dict(final, tag=f"speed/{fig}/conservative", figure=fig, speed="conservative", seed=s) for s in range(n)]
    # Additional delay of the camera picture or of the network, with and without the compensation
    for extra in (0.0, 0.05, 0.10, 0.15, 0.20):
        for e in ("", "no_pred"):
            laps += [dict(final, tag=f"delay/{int(1000 * extra)}/{e or 'full'}", experiment=e, seed=s, extra_delay=extra) for s in range(n)]
    for gain in (0.6, 0.8, 1.0, 1.25, 1.5):
        laps += [dict(final, tag=f"gain/{gain}", seed=s, gain=gain) for s in range(n)]
    hover = [(name, s, 1, p) for name in ("A1", "A2", "A3", "A4", "A7", "A8", "A9") for p in pieces(name) for s in range(n)]
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        a = ex.map(sim_hover, hover, chunksize=2)
        b = ex.map(sim_lap_changed, laps, chunksize=4)
        out = {"hover": [q for r in a for q in r], "laps": list(b)}
    out["third"] = sim_third(4 * n, workers)
    print(f"  {len(hover)} hover flights, {len(laps)} laps and {len(out['third'])} flights of the third course simulated in {time.time() - t0:.0f} s")
    return out


def sim_third(n: int, workers: int) -> List[Dict[str, Any]]:
    """Third course with the real program of every version. Its modules have the same names as ours: a process of its own.
    The pointer starts about 1 s before the drone is at B, as in the real flights of all versions."""
    with tempfile.TemporaryDirectory() as d:
        file = Path(d) / "third.json"
        subprocess.run([sys.executable, "-B", str(HERE.parent / "classmate" / "laser" / "race_bench.py"), *THIRD, "-n", str(n), "--pen-early", "--json", str(file)],
                       check=True, stdout=subprocess.DEVNULL)
        return json.loads(file.read_text(encoding="utf-8"))


def sim_lap_changed(job: Dict[str, Any]) -> Dict[str, Any]:
    """A lap with a drone that may differ from the model of the controller."""
    import merge_benchmark as mb
    from dataclasses import replace

    extra, gain, keep = job.pop("extra_delay", 0.0), job.pop("gain", 1.0), mb.board_params

    def changed(rng: np.random.Generator, *a: Any) -> Any:
        p = keep(rng, *a)
        return replace(p, taux=p.taux + extra, tauz=p.tauz + extra, kx=p.kx * gain, kz=p.kz * gain)

    mb.board_params = changed
    try:
        return sim_lap(job)
    finally:
        mb.board_params = keep


# ---------------------------------------------------------------- theory
def theory(models: Dict[str, AxisModel]) -> Dict[str, Any]:
    w = np.geomspace(0.2, 40.0, 800)
    out: Dict[str, Any] = {"tests": [], "critical": {}, "program": {}}
    cfg = yaml.safe_load((HERE.parent / "config.yaml").read_text(encoding="utf-8"))
    gains = {k: cfg["controller"]["predictive"][k] for k in "xz"}
    for name in HOVER:
        for q in HOVER[name]["tests"]:
            m = models[q["axis"]]
            row = {"exp": name, "axis": q["axis"], "label": q["label"], "kp": q["kp"], "ki": q["ki"], "kd": q["kd"], "pred": bool(q.get("pred")), **dominant(m, q)}
            if not q.get("pred"):
                g = ct.margins(w, ct.pid_loop(m, q["kp"], q["ki"], q["kd"], w) * np.exp(-1j * w * 0.001 * q.get("lag_ms", 0.0)))
                row.update(PM=g["pm"], GM=g["gm"], wc=g["wc"])
            if name in STEPS:                                     # step of the identified model with dead zone, limits and whole rc numbers
                size = float(HOVER[name][f"{q['axis']}_step_cm"])
                t, y = ct.simulate_step(cfg, models, gains, q["axis"], size, float(HOVER[name][f"{q['axis']}_hold_s"]), test=q)
                row.update({f"model_{k}": v for k, v in ct.step_specs(t, y, size).items() if k in SPECS})
            kv = m.gain * q["kp"]
            if not q.get("dz", True) and not q["ki"]:
                row["stuck"] = m.deadzone_rc / q["kp"]            # below this error the stick stays inside the dead zone
            if q.get("type") == "dist":
                row["steady"] = -q["d"] / kv if not q["ki"] else 0.0
            if q.get("type") == "ramp":
                row["lag"] = q["v"] * (1.0 - q["ff"]) / kv if not q["ki"] else 0.0
            out["tests"].append(row)
    for k, m in models.items():
        ku = ct.critical_gain(m)
        p = ct.closed_loop_poles(m, ku, 0.0, 0.0)
        wu = float(max(abs(r.imag) for r in p if abs(r.real) < 0.05 and abs(r) < 25.0))
        g = ct.margins(*ct.program_loop(cfg, models, gains, k))                                     # controller of the program, with the prediction
        c = ct.margins(w, ct.pid_loop(m, gains[k]["kp"], gains[k]["ki"], gains[k]["kd"], w))          # the same gains without it
        out["program"][k] = {**{n: gains[k][n] for n in ("kp", "ki", "kd")}, "PM": g["pm"], "GM": g["gm"], "wc": g["wc"], "delay_ms": g["delay"], "PM_plain": c["pm"], "GM_plain": c["gm"]}
        out["critical"][k] = {"with_delay": ku, "w": wu, "without_delay": 2.0 * m.zeta * m.wn / m.gain}     # Routh: 2 zeta wn > K Kp
    return out


# ---------------------------------------------------------------- tables
def group(rows: List[Dict[str, Any]], keys: Tuple[str, ...], values: Tuple[str, ...]) -> List[Dict[str, Any]]:
    out: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for r in rows:
        out.setdefault(tuple(r[k] for k in keys), []).append(r)
    table = []
    for k, q in out.items():
        row: Dict[str, Any] = dict(zip(keys, k), n=len(q))
        for v in values:
            x = np.array([r[v] for r in q if r.get(v) is not None and math.isfinite(r[v])], float)
            row[v], row[v + "_sd"], row[v + "_n"] = (float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else nan, len(x)) if len(x) else (nan, nan, 0)
        table.append(row)
    return table


def clean(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return None if not math.isfinite(v) else round(float(v), 4)
    return v.item() if isinstance(v, np.generic) else v


def write_workbook(tables: Dict[str, List[Dict[str, Any]]]) -> None:
    import xlsxwriter

    book = xlsxwriter.Workbook(str(OUT / "tables.xlsx"), {"nan_inf_to_errors": True})
    head, num = book.add_format({"bold": True, "bg_color": "#f4f4f4"}), book.add_format({"num_format": "0.00"})
    (OUT / "data").mkdir(exist_ok=True)
    for name, rows in tables.items():
        keys = [k for k in dict.fromkeys(k for r in rows for k in r) if not any(isinstance(r.get(k), list) for r in rows)]
        sh = book.add_worksheet(name[:31])
        sh.freeze_panes(1, 0)
        sh.set_column(0, len(keys), 12)
        for c, k in enumerate(keys):
            sh.write(0, c, k, head)
            for n, r in enumerate(rows):
                v = r.get(k)
                if v is not None and v == v:
                    sh.write(n + 1, c, v, num if isinstance(v, float) else None)
        with (OUT / "data" / f"{name}.txt").open("w", encoding="utf-8", newline="") as f:      # plain text, as the course asks for
            w = csv.DictWriter(f, keys, delimiter="\t", extrasaction="ignore")
            w.writeheader()
            w.writerows([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    book.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Numbers for the report")
    ap.add_argument("--sim", action="store_true", help="repeat the simulations")
    ap.add_argument("--n", type=int, default=24, help="simulated flights per case")
    ap.add_argument("--workers", type=int, default=max(1, min(12, (os.cpu_count() or 4) - 4)))
    ap.add_argument("--third", nargs="*", default=[], metavar="FOLDER", help="more folders with flights of the third course")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if not (LOGS / "collected.csv").exists():
        sys.exit("  還沒有報告實驗的紀錄（report_mode/logs/collected.csv）。紀錄不在 git 裡：先用 run_report.bat 飛，或從飛過的電腦複製 report_mode/logs。")
    with (LOGS / "collected.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if float(r["loop_hz"]) > 26.0]          # one flight ran on battery at 20 Hz: not comparable
    jobs: Dict[Tuple[str, str], List[Dict[str, str]]] = {}
    for r in rows:
        if r["test_no_first"]:
            jobs.setdefault((r["experiment"], r["run"]), []).append(r)
    laps = [(LOGS / r["experiment"] / r["run"], r["experiment"]) for r in rows if not r["test_no_first"]]
    normal = [(p, "") for p in sorted((HERE.parent / "logs").glob("*_live")) if (p / "info.json").exists() and (p / "data.csv").exists()]
    third = [(p, "race") for d in (HERE.parent / "classmate" / "logs", *a.third) for p in sorted(Path(d).glob("*_live")) if (p / "summary.json").exists() and (p / "data.csv").exists()]
    with ProcessPoolExecutor(a.workers) as ex:
        hover = [q for r in ex.map(hover_flight, [(k[0], k[1], v) for k, v in jobs.items()]) for q in r]
        flown = [r for r in ex.map(_lap_job, laps + normal, chunksize=2) if r]
        races = [r for r in ex.map(_lap_job, third, chunksize=2) if r]
    models = {k: AxisModel.from_dict(yaml.safe_load((HERE.parent / "profiles" / "drone1.yaml").read_text(encoding="utf-8"))["tello_model"][k]) for k in "xz"}
    out: Dict[str, Any] = {"hover": hover, "laps": flown, "races": races, "theory": theory(models), "models": {k: vars(m) for k, m in models.items()}}
    stored = OUT / "simulation.json"
    if a.sim or not stored.exists():
        stored.write_text(json.dumps(clean(simulations(a.n, a.workers)), ensure_ascii=False), encoding="utf-8")
    out["sim"] = json.loads(stored.read_text(encoding="utf-8"))
    (OUT / "results.json").write_text(json.dumps(clean(out), ensure_ascii=False), encoding="utf-8")

    step = [r for r in hover if r["exp"] in STEPS]
    measured = group(step, ("axis", "kp", "ki", "kd", "label"), (*SPECS, "e_ss", "sigma", "wd", "centre"))
    only = lambda e: [{k: v for k, v in r.items() if not isinstance(v, list)} for r in hover if r["exp"] == e]
    write_workbook({
        "steps_measured": measured, "steps_simulated": group([r for r in out["sim"]["hover"] if r["exp"] in STEPS], ("exp", "axis", "label"), (*SPECS, "e_ss", "sigma", "wd", "centre")),
        "theory": out["theory"]["tests"], "disturbance": only("A3"), "ramp": only("A4"),
        "frequency": [{**{k: r[k] for k in ("exp", "axis", "w", "run")}, "G_dB": 20 * math.log10(r["G"][0]), "G_deg": r["G"][1], "T_dB": 20 * math.log10(r["T"][0]), "T_deg": r["T"][1]}
                      for r in hover if r["exp"] in ("A5", "A6")],
        "laps": flown, "third_course": [{k: v for k, v in r.items() if k != "folder"} for r in races],     # the workbook is handed in: no paths of this computer
        "laps_simulated": group(out["sim"]["laps"], ("tag",), ("g_rmse", "g_time", "grade", "g_fin", "crash", "gap_rms", "t_r_s", "t_s_s", "Mp_entry_pct", "Mp_lap_pct", "e_ss_cm")),
        "third_simulated": group(out["sim"]["third"], ("code",), ("score", "t_B", "t_C", "exits", "black", "pad", "land", "rms"))})
    print(f"  {len(hover)} test records, {len(flown)} laps, {len(races)} flights of the third course -> {OUT}")


if __name__ == "__main__":
    main()
