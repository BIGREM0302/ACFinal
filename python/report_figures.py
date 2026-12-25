"""Figures and tables for the written report.

  fig0 block diagram            fig4 benchmark, one point per flight
  fig1 model validation         fig5 loop frequency response, gain / phase margin
  fig2 effect of Kp / Ki / Kd   fig6 step response with the time-domain specifications
  fig3 actual vs ideal path     fig7 transient and steady state of a flight (newest real one + simulation)
                                fig8 contribution of every design element

Real flights come from logs/, everything marked "模擬" from the identified model. Output: Final/report_figures/

Examples (run inside Final/):
  python python/report_figures.py
  python python/report_figures.py --only 7 --flight logs/20261224_101500_theme1_live
"""

from __future__ import annotations

import argparse
import copy
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
import yaml
from scipy.io import loadmat
from scipy.signal import savgol_filter

import fit_tello_model as fit
import twin_benchmark as bench
from config_loader import FINAL_DIR, load_config
from path_controller import AxisModel, AxisObserver, LoopGains, PredictivePathController

INK, INK2, GRID, AXIS, WASH = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f4f4f4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
RAMP = ("#84b9f3", "#257de0", "#0e3d7e")  # ordered: low, chosen, high gain
FLIGHTS = ("20261222_164951", "20261222_165255", "20261222_172748", "20261222_172834", "20261222_172944", "20261222_173027",
           "20261222_173212")
DT = 1.0 / 30.0  # control period [s]

plt.rcParams.update({
    "font.family": ["Microsoft JhengHei", "Segoe UI", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titlelocation": "left",
    "axes.titleweight": "bold", "axes.grid": True, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
    "legend.labelcolor": INK, "lines.linewidth": 2.0, "lines.solid_capstyle": "round", "axes.unicode_minus": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def run_dir(tag: str) -> Path:
    return next((FINAL_DIR / "logs").glob(tag + "*_live"))


def fig_model(cfg: Dict[str, Any], out: Path, tag: str = "20261222_172834") -> None:
    """Measured velocity of a real flight against the identified model driven by the logged rc commands."""
    fl = fit.load_flight(run_dir(tag))
    use = fl["w"] > 0
    fl["y_mid"] = float(np.percentile(fl["y"][use], 98)) - 75.0
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 5.0), sharex=True)
    for ax, axis, name in zip(axes, ("x", "z"), ("水平速度 (+ 向右)", "垂直速度 (+ 向下)")):
        th = {k: float(cfg["tello_model"][axis].get(k, 0.0)) for k in fit.KEYS}
        meas = savgol_filter(fl["x"] if axis == "x" else fl["y"], fit.WIN, 2, deriv=1, delta=fit.H)[use]
        bias = min(np.linspace(-4, 4, 33), key=lambda b: float(np.sum(fit.residuals(th, b, fl, axis) ** 2)))
        err = fit.residuals(th, bias, fl, axis)
        ax.plot(fl["t"][use], meas, color=BLUE, label="實飛量測 (相機)")
        ax.plot(fl["t"][use], meas - err, color=ORANGE, label="鑑別模型 (輸入實際 rc 指令)")
        ax.set_title(f"{name}：均方根誤差 {np.sqrt(np.mean(err**2)):.1f} cm/s，速度變化標準差 {meas.std():.1f} cm/s")
        ax.set_ylabel("cm/s")
    axes[0].legend(loc="upper right", ncols=2)
    axes[1].set_xlabel("起飛後時間 (s)")
    fig.suptitle(f"Tello 模型驗證（實飛 {tag}）", x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig1_model_validation.png")
    plt.close(fig)


def axis_parts(cfg: Dict[str, Any], axis: str, linear: bool = False) -> Tuple[Any, AxisModel, AxisObserver, LoopGains, int]:
    """Controller of the program for one axis; linear=True leaves out dead zone, height effect and limits."""
    models = [AxisModel.from_dict(cfg["tello_model"][a]) for a in ("x", "z")]
    if linear:
        models = [replace(m, deadzone_rc=0.0, height_slope=0.0) for m in models]
    track = np.array([[0.0, 75.0], [50.0, 75.0], [100.0, 75.0]])
    pc = PredictivePathController(track, False, *models, copy.deepcopy(cfg["controller"]["predictive"]))
    if linear:
        pc.int_limit = pc.fb_limit = 1e9
    m, obs, g, i = (pc.mx, pc.ox, pc.gx, 0) if axis == "x" else (pc.mz, pc.oz, pc.gz, 1)
    obs.cmds.clear()
    obs.reset(0.0, 0.0)
    return pc, m, obs, g, i


def step_response(cfg: Dict[str, Any], axis: str = "x", gains: Optional[LoopGains] = None, step: float = 10.0,
                  drift: float = 0.0, t_end: float = 8.0) -> Tuple[np.ndarray, np.ndarray]:
    """Step on the identified model with the controller of the program (delay compensation, dead zone, limits, integer rc)."""
    pc, m, obs, g, i = axis_parts(cfg, axis)
    g = gains or g
    plant = AxisObserver(m, 1.0, 1.0)
    lim = cfg["controller"]["predictive"]["rc_limits"]
    up, down = (lim["max_x"], lim["max_x"]) if axis == "x" else (lim["max_z_up"], lim["max_z_down"])
    integ, pos, ts, xs = 0.0, 0.0, [], []
    for k in range(int(t_end / DT)):
        t = k * DT
        if k:
            obs.predict_to(t)
            plant.predict_to(t)
            pos = plant.p + drift * t
            obs.correct(pos)
        ts.append(t)
        xs.append(pos)
        w, integ = pc._axis(m, g, obs, i, integ, DT, (step, 0.0, 0.0, 0.0))
        rc = max(-down, min(up, round(m.to_rc(w, 0.0, pc.blend[i]))))
        for o in (obs, plant):
            o.push_command(t, m.to_w(rc, 0.0))
    return np.array(ts), np.array(xs)


def step_metrics(t: np.ndarray, x: np.ndarray, step: float) -> Dict[str, float]:
    """Time-domain specifications: rise 10-90 % and overshoot relative to the final value, 5 % settling band.

    A response that still swings at the end has no final value: every figure is NaN.
    """
    names = ("t_d (s)", "t_r (s)", "t_p (s)", "t_s (s)", "M_p (%)", "e_ss (cm)")
    tail = x[t > t[-1] - 2.0]
    if np.ptp(tail) > 0.1 * step:
        return dict.fromkeys(names, float("nan"))
    final = float(tail.mean())
    t_at = lambda f: float(np.interp(f * final, x[: np.argmax(x >= f * final) + 1][-2:], t[: np.argmax(x >= f * final) + 1][-2:]))
    out = np.abs(x - final) > 0.05 * step
    ts = float(t[min(len(t) - 1, np.where(out)[0][-1] + 1)]) if out.any() else 0.0
    over = max(0.0, (x.max() - final) / final * 100.0)
    return dict(zip(names, (t_at(0.5), t_at(0.9) - t_at(0.1), float(t[np.argmax(x)]) if over > 0.5 else float("nan"), ts, over, step - final)))


def fig_gains(cfg: Dict[str, Any], out: Path) -> None:
    """One gain at a time is halved / doubled; the drift-cancelling term is off so that plain PID behaviour is visible."""
    g0 = cfg["controller"]["predictive"]["x"]
    base = [float(g0["kp"]), max(0.4, 3.0 * float(g0["ki"])), float(g0["kd"])]
    sweeps = [("Kp", 0, (0.5, 1.0, 2.0)), ("Ki", 1, (0.0, 1.0, 4.0)), ("Kd", 2, (0.3, 1.0, 2.0))]
    rows: List[List[Any]] = []
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.9), sharey=True)
    for ax, (name, i, factors) in zip(axes, sweeps):
        for f, col in zip(factors, RAMP):
            g = list(base)
            g[i] = base[i] * f
            t, x = step_response(cfg, gains=LoopGains(*g), drift=-2.0)
            q = step_metrics(t, x, 10.0)
            ax.plot(t, x, color=col, label=f"{name} = {g[i]:.2f}")
            cells = [q[c] for c in ("t_r (s)", "t_s (s)", "M_p (%)", "e_ss (cm)")]
            rows.append([name, *(f"{v:.3f}" for v in g), *("未收斂" if np.isnan(v) else f"{v:.2f}" for v in cells)])
        ax.axhline(10.0, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=1)
        ax.set_title(f"改變 {name}")
        ax.set_xlabel("時間 (s)")
        ax.legend(loc="lower right")
    axes[0].set_ylabel("水平位置 (cm)")
    axes[0].text(0.02, 10.25, "目標", ha="left", va="bottom", color=INK2, fontsize=9)
    fig.suptitle("Kp / Ki / Kd 對步階響應的影響（模擬：鑑別模型 + 2 cm/s 逆向側風）", x=0.01, ha="left", fontsize=13,
                 fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig2_pid_effect.png")
    plt.close(fig)
    with (out / "table_pid_effect.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["改變的增益", "Kp", "Ki", "Kd", "t_r (s)", "t_s (s)", "M_p (%)", "e_ss (cm)"])
        w.writerows(rows)


def real_flight(tag: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """(path while tracking, entry after take-off, centre line, total time, RMSE) of a logged flight."""
    d = run_dir(tag)
    df = pd.read_csv(d / "data.csv")
    pos = ["real_x_cm", "real_y_cm"]
    trk, entry = df[df["phase"] == "TRACKING"], df[(df["phase"] == "GO_TO_START") & (df["h_cm"] >= 40)]
    wps = loadmat(str(d / "data.mat"))["waypoints_cm"]
    e = trk["err_radial_cm"].to_numpy(float)
    return (trk[pos].to_numpy(float), np.vstack([entry[pos].to_numpy(float), trk[pos].to_numpy(float)[:1]]), wps,
            float(df["time_s"].iloc[-1]), float(np.sqrt(np.nanmean(e**2))))


def fig_paths(out: Path, opt: Dict[str, Any], seeds: List[int], tag: str = "20261222_172748") -> None:
    """Actual against ideal path: real flight with the old controller, simulated flight with the new one."""
    path, entry, wps, total, rmse = real_flight(tag)
    flights = [(s, bench.fly(("circle", s, opt))) for s in seeds]
    flights.sort(key=lambda f: f[1]["rmse"])
    seed, met = flights[len(flights) // 2]
    rows, wps2, _, twin = bench.simulate(("circle", seed, opt))
    phase = bench.MissionPhase
    sim = rows[rows[:, 1] == int(phase.TRACKING)][:, 2:4]
    entry2 = np.vstack([rows[(rows[:, 1] == int(phase.GO_TO_START)) & (rows[:, 0] > twin.p.t_wake)][:, 2:4], sim[:1]])
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.1), sharex=True, sharey=True)
    for ax, p, s, w, title in (
        (axes[0], path, entry, wps, f"實飛 12/22 17:27（舊控制器）\n總時間 {total:.1f} s，RMSE {rmse:.1f} cm"),
        (axes[1], sim, entry2, wps2, f"模擬（新控制器，RMSE 居中的一趟）\n總時間 {met['total']:.1f} s，RMSE {met['rmse']:.1f} cm"),
    ):
        c = np.vstack([w, w[:1]]) - w.mean(0)
        q, s = p - w.mean(0), s - w.mean(0)
        ax.plot(c[:, 0], c[:, 1], color=ORANGE, lw=5, alpha=0.45, label="理想路徑（紅線中心）")
        ax.plot(q[:, 0], q[:, 1], color=BLUE, label="實際路徑")
        ax.plot(s[:, 0], s[:, 1], color=BLUE, lw=1.5, ls=(0, (2, 2)), label="起飛後切入段")
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlabel("水平位置 (cm)")
    axes[0].invert_yaxis()
    axes[0].set_ylabel("垂直位置 (cm，向下為正)")
    axes[1].legend(loc="center")
    fig.tight_layout()
    fig.savefig(out / "fig3_actual_vs_ideal.png")
    plt.close(fig)


def fig_benchmark(out: Path, new: List[Dict[str, float]], old: List[Dict[str, float]]) -> None:
    """Every flight as one point: total time against tracking error, with the project targets."""
    real = [real_flight(t)[3:] for t in FLIGHTS]
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    sets = (("新控制器（模擬）", [(f["total"], f["rmse"]) for f in new if f["ok"]], BLUE, "o"),
            ("舊控制器（模擬）", [(f["total"], f["rmse"]) for f in old if f["ok"]], ORANGE, "s"),
            ("舊控制器（12/22 實飛 7 趟）", real, AQUA, "D"))
    for label, pts, col, mk in sets:
        a = np.array(pts)
        ax.scatter(a[:, 0], a[:, 1], s=64, color=col, marker=mk, edgecolor="white", linewidth=1.5, label=label, zorder=3)
    ax.axvline(20.0, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.axhline(4.5, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.set_ylim(0, None)
    ax.text(20.15, ax.get_ylim()[1] * 0.985, "目標 20 s", color=INK2, va="top", fontsize=9)
    ax.text(ax.get_xlim()[1], 4.6, "目標 4.5 cm", color=INK2, ha="right", va="bottom", fontsize=9)
    ax.set_xlabel("總時間：按下起飛到開始降落 (s)")
    ax.set_ylabel("循跡 RMSE (cm)")
    ax.set_title("圓形軌跡：每一點是一趟飛行，越靠左下越好")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "fig4_benchmark.png")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------------
# Control architecture and loop analysis
# ----------------------------------------------------------------------------------------------------------------------
def fig_architecture(cfg: Dict[str, Any], out: Path) -> None:
    """Block diagram of the two-degree-of-freedom controller."""
    m = cfg["tello_model"]
    fig, ax = plt.subplots(figsize=(12.0, 5.0))
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def box(x: float, y: float, w: float, text: str, color: str = INK2, h: float = 9.0) -> None:
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec=color, lw=1.8))
        ax.text(x, y, text, ha="center", va="center", color=INK, fontsize=10, linespacing=1.35)

    def line(points: Sequence[Tuple[float, float]], color: str = INK2, dashed: bool = False) -> None:
        p = np.array(points, float)
        style = dict(color=color, lw=1.6, ls=(0, (4, 3)) if dashed else "-", zorder=1)
        ax.plot(p[:, 0], p[:, 1], solid_capstyle="butt", **style)
        ax.add_patch(FancyArrowPatch(p[-2], p[-1], arrowstyle="-|>", mutation_scale=13, shrinkA=0, shrinkB=0, color=color, lw=0, zorder=2))

    def summing(x: float, y: float, signs: Sequence[Tuple[float, float, str]]) -> None:
        ax.add_patch(Circle((x, y), 1.7, fc="white", ec=INK2, lw=1.8, zorder=3))
        for dx, dy, s in signs:
            ax.text(x + dx, y + dy, s, ha="center", va="center", color=INK, fontsize=11, zorder=4)

    box(11, 26, 20, "參考軌跡\n紅線＋速度規劃", BLUE)
    box(43, 26, 13, "PID\nKp, Ki, Kd", BLUE)
    box(43, 43, 20, "前饋：反推模型\n速度・加速度 → 指令", BLUE)
    box(70, 26, 15, "死區補償\n÷ K(高度)", BLUE)
    box(88, 26, 14, "限幅\n防墜守門員", BLUE)
    box(107, 26, 15, "Tello\nK, ωn, ζ, τ", ORANGE)
    box(107, 8, 15, "相機\n影像處理", ORANGE)
    box(78, 8, 22, "卡爾曼觀測器\n位置・速度・漂移", BLUE)
    box(47, 8, 17, "延遲預測\n往前推算 τ 秒", BLUE)
    summing(30, 26, ((-3.2, 2.2, "+"), (-2.6, -3.4, "−")))
    summing(57, 26, ((-3.2, 2.2, "+"), (2.6, 3.4, "+")))
    line([(21, 26), (28.3, 26)])
    line([(31.7, 26), (36.5, 26)])
    line([(49.5, 26), (55.3, 26)])
    line([(58.7, 26), (62.5, 26)])
    line([(77.5, 26), (81, 26)])
    line([(95, 26), (99.5, 26)])
    line([(114.5, 26), (118.5, 26)])
    line([(116.5, 26), (116.5, 8), (114.5, 8)])
    line([(99.5, 8), (89, 8)])
    line([(67, 8), (55.5, 8)])
    line([(38.5, 8), (30, 8), (30, 24.3)])
    line([(11, 30.5), (11, 43), (33, 43)])
    line([(53, 43), (57, 43), (57, 27.7)])
    line([(97.2, 26), (97.2, 16.5), (84, 16.5), (84, 12.5)], dashed=True)
    line([(72, 12.5), (72, 21.5)], dashed=True)
    line([(47, 3.5), (47, 1.2), (11, 1.2), (11, 21.5)], dashed=True)
    for x, y, text, ha in ((25, 28, "r", "center"), (34, 28, "e", "center"), (117.5, 28.2, "p", "center"), (90.5, 18.2, "已送出的 RC", "center"),
                           (71, 17, "自動修正增益", "right"), (12.2, 3.0, "落後時，參考點停下來等", "left")):
        ax.text(x, y, text, ha=ha, va="center", color=INK2, fontsize=9.5)
    ax.text(0, 49.5, "控制架構：前饋＋PID 的二自由度控制，X 與 Z 各一組", ha="left", va="center", color=INK, fontsize=13, fontweight="bold")
    ax.text(120, 49.5, "藍框：程式　橘框：實體", ha="right", va="center", color=INK2, fontsize=9.5)
    fig.savefig(out / "fig0_architecture.png")
    plt.close(fig)


def loop_response(cfg: Dict[str, Any], axis: str, n: int = 1200, periods: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """Loop transfer function L(jw), measured on the control law of the program itself.

    A multi-sine is added to the command of the simulated closed loop: L = -(controller output) / (plant input).
    """
    pc, m, obs, g, i = axis_parts(cfg, axis, linear=True)
    plant = AxisObserver(m, 1.0, 1.0)
    bins = np.unique(np.round(np.geomspace(1, 0.4 * n, 60)).astype(int))
    phase = np.random.default_rng(0).uniform(0.0, 2.0 * np.pi, len(bins))
    probe = np.cos(2.0 * np.pi * np.outer(np.arange(n), bins) / n + phase).sum(1)
    ctrl, inp, integ = [], [], 0.0
    for k in range(n * periods):
        t = k * DT
        if k:
            obs.predict_to(t)
            plant.predict_to(t)
            obs.correct(plant.p)
        w, integ = pc._axis(m, g, obs, i, integ, DT, (0.0, 0.0, 0.0, 0.0))
        obs.push_command(t, w)
        plant.push_command(t, w + probe[k % n])
        ctrl.append(w)
        inp.append(w + probe[k % n])
    spectrum = lambda q: np.fft.rfft(q[-n:])[bins]
    return 2.0 * np.pi * bins / (n * DT), -spectrum(ctrl) / spectrum(inp)


def pid_loop(cfg: Dict[str, Any], axis: str, w: np.ndarray, tf: float = 0.08) -> np.ndarray:
    """Same PID gains fed with the raw camera position and a filtered derivative, as in Lab 3 (no observer, no prediction)."""
    _, m, _, g, _ = axis_parts(cfg, axis, linear=True)
    s = 1j * w
    hold = (1.0 - np.exp(-s * DT)) / (s * DT)
    plant = m.wn**2 / (s**2 + 2.0 * m.zeta * m.wn * s + m.wn**2) / s * np.exp(-s * m.delay_s) * hold
    return m.gain * (g.kp + g.ki / s + g.kd * s / (tf * s + 1.0)) * plant


def margins(w: np.ndarray, l: np.ndarray) -> Dict[str, Any]:
    """Gain crossover, phase margin, gain margin and the extra delay the loop can take; f, mag [dB], ph [deg] for plotting."""
    f = np.geomspace(w[0], w[-1], 4000)
    mag = np.interp(np.log(f), np.log(w), 20.0 * np.log10(np.abs(l)))
    ph = np.degrees(np.interp(np.log(f), np.log(w), np.unwrap(np.angle(l))))
    ph -= 360.0 * np.ceil((ph[np.argmin(np.abs(f - 1.0))] - 90.0) / 360.0)
    c = np.where((mag[:-1] > 0.0) & (mag[1:] <= 0.0))[0][-1]
    p = np.where((ph[:-1] > -180.0) & (ph[1:] <= -180.0))[0]
    p = p[np.argmin(np.abs(np.log(f[p] / f[c])))]
    pm = 180.0 + ph[c]
    return dict(f=f, mag=mag, ph=ph, wc=f[c], pm=pm, wp=f[p], gm=-mag[p], delay=1e3 * np.radians(pm) / f[c], ms=float(1.0 / np.abs(1.0 + l).min()))


def fig_loop(cfg: Dict[str, Any], out: Path) -> None:
    """Bode diagram of both axes with the margins; the same PID without delay compensation for comparison."""
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.2), sharex=True, sharey="row")
    rows = []
    for (top, low), axis, name in zip(axes.T, ("x", "z"), ("水平 X", "垂直 Z")):
        w, l = loop_response(cfg, axis)
        a, b = margins(w, l), margins(w, pid_loop(cfg, axis, w))
        for q, col, label in ((b, ORANGE, "同一組 PID，直接用相機量測值"), (a, BLUE, "觀測器＋延遲預測（本專題）")):
            top.plot(q["f"], q["mag"], color=col, label=label)
            low.plot(q["f"], q["ph"], color=col, label=label)
            rows.append([name, label, f"{q['wc']:.2f}", f"{q['pm']:.0f}", f"{q['gm']:.1f}", f"{10 ** (q['gm'] / 20):.2f}",
                         f"{q['delay']:.0f}", "是" if q["pm"] > 0 and q["gm"] > 0 else "否"])
        top.axhline(0.0, color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=1)
        low.axhline(-180.0, color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=1)
        top.plot([a["wp"]] * 2, [-a["gm"], 0.0], color=INK, lw=1.6)
        top.text(a["wp"] * 1.08, -0.5 * a["gm"], f"增益裕度 {a['gm']:.1f} dB", va="center", fontsize=9.5, color=INK)
        low.plot([a["wc"]] * 2, [-180.0, a["ph"][np.argmin(np.abs(a["f"] - a["wc"]))]], color=INK, lw=1.6)
        low.text(a["wc"] / 1.08, -166.0, f"相位裕度 {a['pm']:.0f}°", ha="right", va="center", fontsize=9.5, color=INK)
        state = "不穩定" if b["pm"] <= 0 or b["gm"] <= 0 else "勉強穩定"
        top.set_title(f"{name}：相位裕度 {a['pm']:.0f}°，增益裕度 {a['gm']:.1f} dB\n同一組 PID 直接用量測值：{b['pm']:.0f}°（{state}）".replace("-", "−"))
        low.set_xlabel("頻率 (rad/s)")
    axes[0, 0].set(ylabel="迴路增益 (dB)", xscale="log", xlim=(0.4, 20.0), ylim=(-32.0, 32.0))
    axes[1, 0].set(ylabel="迴路相位 (度)", ylim=(-330.0, -80.0), yticks=(-315, -270, -225, -180, -135, -90))
    axes[1, 0].set_xticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
    axes[0, 1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "fig5_loop_margins.png")
    plt.close(fig)
    write_table(out / "table_loop_margins.csv", ["軸", "方法", "增益交越 (rad/s)", "相位裕度 (度)", "增益裕度 (dB)", "增益裕度 (倍)",
                                                 "還能多容忍的延遲 (ms)", "穩定"], rows)


def write_table(path: Path, head: List[str], rows: List[List[Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(rows)


def fig_specs(cfg: Dict[str, Any], out: Path, step: float = 10.0) -> None:
    """Step response of both position loops with the time-domain specifications of the course."""
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.5), sharey=True)
    rows = []
    for ax, axis, name in zip(axes, ("x", "z"), ("水平 X（向右 10 cm）", "垂直 Z（向上 10 cm）")):
        t, x = step_response(cfg, axis, step=step)
        q = step_metrics(t, x, step)
        rows.append([name, *("—" if np.isnan(v) else f"{v:.2f}" for v in q.values())])
        final = step - q["e_ss (cm)"]
        ax.axhspan(final - 0.05 * step, final + 0.05 * step, color=GRID, zorder=0)
        ax.axhline(step, color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=1)
        ax.plot(t, x, color=BLUE)
        cross = lambda f: float(np.interp(f * final, x[: np.argmax(x)], t[: np.argmax(x)]))
        t10, t50, t90 = cross(0.1), cross(0.5), cross(0.9)
        for tt, xx in ((t10, 0.1 * final), (t50, 0.5 * final), (t90, 0.9 * final), (q["t_s (s)"], float(np.interp(q["t_s (s)"], t, x)))):
            ax.plot(tt, xx, "o", ms=7, color=BLUE, mec="white", mew=1.5, zorder=4)
        ax.annotate("", (t90, 0.6), (t10, 0.6), arrowprops=dict(arrowstyle="<->", color=INK2, lw=1.3, shrinkA=0, shrinkB=0))
        for tt, xx in ((t10, 0.1 * final), (t90, 0.9 * final)):
            ax.plot([tt, tt], [0.6, xx], color=AXIS, lw=1.0, zorder=1)
        ax.text(t90 + 0.08, 0.6, f"上升時間 $t_r$ = {q['t_r (s)']:.2f} s", va="center", color=INK, fontsize=9.5)
        ax.annotate(f"延遲時間 $t_d$ = {q['t_d (s)']:.2f} s", (t50, 0.5 * final), (t90 + 0.25, 0.5 * final), va="center", color=INK, fontsize=9.5,
                    arrowprops=dict(arrowstyle="-", color=AXIS, lw=1.0, shrinkB=4))
        if q["M_p (%)"] > 0.5:
            ax.plot(q["t_p (s)"], x.max(), "o", ms=7, color=BLUE, mec="white", mew=1.5, zorder=4)
            ax.text(q["t_p (s)"], x.max() + 0.35, f"最大超越量 $M_p$ = {q['M_p (%)']:.0f} %，尖峰時間 $t_p$ = {q['t_p (s)']:.2f} s", ha="left" if q["t_p (s)"] < 1.5 else "center",
                    va="bottom", color=INK, fontsize=9.5)
        ax.annotate(f"安定時間 $t_s$ = {q['t_s (s)']:.2f} s\n穩態誤差 $e_{{ss}}$ = {abs(q['e_ss (cm)']):.2f} cm",
                    (q["t_s (s)"], float(np.interp(q["t_s (s)"], t, x))), (max(2.6, q["t_s (s)"] + 0.3), 6.6), color=INK, fontsize=9.5,
                    arrowprops=dict(arrowstyle="-", color=AXIS, lw=1.0, shrinkB=4))
        ax.set_title(name)
        ax.set_xlabel("時間 (s)")
        ax.set_xlim(0.0, 6.0)
    axes[0].set_ylabel("位置 (cm)")
    axes[0].set_ylim(0.0, 13.0)
    fig.suptitle("步階響應的時域規格（模擬：鑑別模型＋程式中的控制律；灰帶為 ±5 % 容許範圍）", x=0.01, ha="left", fontsize=13,
                 fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig6_time_domain_specs.png")
    plt.close(fig)
    write_table(out / "table_time_domain_specs.csv", ["步階", "t_d (s)", "t_r (s)", "t_p (s)", "t_s (s)", "M_p (%)", "e_ss (cm)"], rows)


# ----------------------------------------------------------------------------------------------------------------------
# Transient and steady state of a flight
# ----------------------------------------------------------------------------------------------------------------------
def deviation(p: np.ndarray, wps: np.ndarray, closed: bool) -> np.ndarray:
    """Signed distance from the centre line [cm]: + = outside of a closed track, or right-hand side of an open one."""
    a = np.vstack([wps, wps[:1]]) if closed else wps
    seg = np.diff(a, axis=0)
    rel = p[:, None] - a[None, :-1]
    u = np.clip((rel * seg).sum(-1) / np.maximum(1e-9, (seg**2).sum(-1)), 0.0, 1.0)
    d = rel - u[..., None] * seg
    j = np.argmin((d**2).sum(-1), axis=1)
    d, s = d[np.arange(len(p)), j], seg[j]
    side = s[:, 0] * d[:, 1] - s[:, 1] * d[:, 0]
    if closed:
        side = -side * np.sign(np.sum(a[:-1, 0] * a[1:, 1] - a[1:, 0] * a[:-1, 1]))
    return np.hypot(d[:, 0], d[:, 1]) * np.sign(side)


def flight_specs(t: np.ndarray, e: np.ndarray, band: float, size: float) -> Dict[str, float]:
    """Course definitions (Lab 4, p. 6): transient = from the start until the deviation stays inside the tolerance band."""
    q = dict.fromkeys(("t_d (s)", "t_r (s)", "t_s (s)", "M_p (%)"), 0.0)
    inside = np.abs(e) <= band
    if not inside[0]:
        c = 1.0 - e / e[0]
        at = lambda f: float(t[np.argmax(c >= f)]) if (c >= f).any() else float("nan")
        hold = max(2, int(round(1.0 / max(1e-3, float(np.median(np.diff(t)))))))  # frames in one second
        settled = [k for k in range(len(t) - hold) if inside[k : k + hold].all()]
        q.update({"t_d (s)": at(0.5), "t_r (s)": at(0.9) - at(0.1), "t_s (s)": float(t[settled[0]]) if settled else float("nan")})
        q["M_p (%)"] = 100.0 * max(0.0, float((-np.sign(e[0]) * e).max())) / size
    k = 0 if np.isnan(q["t_s (s)"]) else int(np.searchsorted(t, q["t_s (s)"]))
    s = np.abs(e[k:])
    return dict(q, **{"e_ss 平均 (cm)": float(s.mean()), "e_ss RMS (cm)": float(np.sqrt(np.mean(s**2))), "最大誤差 (cm)": float(s.max()),
                      "穩態在容許帶內 (%)": 100.0 * float(np.mean(s <= band))})


def is_circle(wps: np.ndarray) -> bool:
    r = np.hypot(*(wps - wps.mean(0)).T)
    return bool(r.std() < 0.04 * r.mean())


def from_motion(t: np.ndarray, p: np.ndarray) -> int:
    """Index of the first horizontal motion: the firmware ignores rc for a while after take-off."""
    v = np.abs(p[5:, 0] - p[:-5, 0]) / np.maximum(1e-3, t[5:] - t[:-5])
    return int(np.argmax(v > 8.0)) if (v > 8.0).any() else 0


def newest_flight(folder: Optional[str]) -> Path:
    """Chosen flight, or the newest real one that followed the track for at least five seconds."""
    if folder:
        d = Path(folder)
        return d if (d / "data.csv").exists() else FINAL_DIR / folder
    for d in sorted((FINAL_DIR / "logs").glob("*_live"), reverse=True):
        if (d / "data.csv").exists() and (d / "data.mat").exists():
            df = pd.read_csv(d / "data.csv", usecols=["time_s", "phase"])
            if np.ptp(df["time_s"][df["phase"] == "TRACKING"].to_numpy() if (df["phase"] == "TRACKING").any() else np.zeros(1)) > 5.0:
                return d
    raise FileNotFoundError("logs/ 裡沒有可用的實飛紀錄")


def fig_flight(cfg: Dict[str, Any], out: Path, opt: Dict[str, Any], folder: Optional[str]) -> None:
    """Deviation from the line over time, split into transient and steady state: newest real flight and a simulated one."""
    d = newest_flight(folder)
    df = pd.read_csv(d / "data.csv")
    mat = loadmat(str(d / "data.mat"))
    end = df.index[df["phase"] == "TRACKING"].max()
    df = df[(df.index <= end) & (df["h_cm"] >= 40) & df["real_x_cm"].notna()]
    tool = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")) if (d / "config.yaml").exists() else {}
    new = tool.get("controller", {}).get("path_tracker") == "predictive"
    closed = bool(mat["closed_loop"].ravel()[0]) if "closed_loop" in mat else True
    scene = "circle" if closed and is_circle(mat["waypoints_cm"]) else "square" if closed else "theme2"
    seeds = sorted(((bench.fly((scene, s, opt))["rmse"], s) for s in range(9)))
    rows, wps, _, _ = bench.simulate((scene, seeds[4][1], opt))
    rows = rows[: np.where(rows[:, 1] == int(bench.MissionPhase.TRACKING))[0].max() + 1]
    kind = "實飛" if d.name.endswith("_live") else "模擬"
    sets = [(f"{kind} {d.name[:15]}（{'新' if new else '舊'}控制器）", df["time_s"].to_numpy(float), df[["real_x_cm", "real_y_cm"]].to_numpy(float),
             mat["waypoints_cm"]), ("模擬（新控制器，RMSE 居中的一趟）", rows[:, 0], rows[:, 2:4], wps)]
    fig, axes = plt.subplots(2, 1, figsize=(9.6, 6.2), sharex=True, sharey=True)
    table = []
    for ax, (name, t, p, w) in zip(axes, sets):
        k = from_motion(t, p)
        t, e = t[k:] - t[k], deviation(p[k:], w, closed)
        r = float(np.hypot(*(w - w.mean(0)).T).mean())
        band, size = (0.05 * r, r) if closed and is_circle(w) else (7.5, 150.0)
        q = flight_specs(t, e, band, size)
        table.append([name, f"{band:.2f}", *("—" if np.isnan(v) else f"{v:.2f}" for v in q.values())])
        ts = q["t_s (s)"]
        ax.axhspan(-band, band, color=GRID, zorder=0)
        ax.axhline(0.0, color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=1)
        ax.plot(t, e, color=BLUE)
        settled = f"，$t_s$ = {ts:.1f} s" if np.isfinite(ts) else "，未穩定留在容許帶內"
        ax.set_title(f"{name}\n$t_r$ = {q['t_r (s)']:.1f} s{settled}，$M_p$ = {q['M_p (%)']:.0f} %，穩態誤差平均 {q['e_ss 平均 (cm)']:.1f} cm、RMS {q['e_ss RMS (cm)']:.1f} cm")
        if np.isfinite(ts) and ts > 0.0:
            ax.axvline(ts, color=INK2, lw=1.2, ls=(0, (2, 2)))
            ax.annotate("左側暫態、右側穩態", (ts, 0.97), (8, 0), xycoords=("data", "axes fraction"), textcoords="offset points", ha="left", va="top",
                        color=INK2, fontsize=9.5)
        ax.set_ylabel("離紅線中心 (cm)")
    axes[0].set_xlim(0.0, None)
    axes[1].set_xlabel("開始移動後的時間 (s)")
    fig.text(0.01, -0.01, ("正值在軌跡外側、負值在內側" if closed else "正值在前進方向右側、負值在左側") + "；灰帶為 5 % 容許範圍；$t_s$ 是進入灰帶後至少停留 1 秒的時刻", color=INK2, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out / "fig7_transient_steady_state.png")
    plt.close(fig)
    write_table(out / "table_flight_specs.csv", ["飛行", "容許帶 ± (cm)", "t_d (s)", "t_r (s)", "t_s (s)", "M_p (%)", "e_ss 平均 (cm)", "e_ss RMS (cm)",
                                                 "穩態最大誤差 (cm)", "穩態在容許帶內 (%)"], table)


# ----------------------------------------------------------------------------------------------------------------------
# Contribution of the design elements
# ----------------------------------------------------------------------------------------------------------------------
VARIANTS = ("完整控制器", "拿掉前饋", "拿掉延遲預測", "拿掉死區補償", "拿掉積分與漂移抵銷", "拿掉高度增益修正", "拿掉飛行中自動修正", "參考點不等飛機", "拿掉回授（只有前饋）")


def fly_variant(job: Tuple[str, int, Dict[str, Any], Dict[str, Any]]) -> Dict[str, float]:
    """One simulated lap with one element of the controller switched off (runs in a worker process)."""
    name, seed, opt, pred = job
    ctrl, model, obs = PredictivePathController, AxisModel, AxisObserver
    axis_law, reference, to_rc, ahead, make = ctrl._axis, ctrl._reference, model.to_rc, obs.lookahead, model.__dict__["from_dict"]
    speeds: Dict[str, Any] = {}

    def part(keep_ff: bool) -> Any:
        def law(self: Any, m: Any, g: Any, o: Any, axis: int, integ: float, dt: float, ref: Any) -> Tuple[float, float]:
            w, integ = axis_law(self, m, g, o, axis, integ, dt, ref)
            ff = self.dbg["xz"[axis] + "_ff"]
            return (ff if keep_ff else w - ff), integ
        return law

    if name == "拿掉前饋":
        ctrl._axis = part(False)
    elif name == "拿掉回授（只有前饋）":
        ctrl._axis = part(True)
    elif name == "拿掉延遲預測":
        obs.lookahead = lambda self, h: ahead(self, 0.0)
        ctrl._reference = lambda self, th, axis: reference(self, th - (self.mx if axis == 0 else self.mz).delay_s - self.extra_delay, axis)
    elif name == "拿掉死區補償":
        model.to_rc = lambda self, w, h, blend: w / self.k(h)
    elif name == "拿掉高度增益修正":
        model.from_dict = classmethod(lambda cls, d: replace(make.__func__(cls, d), height_slope=0.0))
    elif name == "拿掉積分與漂移抵銷":
        speeds = {a: dict(pred[a], ki=0.0, kw=0.0) for a in ("x", "z")}
    elif name == "拿掉飛行中自動修正":
        speeds = {"adapt": dict(pred["adapt"], x=0.0, z=0.0)}
    elif name == "參考點不等飛機":
        speeds = {"clock_gain": 0.0}
    try:
        return bench.fly(("circle", seed, dict(opt, speeds=speeds)))
    finally:
        ctrl._axis, ctrl._reference, model.to_rc, obs.lookahead = axis_law, reference, to_rc, ahead
        model.from_dict = make


def fig_ablation(cfg: Dict[str, Any], out: Path, opt: Dict[str, Any], pool: ProcessPoolExecutor, n: int) -> None:
    """Tracking error and total time after removing one element at a time."""
    pred = cfg["controller"]["predictive"]
    res = {}
    for v in VARIANTS:
        ok = [f for f in pool.map(fly_variant, [(v, s, opt, pred) for s in range(n)]) if f["ok"]]
        res[v] = [float(np.mean([f[k] for f in ok])) for k in ("rmse", "max", "total")] + [float(np.percentile([f["rmse"] for f in ok], 95)), 100.0 * len(ok) / n]
    show = VARIANTS[:-1]
    y = np.arange(len(show))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), sharey=True)
    for ax, k, title, unit in ((axes[0], 0, "循跡 RMSE (cm)", "{:.2f}"), (axes[1], 2, "總時間 (s)", "{:.1f}")):
        val = [res[v][k] for v in show]
        ax.barh(y, val, height=0.62, color=[BLUE] + [RAMP[0]] * (len(show) - 1))
        for yy, v in zip(y, val):
            ax.text(v + 0.02 * max(val), yy, unit.format(v), va="center", color=INK, fontsize=9.5)
        ax.axvline(val[0], color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=3)
        ax.set_title(title)
        ax.set_xlim(0.0, 1.13 * max(val))
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, show)
    fig.suptitle(f"每一項設計的貢獻（模擬圓形，各 {n} 趟平均）", x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, -0.02, f"沒有回授、只用前饋時 RMSE 為 {res[VARIANTS[-1]][0]:.1f} cm，超出圖面所以沒有畫出。虛線為完整控制器。", color=INK2, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out / "fig8_design_contribution.png")
    plt.close(fig)
    write_table(out / "table_design_contribution.csv", ["控制器", "RMSE (cm)", "RMSE 95 % (cm)", "最大誤差 (cm)", "總時間 (s)", "完成率 (%)"],
                [[v, f"{r[0]:.2f}", f"{r[3]:.2f}", f"{r[1]:.1f}", f"{r[2]:.1f}", f"{r[4]:.0f}"] for v, r in res.items()])


def main() -> None:
    ap = argparse.ArgumentParser(description="Figures for the written report")
    ap.add_argument("--config", default=None)
    ap.add_argument("--n", type=int, default=40, help="simulated flights per controller")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(FINAL_DIR / "archive" / "report_figures"))
    ap.add_argument("--only", default="0,1,2,3,4,5,6,7,8", help="comma list of figure numbers")
    ap.add_argument("--flight", default=None, help="log folder for figure 7 (default: newest real flight)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    opt = dict(config=args.config, controller="predictive", speeds={}, spread=1.0, scale=1.0)
    todo = {int(k) for k in args.only.split(",")}
    with ProcessPoolExecutor(args.workers) as pool:
        if 0 in todo:
            fig_architecture(cfg, out)
        if 1 in todo:
            fig_model(cfg, out)
        if 2 in todo:
            fig_gains(cfg, out)
        if 3 in todo:
            fig_paths(out, opt, list(range(9)))
        if 4 in todo:
            new = list(pool.map(bench.fly, [("circle", s, opt) for s in range(args.n)]))
            old = list(pool.map(bench.fly, [("circle", s, dict(opt, controller="legacy", wall_guard=False)) for s in range(args.n)]))
            fig_benchmark(out, new, old)
        if 5 in todo:
            fig_loop(cfg, out)
        if 6 in todo:
            fig_specs(cfg, out)
        if 7 in todo:
            try:
                fig_flight(cfg, out, opt, args.flight)
            except FileNotFoundError as e:
                print(f"[Report] 略過圖 7：{e}")
        if 8 in todo:
            fig_ablation(cfg, out, opt, pool, args.n)
    print(f"[Report] 圖表已輸出到 {out}")


if __name__ == "__main__":
    main()
