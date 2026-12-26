"""Report data of every flight: figures, tables, time-domain specifications and control theory, made right after landing.

  logs/<flight>/report/   fig1_path ... fig8_poles .png, specs.json, tables.xlsx, data.txt
  logs/summary.csv/.xlsx  one row per flight (rebuilt every time)

  python python/flight_report.py               newest flight
  python python/flight_report.py <folder>      one flight
  python python/flight_report.py --all         every flight again + summary
  python python/flight_report.py --summary     only the summary and the comparison figures
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import yaml

import control_theory as ct
from config_loader import FINAL_DIR
from path_controller import AxisModel

LOGS = FINAL_DIR / "logs"
INK, INK2, GRID, AXIS, WASH = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f4f4f4"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
VIEW_NAME = {"board": "投影到板子（有修正）", "camera": "攝影機畫面（不修正）"}
AXIS_NAME = {"x": "水平 X", "z": "垂直 Z"}
SPEC_TEXT = {"t_d_s": "延遲時間 t_d (s)", "t_r_s": "上升時間 t_r (s)", "t_p_s": "尖峰時間 t_p (s)", "t_s_s": "安定時間 t_s (s)",
             "M_p_pct": "最大超越量 M_p (%)", "e_ss_cm": "穩態誤差 e_ss (cm)"}


def _pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": ["Microsoft JhengHei", "Segoe UI", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
        "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.grid": True,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False, "legend.labelcolor": INK, "lines.linewidth": 1.8,
        "axes.unicode_minus": False, "savefig.dpi": 170, "figure.facecolor": "white",
    })
    return plt


# ----------------------------------------------------------------------------------------------------------------------
# Data of one flight
# ----------------------------------------------------------------------------------------------------------------------
def deviation(p: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Signed distance from the closed white line [cm]; + = outside."""
    a = np.vstack([line, line[:1]])
    seg = np.diff(a, axis=0)
    rel = p[:, None] - a[None, :-1]
    u = np.clip((rel * seg).sum(-1) / np.maximum(1e-9, (seg**2).sum(-1)), 0.0, 1.0)
    d = rel - u[..., None] * seg
    r2 = (d**2).sum(-1)
    j = np.argmin(np.where(np.isfinite(r2), r2, 1e18), axis=1)
    d, s = d[np.arange(len(p)), j], seg[j]
    turn = np.sign(np.sum(a[:-1, 0] * a[1:, 1] - a[1:, 0] * a[:-1, 1]))
    return np.hypot(d[:, 0], d[:, 1]) * np.where(-(s[:, 0] * d[:, 1] - s[:, 1] * d[:, 0]) * turn >= 0, 1.0, -1.0)


class Flight:
    def __init__(self, run: Path, real: bool = False):
        """real=True: as the score sees it, with the distance measured in the video and the white line with its real corners."""
        self.run, self.out = run, run / "report"
        self.cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        self.info: Dict[str, Any] = json.loads((run / "info.json").read_text(encoding="utf-8")) if (run / "info.json").exists() else {}
        with (run / "data.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.phase = np.array([r["phase"] for r in rows])
        self.col = {k: np.array([float(r[k]) if r[k] not in ("", None) else math.nan for r in rows]) for k in rows[0] if k != "phase"}
        self.t = self.col["time_s"]
        self.line = np.array(self.info["line_cm"], float)
        self.view = "camera" if self.info.get("view", "board") == "camera" else "board"   # "middle": shown as "board"
        self.p = {v: np.column_stack([self.col[f"x_{v}_cm"], self.col[f"y_{v}_cm"]]) for v in ("board", "camera")}
        self.gap: Optional[np.ndarray] = None          # measured distance from the board
        if real and self.info.get("camera"):
            import score

            self.gap = score.measured_gap(run, len(self.t))
            path = score.real_path(run, self.col, self.info["camera"])
            if path is not None:
                self.p["board"] = np.column_stack(path)
            self.line = np.array(score.scored_line(self.info), float)
        self.e = {v: deviation(self.p[v], self.line) for v in self.p}
        self.track = self.phase == "TRACKING"
        self.air = ~np.isin(self.phase, ("TAKEOFF", "LANDED"))
        self.models = {a: AxisModel.from_dict(self.info["models"][a]) for a in "xz"}
        self.gains = self.info["gains"]
        self.step_test = self.info.get("kind") == "step"
        self.dry = bool(self.info.get("dry_run"))

    def __getitem__(self, k: str) -> np.ndarray:
        return self.col[k]

    @property
    def title(self) -> str:
        i = self.info
        parts = [i.get("drone_label", ""), i.get("speed_label", ""), i.get("figure_label", "")]
        if i.get("experiment", "full") != "full":
            parts.append(i.get("experiment_label", ""))
        return ("模擬 " if self.dry else "實飛 ") + "・".join(p for p in parts if p) + f"　{self.run.name[:15]}"


def response(f: Flight, view: str) -> Dict[str, Any]:
    """Transient of the whole flight, course definition: distance from the ideal line, normalised to the distance at take-off."""
    e, t = f.e[view], f.t
    use = np.isfinite(e) & (f.phase != "LANDED")
    t, e = t[use], e[use]
    # At SPACE the drone stands on the floor below its joining point, the tracker needs a moment to find it
    launch = np.array([[f.info["launch"][view], 0.0]])
    e0 = float(abs(deviation(launch, f.line)[0]))
    known = (np.abs(f.p[view][use, 0] - f.info["launch"][view]) < 40.0) | (f.phase[use] != "TAKEOFF")
    t, e = np.r_[0.0, t[known]], np.r_[e0, e[known]]
    c = 1.0 - e / e0
    q = ct.step_specs(t, c, 1.0)
    inside = np.abs(e) <= 0.05 * e0
    hold = 30
    ok = [k for k in range(max(0, len(t) - hold)) if inside[k : k + hold].all()]
    q["t_s_s"] = float(t[ok[0]]) if ok else math.nan
    q["M_p_pct"] = 100.0 * max(0.0, float(c.max()) - 1.0)
    steady = t >= (q["t_s_s"] if ok else t[-1] - 3.0)
    q["e_ss_cm"] = float(np.mean(np.abs(e[steady])))
    return dict(t=t, e=e, c=c, e0=e0, band=0.05 * e0, specs=q)


def path_stats(e: np.ndarray) -> Dict[str, float]:
    e = e[np.isfinite(e)]
    if not len(e):
        return {}
    a = np.abs(e)
    return {"RMSE_cm": float(np.sqrt(np.mean(e**2))), "mean_cm": float(e.mean()), "mean_abs_cm": float(a.mean()), "p95_cm": float(np.percentile(a, 95)),
            "max_cm": float(a.max()), "within_2.5cm_pct": 100.0 * float(np.mean(a <= 2.5)), "within_5cm_pct": 100.0 * float(np.mean(a <= 5.0)),
            "within_10cm_pct": 100.0 * float(np.mean(a <= 10.0))}


def model_velocity(f: Flight, axis: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Measured velocity and velocity of the identified model driven by the rc that was really sent (+ one constant drift)."""
    from fit_tello_model import H, WIN, respond
    from scipy.signal import savgol_filter

    m = f.models[axis]
    p = f.p[f.view][:, 0 if axis == "x" else 1]
    ok = np.isfinite(p) & (f.phase != "LANDED")
    g = np.arange(f.t[ok][0], f.t[ok][-1] - 0.05, H)
    y = np.interp(g, f.t[ok], p[ok])
    high = np.interp(g, f.t[ok], f.p[f.view][ok, 1])
    sign = int(f.cfg["drone"]["axis_mapping"]["x_sign" if axis == "x" else "z_sign"])
    u = f["rc_a" if axis == "x" else "rc_c"] * sign
    sent = f.t + np.nan_to_num(f["send_ms"], nan=8.0) * 1e-3
    u = u[np.clip(np.searchsorted(sent, g, side="right") - 1, 0, len(u) - 1)]
    h = np.clip((-135.0 - high) / 75.0, -1.2, 1.2)
    w = m.gain * (1.0 + m.height_slope * h) * np.sign(u) * np.maximum(0.0, np.abs(u) - m.deadzone_rc)
    awake = float(f.info.get("awake_s") or 4.3)
    model = savgol_filter(respond(w, m.wn, m.zeta, m.delay_s), WIN, 2)
    meas = savgol_filter(y, WIN, 2, deriv=1, delta=H)
    use = g > awake + 0.6
    bias = float(np.mean((meas - model)[use])) if use.any() else 0.0
    return g[use], meas[use], model[use] + bias, bias


# ----------------------------------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------------------------------
def _save(plt: Any, fig: Any, f: Flight, name: str, title: str, rect: Tuple[float, ...] = (0, 0, 1, 0.95)) -> None:
    fig.suptitle(title, x=0.012, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout(rect=rect)
    fig.savefig(f.out / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def _legend(ax: Any, **kw: Any) -> None:
    """Legend on the title line, right-hand side: never on top of the curves."""
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.985), ncols=kw.pop("ncols", 4), borderaxespad=0.0, handlelength=1.6, columnspacing=1.2, fontsize=9, **kw)


def _band(ax: Any, line: np.ndarray, r: float, color: str) -> None:
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MPath

    a = np.vstack([line, line[:1]])
    d = np.roll(line, -1, axis=0) - np.roll(line, 1, axis=0)
    n = np.column_stack([d[:, 1], -d[:, 0]]) / np.maximum(1e-9, np.hypot(d[:, 0], d[:, 1]))[:, None]
    o, i = line + r * n, line - r * n
    ax.add_patch(PathPatch(MPath.make_compound_path(MPath(np.vstack([o, o[:1]])), MPath(np.vstack([i, i[:1]])[::-1])), fc=color, ec="none", zorder=0))


def fig_path(plt: Any, f: Flight) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 6.7), sharex=True, sharey=True)
    for ax, v in zip(axes, ("board", "camera")):
        up = f.line * [1, -1]
        _band(ax, up, 5.0, "#ededed")
        _band(ax, up, 2.5, "#dcdcdc")
        ax.plot(*np.vstack([up, up[:1]]).T, color=INK, lw=1.4, ls=(0, (5, 3)), label="理想白線（灰帶 ±2.5、±5 cm）")
        p = f.p[v] * [1, -1]
        ax.plot(*p[~f.track & (f.phase != "LANDED")].T, color=AXIS, lw=1.6, label="起飛、切入")
        ax.plot(*p[f.track].T, color=BLUE, lw=2.0, label="實際路徑")
        if f.track.any():
            a, b = p[f.track][0], p[f.track & np.isfinite(p[:, 0])][-1]
            ax.plot(*a, "o", ms=8, color=AQUA, mec="white", mew=1.5, label="開始循跡", zorder=5)
            ax.plot(*b, "s", ms=8, color=ORANGE, mec="white", mew=1.5, label="結束", zorder=5)
        s = path_stats(f.e[v][f.track])
        ax.set_title(f"{VIEW_NAME[v]}{'　← 本趟控制目標' if v == f.view else ''}\nRMSE {s['RMSE_cm']:.1f} cm・平均 {s['mean_cm']:+.1f} cm（+ 圈外）・±5 cm 內 {s['within_5cm_pct']:.0f} %", fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlabel("左右位置 (cm)")
        ax.set_xlim(up[:, 0].min() - 28, up[:, 0].max() + 28)
        ax.set_ylim(-4, up[:, 1].max() + 26)
    axes[0].set_ylabel("離地高度 (cm)")
    axes[0].legend(loc="center", fontsize=9)
    _save(plt, fig, f, "fig1_path", f"飛行路徑與理想白線　{f.title}")


def fig_response(plt: Any, f: Flight) -> None:
    r = response(f, f.view)
    t, c, e, q = r["t"], r["c"], r["e"], r["specs"]
    fig, axes = plt.subplots(2, 1, figsize=(10.4, 6.6), sharex=True, height_ratios=(1.25, 1.0))
    ax = axes[0]
    ax.axhspan(0.95, 1.05, color=GRID, zorder=0)
    ax.axhline(1.0, color=INK2, lw=1.2, ls=(0, (6, 4)))
    ax.plot(t, c, color=BLUE)
    y_at = lambda x: float(np.interp(x, t, c))
    marks = [("t_d_s", 0.5, "延遲時間 $t_d$"), ("t_s_s", None, "安定時間 $t_s$"), ("t_p_s", None, "尖峰時間 $t_p$")]
    for k, level, name in marks:
        x = q[k]
        if math.isfinite(x) and x > 0:
            y = level if level else y_at(x)
            ax.plot([x, x], [-0.05, y], color=AXIS, lw=1.0, zorder=1)
            ax.plot(x, y, "o", ms=7, color=BLUE, mec="white", mew=1.5, zorder=4)
    text = [f"$t_d$ = {q['t_d_s']:.2f} s　$t_r$ (10→90 %) = {q['t_r_s']:.2f} s　$t_s$ (±5 %) = {q['t_s_s']:.2f} s",
            f"$M_p$ = {q['M_p_pct']:.1f} %　$t_p$ = {q['t_p_s']:.2f} s　$e_{{ss}}$（平均離線）= {q['e_ss_cm']:.2f} cm"]
    ax.text(0.985, 0.08, "\n".join(text), transform=ax.transAxes, ha="right", va="bottom", color=INK, fontsize=10.5, bbox=dict(fc="white", ec=GRID, pad=6))
    ax.set_ylabel("c(t)　（1 = 理想白線）")
    ax.set_title(f"正規化響應：t = 0 是按下空白鍵，0 = 停在地上（離線 {r['e0']:.0f} cm），1 = 壓在白線上")
    ax.set_ylim(-0.05, max(1.25, float(c.max()) + 0.08))
    ax = axes[1]
    for b, col in ((10, WASH), (5, "#ededed"), (2.5, "#dcdcdc")):
        ax.axhspan(-b, b, color=col, zorder=0)
    ax.axhline(0, color=INK2, lw=1.0)
    ax.plot(t, e, color=BLUE)
    ax.set_ylim(-14, 14)
    ax.set_ylabel("離線距離 (cm)　+ = 圈外")
    ax.set_xlabel("按下空白鍵後的時間 (s)")
    ax.set_title("放大看穩態：灰帶由內到外為 ±2.5、±5、±10 cm")
    ax.set_xlim(0, t[-1])
    _save(plt, fig, f, "fig2_time_response", f"暫態與穩態（{VIEW_NAME[f.view]}）　{f.title}")


def fig_tracking(plt: Any, f: Flight) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10.4, 7.6), sharex=True)
    ok = f.phase != "LANDED"
    v = f.p[f.view]
    for ax, k, sgn, name in ((axes[0], "x", 1, "左右位置 (cm)"), (axes[1], "z", -1, "離地高度 (cm)")):
        r, c = f[f"{k}_ref"], v[:, 0 if k == "x" else 1]
        late = f.t + f.models[k].delay_s  # the logged reference belongs to the moment when the command takes effect
        good = np.isfinite(r)
        r = np.interp(f.t, late[good], r[good], left=np.nan) if good.sum() > 5 else r
        ax.plot(f.t[ok], sgn * r[ok], color=INK, lw=1.4, ls=(0, (5, 3)), label="參考軌跡 r(t)")
        ax.plot(f.t[ok], sgn * c[ok], color=BLUE, label="實際位置 c(t)")
        e = (r - c)[f.track]
        ax.set_title(f"{AXIS_NAME[k]}：追蹤誤差 RMS {np.sqrt(np.nanmean(e**2)):.1f} cm" if np.isfinite(e).any() else AXIS_NAME[k])
        ax.set_ylabel(name)
    _legend(axes[0])
    speed = np.hypot(f["x_vest"], f["z_vest"])
    plan = np.hypot(f["x_vref"], f["z_vref"])
    axes[2].plot(f.t[ok], plan[ok], color=INK, lw=1.4, ls=(0, (5, 3)), label="規劃速度")
    axes[2].plot(f.t[ok], speed[ok], color=BLUE, label="實際速度（觀測器估計）")
    axes[2].set_title(f"沿線速度：循跡段平均 {np.nanmean(speed[f.track]):.0f} cm/s")
    axes[2].set_ylabel("cm/s")
    axes[2].set_ylim(0, None)
    _legend(axes[2])
    axes[2].set_xlabel("按下空白鍵後的時間 (s)")
    axes[2].set_xlim(0, f.t[ok][-1])
    _save(plt, fig, f, "fig3_tracking", f"參考輸入與輸出　{f.title}")


def fig_control(plt: Any, f: Flight) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(12.4, 7.8), sharex=True, height_ratios=(1.0, 1.35, 1.0))
    ok = f.air
    for j, k in enumerate("xz"):
        ax = axes[0, j]
        ax.axhline(0, color=AXIS, lw=1.0)
        ax.plot(f.t[ok], f[f"{k}_e"][ok], color=BLUE)
        ax.set_title(f"{AXIS_NAME[k]}（+ = {'右' if k == 'x' else '下'}）：預測誤差 e")
        ax = axes[1, j]
        ax.axhline(0, color=AXIS, lw=1.0)
        for part, col, name in (("ff", BLUE, "前饋"), ("p", ORANGE, "比例 P"), ("i", AQUA, "積分 I＋漂移補償"), ("d", YELLOW, "微分 D")):
            y = f[f"{k}_{part}"] + (np.nan_to_num(f[f"{k}_dist"]) if part == "i" else 0.0)
            ax.plot(f.t[ok], y[ok], color=col, lw=1.5, label=name)
        ax.set_title("控制量的組成（換算成速度指令）")
        ax = axes[2, j]
        ax.axhline(0, color=AXIS, lw=1.0)
        rc = f["rc_a" if k == "x" else "rc_c"]
        ax.step(f.t[ok], rc[ok], where="post", color=BLUE, lw=1.4)
        ax.set_title(f"送給 Tello 的搖桿指令 {'a（左右）' if k == 'x' else 'c（油門）'}")
        ax.set_xlabel("按下空白鍵後的時間 (s)")
        ax.set_xlim(f.t[ok][0], f.t[ok][-1])
    axes[0, 0].set_ylabel("cm")
    axes[1, 0].set_ylabel("cm/s")
    axes[2, 0].set_ylabel("RC (−100～100)")
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(0.995, 0.985), ncols=4, fontsize=9)
    _save(plt, fig, f, "fig4_control_effort", f"控制器各項的作用　{f.title}")


def fig_gap(plt: Any, f: Flight) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10.4, 5.4), sharex=True, height_ratios=(1.4, 1.0))
    ok = f.air
    ref = float(f.cfg["controller"]["gap_hold"]["ref_cm"])
    axes[0].axhline(ref, color=INK, lw=1.4, ls=(0, (5, 3)), label="目標")
    axes[0].plot(f.t[ok], f["gap_size_cm"][ok], color=AXIS, lw=1.0, label="只看機身大小")
    axes[0].plot(f.t[ok], f["gap_tof_cm"][ok], ".", ms=4, color=ORANGE, label="只看高度感測器")
    axes[0].plot(f.t[ok], f["gap_cm"][ok], color=BLUE, label="融合（卡爾曼濾波）")
    axes[0].set_ylim(0, 120)
    axes[0].set_ylabel("cm")
    _legend(axes[0])
    axes[0].set_title("飛機離板子的距離")
    axes[1].axhline(0, color=AXIS, lw=1.0)
    axes[1].step(f.t[ok], f["rc_b"][ok], where="post", color=BLUE, lw=1.4)
    axes[1].set_title("前後搖桿指令 b（+ = 往板子）")
    axes[1].set_ylabel("RC")
    axes[1].set_xlabel("按下空白鍵後的時間 (s)")
    axes[1].set_xlim(f.t[ok][0], f.t[ok][-1])
    _save(plt, fig, f, "fig5_board_distance", f"離板距離控制　{f.title}")


def fig_model(plt: Any, f: Flight, specs: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10.4, 5.8), sharex=True)
    specs["model_fit"] = {}
    for ax, k in zip(axes, "xz"):
        g, meas, model, bias = model_velocity(f, k)
        err = float(np.sqrt(np.mean((meas - model) ** 2)))
        fit = 100.0 * (1.0 - np.linalg.norm(meas - model) / max(1e-9, np.linalg.norm(meas - meas.mean())))
        specs["model_fit"][k] = {"rms_cm_s": round(err, 2), "fit_pct": round(fit, 1), "drift_cm_s": round(bias, 2)}
        sgn = 1 if k == "x" else -1
        ax.plot(g, sgn * meas, color=BLUE, label="實測速度")
        ax.plot(g, sgn * model, color=ORANGE, label="鑑別模型（輸入實際送出的指令）")
        ax.set_title(f"{AXIS_NAME[k]}：誤差 RMS {err:.1f} cm/s，吻合度 {fit:.0f} %，漂移 {sgn * bias:+.1f} cm/s")
        ax.set_ylabel("cm/s")
    _legend(axes[1])
    axes[1].set_xlabel("按下空白鍵後的時間 (s)")
    _save(plt, fig, f, "fig6_model_validation", f"系統模型驗證　{f.title}")


def fig_bode(plt: Any, f: Flight, specs: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 6.8), sharex=True, sharey="row")
    specs["loop"] = {}
    for j, k in enumerate("xz"):
        w, l = ct.program_loop(f.cfg, f.models, f.gains, k)
        m, g = f.models[k], f.gains[k]
        ww = np.geomspace(w[0], w[-1], 400)
        curves = [("本程式（有延遲補償）", BLUE, ct.margins(w, l)),
                  ("同樣的 PID、沒有延遲補償", ORANGE, ct.margins(ww, ct.pid_loop(m, g["kp"], g["ki"], g["kd"], ww)))]
        specs["loop"][k] = {n: {q: round(float(c[q]), 3) for q in ("wc", "pm", "gm", "delay", "ms")} for n, (_, _, c) in zip(("program", "plain_pid"), curves)}
        for name, col, c in curves:
            axes[0, j].plot(c["f"], c["mag"], color=col, label=name)
            axes[1, j].plot(c["f"], c["ph"], color=col)
            if math.isfinite(c["wc"]):
                axes[1, j].plot([c["wc"]] * 2, [-180, -180 + c["pm"]], color=col, lw=1.2)
                axes[1, j].plot(c["wc"], -180 + c["pm"], "o", ms=7, color=col, mec="white", mew=1.5)
        axes[0, j].axhline(0, color=INK2, lw=1.0, ls=(0, (6, 4)))
        axes[1, j].axhline(-180, color=INK2, lw=1.0, ls=(0, (6, 4)))
        a, b = curves[0][2], curves[1][2]
        axes[0, j].set_title(f"{AXIS_NAME[k]}：$K_p$={g['kp']:.2f}、$K_i$={g['ki']:.2f}、$K_d$={g['kd']:.2f}\n"
                             f"本程式 PM {a['pm']:.0f}°、GM {a['gm']:.1f} dB、可再容許延遲 {a['delay']:.0f} ms")
        axes[1, j].set_title(f"沒有延遲補償時 PM 只剩 {b['pm']:.0f}°、GM {b['gm']:.1f} dB")
        axes[1, j].set_xlabel("頻率 (rad/s)")
        axes[0, j].set_xscale("log")
    axes[0, 0].set_ylim(-40, 40)
    axes[1, 0].set_ylim(-360, -60)
    axes[1, 0].set_yticks((-360, -270, -180, -90))
    axes[0, 0].set_ylabel("|L(jω)| (dB)")
    axes[1, 0].set_ylabel("∠L(jω) (°)")
    axes[0, 0].legend(loc="lower left")
    _save(plt, fig, f, "fig7_bode", f"開迴路波德圖與穩定裕度　{f.info.get('drone_label', '')}", (0, 0, 1, 0.96))


def fig_poles(plt: Any, f: Flight, specs: Dict[str, Any]) -> None:
    """Root locus over Kp without and with delay compensation, and the predicted step response of the loop."""
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 7.6))
    specs["design_step"], specs["poles"] = {}, {}
    for row, k in zip(axes, "xz"):
        m, g = f.models[k], f.gains[k]
        ri, rd = g["ki"] / g["kp"], g["kd"] / g["kp"]
        scale = np.r_[np.linspace(0.02, 1.0, 60), np.linspace(1.02, 4.0, 90)]
        for ax, delay, name in ((row[0], None, "沒有延遲補償"), (row[1], 0.0, "有延遲補償（理想預測）")):
            roots = [ct.closed_loop_poles(m, g["kp"] * q, g["kp"] * q * ri, g["kp"] * q * rd, delay) for q in scale]
            for q, r in zip(scale, roots):
                ax.plot(r.real, r.imag, ".", ms=2.5, color=AXIS if q > 1 else BLUE, alpha=0.8)
            now = ct.closed_loop_poles(m, g["kp"], g["ki"], g["kd"], delay)
            ax.plot(now.real, now.imag, "x", ms=9, mew=2.2, color=ORANGE)
            ax.axvline(0, color=INK2, lw=1.2)
            dom = now[np.argmax(np.where(np.abs(now) > 0.5, now.real, -99))]
            zeta = -dom.real / abs(dom)
            specs["poles"].setdefault(k, {})["plain" if delay is None else "compensated"] = [[round(z.real, 3), round(z.imag, 3)] for z in now]
            kc = ct.critical_gain(m, ri, rd) / g["kp"] if delay is None else math.inf
            ax.set_title(f"{AXIS_NAME[k]} 根軌跡，{name}\n主極點 ζ = {zeta:.2f}、ωn = {abs(dom):.1f} rad/s" + (f"，臨界增益 {kc:.1f} 倍" if math.isfinite(kc) else ""), fontsize=10)
            ax.set_xlim(-14, 5)
            ax.set_ylim(-13, 13)
            ax.set_xlabel("實部 (1/s)")
        row[0].set_ylabel("虛部 (rad/s)")
        step = 20.0
        ts, xs = ct.simulate_step(f.cfg, f.models, f.gains, k, step, 5.0)
        q = ct.step_specs(ts, xs, step)
        specs["design_step"][k] = {a: None if not math.isfinite(b) else round(float(b), 3) for a, b in q.items()}
        ax = row[2]
        ax.axhspan(0.95 * step, 1.05 * step, color=GRID, zorder=0)
        ax.axhline(step, color=INK2, lw=1.2, ls=(0, (6, 4)))
        ax.plot(ts, xs, color=BLUE)
        ax.set_xlim(0, 5)
        ax.set_ylim(0, 1.3 * step)
        ax.set_xlabel("時間 (s)")
        ax.set_title(f"20 cm 步階（模擬）：$t_d$ {q['t_d_s']:.2f}、$t_r$ {q['t_r_s']:.2f}、$t_s$ {q['t_s_s']:.2f} s\n$M_p$ {q['M_p_pct']:.0f} %、$e_{{ss}}$ {abs(q['e_ss_cm']):.1f} cm", fontsize=10)
    axes[0, 0].plot([], [], ".", color=BLUE, label="$K$ 由 0 增加到現在的值")
    axes[0, 0].plot([], [], ".", color=AXIS, label="$K$ 再加大到 4 倍")
    axes[0, 0].plot([], [], "x", mew=2.2, color=ORANGE, label="現在的極點")
    axes[0, 0].legend(loc="lower left", fontsize=8.5)
    _save(plt, fig, f, "fig8_root_locus_and_step", f"閉迴路極點與設計規格　{f.info.get('drone_label', '')}")


def fig_steps(plt: Any, f: Flight, specs: Dict[str, Any]) -> None:
    """Step-response flight: measured and modelled response of every gain set, specifications and margins."""
    tests, s = f.info["step_test"]["tests"], f.info["step_test"]
    no = f["test_no"]
    rows = []
    w = np.geomspace(0.2, 40, 500)
    for k in "xz":
        use = [n for n, q in enumerate(tests) if q["axis"] == k]
        if not use:      # a short flight of the report mode may hold one axis only
            continue
        fig, axes = plt.subplots(2, len(use), figsize=(max(6.1, 3.05 * len(use)), 6.2), sharex=True, sharey="row", height_ratios=(1.35, 1.0), squeeze=False)
        step, i = float(s[f"{k}_step_cm"]), 0 if k == "x" else 1
        for col, n in enumerate(use):
            q, meas = tests[n], []
            ax, au = axes[0, col], axes[1, col]
            ax.axhspan(0.95, 1.05, color=GRID, zorder=0)
            ax.axhline(1.0, color=INK2, lw=1.2, ls=(0, (6, 4)))
            for side in (0, 1):
                sel = (no == 2 * n + side) & np.isfinite(f["raw_x_cm"])
                if sel.sum() < 20:
                    continue
                t = f.t[sel] - f.t[sel][0]
                y = f["raw_x_cm" if k == "x" else "raw_y_cm"][sel]
                goal = float(np.nanmedian(f[f"{k}_ref"][sel]))
                sgn = 1.0 if (goal - y[0]) > 0 else -1.0
                y = sgn * (y - (goal - sgn * step))  # 0 = where the step was planned to start, `step` = target
                r = ct.step_specs(t, y, step)
                meas.append(r)
                ax.plot(t, y / step, color=BLUE, lw=1.6, alpha=1.0 if side == 0 else 0.55, label=("實測（去、回）" if side == 0 and col == 0 else None))
                sx = int(f.cfg["drone"]["axis_mapping"]["x_sign" if k == "x" else "z_sign"])
                au.step(t, sgn * sx * f["rc_a" if k == "x" else "rc_c"][sel], where="post", color=BLUE, lw=1.2, alpha=1.0 if side == 0 else 0.55)
            ts, xs = ct.simulate_step(f.cfg, f.models, f.gains, k, step, float(s[f"{k}_hold_s"]), q)
            sim = ct.step_specs(ts, xs, step)
            ax.plot(ts, xs / step, color=ORANGE, lw=1.6, label="模型預測" if col == 0 else None)
            mg = ct.margins(w, ct.pid_loop(f.models[k], q["kp"], q["ki"], q["kd"], w))
            avg = {a: float(np.nanmean([r[a] for r in meas])) if any(math.isfinite(r[a]) for r in meas) else math.nan for a in ct.SPEC_NAMES}
            avg["e_ss_cm"] = float(np.mean([abs(r["e_ss_cm"]) for r in meas])) if meas else math.nan
            show = lambda v, n=2: "—" if not math.isfinite(v) else f"{v:.{n}f}"
            ax.set_title(f"{q['label'].replace(' + delay compensation', '＋延遲補償').replace('  low Kp', '（低 Kp）').replace('  high Kp', '（高 Kp）')}\n$K_p$ {q['kp']}　$K_i$ {q['ki']}　$K_d$ {q['kd']}", fontsize=9.5)
            ax.text(0.97, 0.04, f"$t_r$ {show(avg['t_r_s'])} s　$t_s$ {show(avg['t_s_s'])} s\n$M_p$ {show(avg['M_p_pct'], 0)} %　$e_{{ss}}$ {show(avg['e_ss_cm'], 1)} cm", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=8.8, color=INK, bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))
            au.axhline(0, color=AXIS, lw=1.0)
            au.set_xlabel("時間 (s)")
            base = {"axis": k, "label": q["label"], "kp": q["kp"], "ki": q["ki"], "kd": q["kd"], "delay_comp": bool(q.get("pred"))}
            rows.append({**base, **{f"measured_{a}": avg[a] for a in ct.SPEC_NAMES}, **{f"model_{a}": abs(sim[a]) if a == "e_ss_cm" else sim[a] for a in ct.SPEC_NAMES},
                         "PM_deg": mg["pm"], "GM_dB": mg["gm"], "n": len(meas)})
        axes[0, 0].set_ylim(-0.15, 1.95)
        axes[0, 0].set_ylabel("正規化位置（1 = 目標）")
        axes[1, 0].set_ylabel("搖桿指令 (RC)")
        axes[0, 0].legend(loc="upper right", fontsize=8.5)
        _save(plt, fig, f, f"fig1_steps_{k}", f"{AXIS_NAME[k]} {step:.0f} cm 步階響應：不同 Kp、Ki、Kd　{f.title}", (0, 0, 1, 0.96))
    specs["step_tests"] = [{k: (None if isinstance(v, float) and not math.isfinite(v) else round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]


# ----------------------------------------------------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------------------------------------------------
def write_tables(f: Flight, specs: Dict[str, Any]) -> None:
    """Everything in one workbook: specifications, step tests, model and margins, all samples."""
    import xlsxwriter

    book = xlsxwriter.Workbook(str(f.out / "tables.xlsx"), {"nan_inf_to_errors": True})
    head, num = book.add_format({"bold": True, "bg_color": "#f4f4f4", "text_wrap": True, "valign": "top"}), book.add_format({"num_format": "0.00"})
    sh = book.add_worksheet("規格")
    sh.set_column(0, 0, 34)
    sh.set_column(1, 2, 22)
    row = 0
    for name, v in (("飛行", f.run.name), ("無人機", f.info.get("drone_label")), ("評分基準", VIEW_NAME[f.view]), ("速度", f.info.get("speed_label")),
                    ("控制器", f.info.get("experiment_label")), ("圖形", f.info.get("figure_label")), ("電池 (%)", f"{f.info.get('battery_start')} → {f.info.get('battery_end')}"),
                    ("按空白鍵到送出降落 (s)", specs["total_s"]), ("循跡一圈 (s)", specs["track_s"])):
        sh.write(row, 0, name, head)
        sh.write(row, 1, v if v is not None else "")
        row += 1
    row += 1
    for c, v in enumerate(("路徑誤差（循跡段）", VIEW_NAME["board"], VIEW_NAME["camera"])):
        sh.write(row, c, v, head)
    for k in specs["views"]["board"]["path"]:
        row += 1
        sh.write(row, 0, k)
        for c, v in enumerate(("board", "camera")):
            sh.write_number(row, 1 + c, specs["views"][v]["path"][k], num)
    row += 2
    for c, v in enumerate(("時域規格（按空白鍵起算）", VIEW_NAME["board"], VIEW_NAME["camera"])):
        sh.write(row, c, v, head)
    for k, name in SPEC_TEXT.items():
        row += 1
        sh.write(row, 0, name)
        for c, v in enumerate(("board", "camera")):
            q = specs["views"][v]["response"].get(k)
            sh.write(row, 1 + c, "—" if q is None else q, num)
    sh = book.add_worksheet("模型與控制器")
    sh.set_column(0, 0, 30)
    sh.set_column(1, 2, 16)
    rows: List[List[Any]] = [["", "水平 X", "垂直 Z"]]
    for k, name in (("gain", "推力增益 K (cm/s per RC)"), ("deadzone_rc", "死區 (RC)"), ("wn", "自然頻率 ωn (rad/s)"), ("zeta", "阻尼比 ζ"), ("delay_s", "延遲 T (s)")):
        rows.append([name, *(getattr(f.models[a], k) for a in "xz")])
    rows += [[f"{k} (RC 單位)", *(f.gains[a][k] for a in "xz")] for k in ("kp", "ki", "kd")]
    for n, name in (("program", "本程式"), ("plain_pid", "無延遲補償")):
        for q, u in (("wc", "交越頻率 (rad/s)"), ("pm", "相位裕度 (°)"), ("gm", "增益裕度 (dB)"), ("delay", "延遲裕度 (ms)"), ("ms", "最大靈敏度 Ms")):
            if "loop" in specs:
                rows.append([f"{name}：{u}", *(specs["loop"][a][n][q] for a in "xz")])
    for a, b in specs.get("model_fit", {}).get("x", {}).items():
        rows.append([f"模型驗證 {a}", b, specs["model_fit"]["z"][a]])
    for r, line in enumerate(rows):
        for c, v in enumerate(line):
            sh.write(r, c, v if not isinstance(v, float) or math.isfinite(v) else "—", head if r == 0 or c == 0 else num)
    if specs.get("step_tests"):
        sh = book.add_worksheet("步階試飛")
        keys = list(specs["step_tests"][0])
        for c, k in enumerate(keys):
            sh.write(0, c, k, head)
            for r, q in enumerate(specs["step_tests"]):
                sh.write(r + 1, c, "—" if q[k] is None else q[k], num if isinstance(q[k], float) else None)
        sh.set_column(1, 1, 26)
    sh = book.add_worksheet("每一幀數據")
    names = ["phase", *f.col]
    for c, k in enumerate(names):
        sh.write(0, c, k, head)
        if k == "phase":
            sh.write_column(1, c, f.phase.tolist())
        else:
            for r, v in enumerate(np.round(f.col[k], 4).tolist()):
                if v == v:
                    sh.write_number(r + 1, c, v)
    sh.freeze_panes(1, 2)
    book.close()
    with (f.out / "data.txt").open("w", encoding="utf-8") as fh:  # tab separated, for MATLAB or Excel
        fh.write("\t".join(["phase", *f.col]) + "\n")
        cols = [f.phase, *(np.round(v, 4) for v in f.col.values())]
        fh.writelines("\t".join(str(v) for v in line) + "\n" for line in zip(*cols))


def make(run: Path, quiet: bool = False) -> Optional[Dict[str, Any]]:
    """All report files of one flight; a figure that fails never stops the others."""
    t0 = time.perf_counter()
    f = Flight(run, real=True)      # same path and same white line as the score on the result screen
    f.out.mkdir(exist_ok=True)
    clean = lambda d: {k: (None if isinstance(v, float) and not math.isfinite(v) else round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in d.items()}
    trk = f.t[f.track]
    specs: Dict[str, Any] = {"total_s": round(float(f.t[-1]), 2), "track_s": round(float(trk[-1] - trk[0]), 2) if len(trk) else None, "views": {}}
    if not f.step_test and len(trk) > 20:
        for v in ("board", "camera"):
            specs["views"][v] = {"path": clean(path_stats(f.e[v][f.track])), "response": clean(response(f, v)["specs"])}
        gap = f["gap_cm"][f.track]
        if np.isfinite(gap).any():
            specs["gap_cm"] = {"mean": round(float(np.nanmean(gap)), 1), "min": round(float(np.nanmin(gap)), 1), "max": round(float(np.nanmax(gap)), 1)}
        speed = np.hypot(f["x_vest"], f["z_vest"])[f.track]
        if np.isfinite(speed).any():
            specs["speed_mean_cm_s"] = round(float(np.nanmean(speed)), 1)
    plt = _pyplot()
    jobs: List[Tuple[Callable[..., None], Tuple[Any, ...]]] = []
    if f.step_test:
        jobs.append((fig_steps, (specs,)))
    elif len(trk) > 20:
        jobs += [(fig_path, ()), (fig_response, ())]
    if f.info.get("old_version"):  # flights of the two earlier programs: other control laws, no logged reference
        jobs += [(fig_gap, ()), (fig_model, (specs,))]
    else:
        jobs += [] if f.step_test else [(fig_tracking, ())]
        jobs += [(fig_control, ()), (fig_gap, ()), (fig_model, (specs,)), (fig_bode, (specs,)), (fig_poles, (specs,))]
    for job, extra in jobs:
        try:
            job(plt, f, *extra)
        except Exception as exc:  # noqa: BLE001 - the flight data are safe already
            plt.close("all")
            print(f"[Report] {job.__name__} 失敗：{exc}")
            if not quiet:
                traceback.print_exc()
    (f.out / "specs.json").write_text(json.dumps(specs, ensure_ascii=False, indent=1), encoding="utf-8")
    if specs["views"] or f.step_test:
        try:
            write_tables(f, specs if specs["views"] else {**specs, "views": {v: {"path": {}, "response": {}} for v in ("board", "camera")}})
        except Exception as exc:  # noqa: BLE001
            print(f"[Report] 表格失敗：{exc}")
    if not quiet:
        print(f"[Report] 報告圖表已存到 {f.out}（{time.perf_counter() - t0:.1f} 秒）")
    return specs


# ----------------------------------------------------------------------------------------------------------------------
# All flights together
# ----------------------------------------------------------------------------------------------------------------------
def summary(logs: Path = LOGS, live_only: bool = True) -> List[Dict[str, Any]]:
    """One row per flight -> logs/summary.csv and .xlsx."""
    rows = []
    for run in sorted(p for p in logs.iterdir() if (p / "info.json").exists() and (p / "report" / "specs.json").exists()):
        i, s = (json.loads(q.read_text(encoding="utf-8")) for q in (run / "info.json", run / "report" / "specs.json"))
        if live_only and i.get("dry_run"):
            continue
        r: Dict[str, Any] = {"flight": run.name, "program": i.get("old_version") or "merged", "drone": i.get("drone"), "wifi": i.get("wifi"), "figure": i.get("figure"), "view": "camera" if i.get("view") == "camera" else "board", "speed": i.get("speed"),
                             "experiment": "step_test" if i.get("kind") == "step" else i.get("experiment"), "finished": i.get("finished"), "remark": i.get("remark"), "battery_start": i.get("battery_start"),
                             "battery_end": i.get("battery_end"), "total_s": s.get("total_s"), "track_s": s.get("track_s"), "touchdown_s": i.get("touchdown_s"),
                             "speed_mean_cm_s": s.get("speed_mean_cm_s"), "gap_mean_cm": s.get("gap_cm", {}).get("mean"), "gap_min_cm": s.get("gap_cm", {}).get("min")}
        for v in ("board", "camera"):
            for part in ("path", "response"):
                for k, x in s.get("views", {}).get(v, {}).get(part, {}).items():
                    r[f"{v}_{k}"] = x
        rows.append(r)
    if not rows:
        return rows
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (logs / "summary.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    try:
        import xlsxwriter

        book = xlsxwriter.Workbook(str(logs / "summary.xlsx"))
        sh, head = book.add_worksheet("所有飛行"), book.add_format({"bold": True, "bg_color": "#f4f4f4", "text_wrap": True, "valign": "top"})
        for c, k in enumerate(keys):
            sh.write(0, c, k, head)
            for n, r in enumerate(rows):
                if r.get(k) is not None:
                    sh.write(n + 1, c, r[k])
        sh.set_column(0, 0, 42)
        sh.set_column(1, len(keys), 11)
        sh.freeze_panes(1, 1)
        book.close()
    except Exception as exc:  # noqa: BLE001 - e.g. the file is open in Excel
        print(f"[Report] summary.xlsx 沒有更新（是不是正在 Excel 開著？）：{exc}")
    for job in (fig_all_flights, fig_experiments):
        try:
            job(rows, logs)
        except Exception as exc:  # noqa: BLE001
            print(f"[Report] {job.__name__} 失敗：{exc}")
    return rows


def fig_all_flights(rows: List[Dict[str, Any]], logs: Path) -> None:
    """Total time against path error of every completed lap, seen in the view the flight was controlled for."""
    names = (("classmate", ORANGE, "o", "同學的版本"), ("claude", AQUA, "s", "Claude 的舊版"), ("merged", BLUE, "D", "合併版"))
    use = [r for r in rows if r.get("finished") and r.get("experiment") == "full" and r.get(f"{r['view']}_RMSE_cm") is not None]
    if len(use) < 2:
        return
    plt = _pyplot()
    figures = [f for f in ("circle", "square", "polygon") if any((r["figure"] if r["figure"] in ("circle", "square") else "polygon") == f for r in use)]
    fig, axes = plt.subplots(1, len(figures), figsize=(5.6 * len(figures), 4.9), sharey=True, squeeze=False)
    for ax, shape in zip(axes[0], figures):
        ax.axhspan(0, 4.5, color=WASH, zorder=0)
        for prog, col, mark, name in names:
            q = [r for r in use if r["program"] == prog and (r["figure"] if r["figure"] in ("circle", "square") else "polygon") == shape]
            for d, face in (("drone1", col), ("drone2", "white")):
                p = [(r["total_s"], r[f"{r['view']}_RMSE_cm"], r["speed"]) for r in q if r["drone"] == d]
                if p:
                    ax.plot([a for a, _, _ in p], [b for _, b, _ in p], mark, ms=9, color=col, mfc=face, mec=col, mew=2.0, ls="none", label=f"{name}・{'一' if d == 'drone1' else '二'}號機")
                for a, b, sp in p:
                    ax.annotate({"safe": "安全", "fast": "快速", "ultra": "極速", "conservative": "保守", "official": ""}.get(sp, ""), (a, b), xytext=(7, 4), textcoords="offset points", fontsize=8.5, color=INK2)
        ax.set_title({"circle": "圓形", "square": "方形", "polygon": "多邊形"}[shape] + "（灰底：目標 4.5 cm 以內）")
        ax.set_xlabel("按空白鍵到送出降落指令 (s)")
        ax.set_ylim(0, None)
        ax.legend(fontsize=8.5, loc="upper left")
    axes[0][0].set_ylabel("循跡誤差 RMSE (cm)")
    fig.suptitle("所有完成的實飛：越靠左下越好（各版本依自己的評分基準計算）", x=0.012, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(logs / "summary_all_flights.png", bbox_inches="tight")
    plt.close(fig)


def fig_experiments(rows: List[Dict[str, Any]], logs: Path) -> None:
    """Question 1 while following the line: each experiment against the complete controller (same figure, view and speed)."""
    lap = [r for r in rows if r.get("program") == "merged" and r.get("finished") and r.get("speed") == "safe" and r.get(f"{r['view']}_RMSE_cm") is not None]
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in lap:
        groups.setdefault((r["figure"], r["view"]), []).append(r)
    import profiles

    label = {k: v["label"] for k, v in profiles.read(profiles.FOLDER / "experiments.yaml").items()}
    for (figure, view), q in groups.items():
        kinds = [k for k in label if any(r["experiment"] == k for r in q)]
        if len(kinds) < 2:
            continue
        plt = _pyplot()
        fig, axes = plt.subplots(1, 3, figsize=(12.6, 0.52 * len(kinds) + 1.9), sharey=True)
        for ax, key, name in zip(axes, (f"{view}_RMSE_cm", f"{view}_max_cm", "total_s"), ("循跡誤差 RMSE (cm)", "最大誤差 (cm)", "總時間 (s)")):
            for y, k in enumerate(kinds):
                v = [r[key] for r in q if r["experiment"] == k and r.get(key) is not None]
                m = float(np.mean(v))
                ax.barh(y, m, height=0.6, color=BLUE if k == "full" else "#a9c9ef")
                ax.plot(v, [y] * len(v), "o", ms=5, color=INK, mec="white", mew=1.0)
                ax.text(max(v) * 1.02, y, f" {m:.1f}" + (f"（{len(v)} 趟）" if len(v) > 1 else ""), va="center", fontsize=9, color=INK)
            ax.set_title(name)
            ax.grid(axis="y", visible=False)
            ax.set_xlim(0, 1.25 * max(r[key] for r in q if r.get(key) is not None))
        axes[0].set_yticks(range(len(kinds)), [label[k] for k in kinds])
        axes[0].invert_yaxis()
        fig.suptitle(f"對照實驗（實飛，{ {'circle': '圓形', 'square': '方形'}.get(figure, '多邊形') }、安全速度）：每次只改一個部分", x=0.012, ha="left", fontsize=13, fontweight="bold", color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(logs / f"summary_experiments_{figure}_{view}.png", bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Report figures and tables of the flights")
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    runs = [Path(r) for r in a.runs]
    if not runs and not a.summary:
        runs = sorted(p for p in LOGS.iterdir() if (p / "info.json").exists() and (p / "data.csv").exists())
        runs = runs if a.all else runs[-1:]
    for run in runs:
        try:
            make(run)
        except Exception as exc:  # noqa: BLE001
            print(f"[Report] {run.name}：{exc}")
    rows = summary()
    print(f"[Report] 總表：{LOGS / 'summary.xlsx'}（{len(rows)} 趟實飛）")


if __name__ == "__main__":
    main()
