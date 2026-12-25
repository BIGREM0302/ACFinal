"""All figures of the report, drawn from report_mode/output/results.json and the flight records.

    python report_mode/figures.py                  every figure (about 20 s)
    python report_mode/figures.py a1 bode          only these
    python report_mode/figures.py --list           names and contents

Run collect.py (and identify.py) first. The pictures are written to report_mode/output/fig/ in the size in which they are put on
a 13.33 x 7.5 inch slide, so a 14 pt label stays 14 pt. Colours: blue = measured, orange = theory or model, green = simulation.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "python"), str(HERE)]

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patheffects import withStroke  # noqa: E402

import control_theory as ct  # noqa: E402
from path_controller import AxisModel  # noqa: E402

OUT = HERE / "output"
FIG = OUT / "fig"
INK, MUTED, GRID = "#191919", "#5c6066", "#e3e3e3"
MEAS, MODEL, SIM, TRACK = "#257de0", "#f47230", "#00a583", "#c1272d"
OTHER = ["#257de0", "#f47230", "#00a583", "#6a4ce2", "#f2a600"]
RAMP = ["#8fbdf2", "#4f97ea", "#1f66bd", "#0e3d7e"]                # one quantity that grows: light to dark
nan = math.nan
W = np.geomspace(0.15, 40.0, 1500)
HALO = [withStroke(linewidth=3.5, foreground="white")]             # keeps a label readable where a line runs behind it

plt.rcParams.update({
    "font.family": ["Microsoft JhengHei", "DejaVu Sans"], "axes.unicode_minus": False, "font.size": 14, "axes.titlesize": 15, "axes.titleweight": "bold",
    "axes.labelsize": 14, "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13, "legend.frameon": False, "lines.linewidth": 2.6,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "savefig.dpi": 220, "figure.dpi": 100, "legend.handlelength": 1.8})


# ---------------------------------------------------------------- data
@lru_cache(None)
def results() -> Dict[str, Any]:
    return json.loads((OUT / "results.json").read_text(encoding="utf-8"))


@lru_cache(None)
def config() -> Dict[str, Any]:
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


@lru_cache(None)
def models() -> Dict[str, AxisModel]:
    return {k: AxisModel.from_dict(v) for k, v in results()["models"].items()}


def num(v: Any) -> float:
    return nan if v is None else float(v)


def hover(axis: str, **want: Any) -> List[Dict[str, Any]]:
    """Measured responses with these gains (exp may be a tuple); the same gains flown in two experiments are put together."""
    out = []
    for r in results()["hover"]:
        if r["axis"] == axis and all((r.get(k) in v) if isinstance(v, (tuple, list)) else (r.get(k) == v or abs(num(r.get(k)) - num(v)) < 1e-6) for k, v in want.items()):
            out.append(r)
    return out


def simulated(axis: str, exp: str, label: str, key: str) -> np.ndarray:
    return np.array([num(r[key]) for r in results()["sim"]["hover"] if (r["axis"], r["exp"], r["label"]) == (axis, exp, label)], float)


def theory(axis: str, exp: str, label: str) -> Dict[str, Any]:
    return next(r for r in results()["theory"]["tests"] if (r["axis"], r["exp"], r["label"]) == (axis, exp, label))


def mean_sd(v: Sequence[Any]) -> Tuple[float, float, int]:
    x = np.array([num(q) for q in v], float)
    x = x[np.isfinite(x)]
    return (float(x.mean()) if len(x) else nan, float(x.std(ddof=1)) if len(x) > 1 else 0.0, len(x))


def sim_laps(tag: str, key: str) -> np.ndarray:
    return np.array([num(r[key]) for r in results()["sim"]["laps"] if r["tag"] == tag and r["g_fin"]], float)


def tests(exp: str, axis: str) -> List[Dict[str, Any]]:
    return [q for q in yaml.safe_load((HERE / "hover_tests.yaml").read_text(encoding="utf-8"))[exp]["tests"] if q["axis"] == axis]


# ---------------------------------------------------------------- drawing
def save(fig: Any, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", facecolor="white")
    plt.close(fig)


def note(ax: Any, text: str, xy: Tuple[float, float], xytext: Tuple[float, float], color: str = INK, **kw: Any) -> None:
    ax.annotate(text, xy, xytext, color=color, arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.6, "shrinkA": 2, "shrinkB": 3}, **{"fontsize": 13, **kw})


def smooth(y: np.ndarray, n: int) -> np.ndarray:
    k = np.ones(n) / n
    return np.convolve(np.pad(y, (n // 2, n - 1 - n // 2), "edge"), k, "valid")


def step_panel(ax: Any, axis: str, q: Dict[str, Any], title: str, ymax: float) -> None:
    """Every measured response of one gain set over the step of the identified model."""
    size, t_end = (40.0, 5.0) if axis == "x" else (15.0, 3.0)
    rows = hover(axis, exp=("A1", "A2", "A7"), kp=q["kp"], ki=q["ki"], kd=q["kd"], pred=q.get("pred"))
    ax.axhspan(95, 105, color="#ececec", lw=0)
    ax.axhline(100, color=INK, lw=1.4, ls=(0, (4, 3)))
    for n, r in enumerate(rows):
        ax.plot(r["t"], 100 * np.array(r["y"], float), color=MEAS, lw=1.5, alpha=0.65, label="實測" if not n else None)
    tm, ym = ct.simulate_step(config(), models(), {k: config()["controller"]["predictive"][k] for k in "xz"}, axis, size, t_end, test=q)
    ax.plot(tm, 100 * ym / size, color=MODEL, lw=2.8, ls=(0, (5, 2)), label="模型")
    m = mean_sd([r["M_p_pct"] for r in rows])
    ax.set(xlim=(0, t_end), ylim=(-12, ymax), yticks=(0, 50, 100, 150) if ymax > 160 else (0, 50, 100))
    ax.set_title(title, fontsize=14, pad=22)
    ax.text(0.5, 1.03, f"超越量 實測 {m[0]:.0f} %，模型 {ct.step_specs(tm, ym, size)['M_p_pct']:.0f} %", transform=ax.transAxes, ha="center", va="bottom", fontsize=12)


def step_grid(name: str, sets: Dict[str, List[Tuple[str, Dict[str, Any]]]], ymax: float = 200.0) -> None:
    n = max(len(v) for v in sets.values())
    fig, axs = plt.subplots(2, n, figsize=(12.1, 5.1), sharey="row")
    for row, axis in zip(axs, "xz"):
        for k, ax in enumerate(row):
            if k >= len(sets[axis]):
                ax.axis("off")
                continue
            step_panel(ax, axis, sets[axis][k][1], sets[axis][k][0], ymax)
        row[0].set_ylabel(("水平 40 cm" if axis == "x" else "垂直 15 cm") + "\n位置（%）", fontsize=13)
    for ax in axs[1][: len(sets["z"])]:
        ax.set_xlabel("時間（s）", fontsize=13)
    h, l = axs[0][0].get_legend_handles_labels()
    if len(sets["z"]) < n:
        axs[1][-1].legend(h, l, loc="center", fontsize=15)
        axs[1][-1].text(0.5, 0.18, "灰帶：目標 ±5 %", ha="center", transform=axs[1][-1].transAxes, color=MUTED)
        fig.tight_layout(h_pad=1.0, w_pad=0.7)
    else:
        fig.tight_layout(h_pad=1.0, w_pad=0.7, rect=(0, 0, 1, 0.95))
        fig.legend(h, l, loc="upper right", ncol=2, fontsize=14)
    save(fig, name)


# ---------------------------------------------------------------- step responses
def fig_a1() -> None:
    """A1：只改 Kp 的步階響應，實測與模型"""
    step_grid("a1", {k: [(f"Kp = {q['kp']:.1f}", q) for q in tests("A1", k)] for k in "xz"})


def fig_a2() -> None:
    """A2：只改 Kd 的步階響應，實測與模型"""
    step_grid("a2", {k: [(f"Kd = {q['kd']:g}", q) for q in tests("A2", k)] for k in "xz"})


def fig_a7() -> None:
    """A7：四種設計方法的步階響應"""
    step_grid("a7", {k: [(q["label"].replace("Z-N", "Ziegler–Nichols"), q) for q in tests("A7", k)] for k in "xz"}, 175.0)


def fig_specs() -> None:
    """時域規格的定義，畫在一條實測的步階響應上"""
    rows = hover("x", exp=("A2",), kp=0.9, ki=0.0, kd=0.25)
    t = np.linspace(0.0, 4.9, 300)
    y = smooth(np.mean([np.interp(t, r["t"], np.array(r["y"], float)) for r in rows], 0), 9)
    y = 100 * (y - y[0]) / (1 - y[0])
    fig, ax = plt.subplots(figsize=(7.4, 4.9))
    ax.axhspan(95, 105, color="#ececec", lw=0)
    ax.axhline(100, color=INK, lw=1.4, ls=(0, (4, 3)))
    ax.plot(t, y, color=MEAS, lw=3.4)
    up = lambda f: float(np.interp(f, y[: int(np.argmax(y))], t[: int(np.argmax(y))]))
    k = int(np.argmax(y))
    t10, t90, tp, ts = up(10), up(90), t[k], t[np.flatnonzero(np.abs(y - 100) > 5)[-1]]
    for v, h in ((t10, 10), (t90, 90), (tp, y[k]), (ts, 95)):
        ax.plot([v, v], [-22 if v in (t10, t90) else -36, h], color=MUTED, lw=1.1, ls=":")
    arrow = {"arrowstyle": "<|-|>", "color": TRACK, "lw": 2.0, "shrinkA": 0, "shrinkB": 0}
    ax.annotate("", (t10, -16), (t90, -16), arrowprops=arrow)
    big = {"va": "center", "color": TRACK, "fontsize": 14, "fontweight": "bold", "bbox": {"fc": "white", "ec": "none", "pad": 1.5}}
    ax.text(t90 + 0.08, -16, "上升時間 $t_r$（10→90 %）", **big)
    ax.annotate("", (0, -34), (tp, -34), arrowprops=arrow)
    ax.text(tp + 0.08, -34, "尖峰時間 $t_p$", **big)
    ax.annotate("", (0, -52), (ts, -52), arrowprops=arrow)
    ax.text(0.5 * ts, -52, "安定時間 $t_s$（之後都在 ±5 % 內）", ha="center", **big)
    ax.plot([ts, ts], [-52, 95], color=MUTED, lw=1.1, ls=":")
    ax.annotate("", (tp, 100), (tp, y[k]), arrowprops=arrow)
    ax.text(tp + 0.1, y[k] + 5, "超越量 $M_p$", color=TRACK, fontsize=14, fontweight="bold", va="bottom", ha="center")
    ax.text(4.9, 108, "目標 ±5 %", ha="right", color=MUTED)
    ax.annotate("穩態誤差 $e_{ss}$", (4.62, y[-15]), (4.25, 62), ha="right", color=TRACK, fontsize=14, fontweight="bold", arrowprops={"arrowstyle": "-|>", "color": TRACK, "lw": 1.8})
    ax.set(xlim=(0, 4.95), ylim=(-62, 140), yticks=(0, 50, 100), xlabel="時間（s）", ylabel="位置（%）")
    fig.tight_layout()
    save(fig, "specs")


# ---------------------------------------------------------------- modelling
def fig_identification() -> None:
    """模型結構比較：沒有用來鑑別的飛行，實測與模型的速度"""
    import identify as I

    table = json.loads((OUT / "identification.json").read_text(encoding="utf-8"))["models"]
    names = [m[0] for m in I.MODELS]
    run = sorted((I.LOGS / "A7").glob("*_live"))[0]
    fl = I._load(run)
    fig = plt.figure(figsize=(12.1, 4.9))
    gs = fig.add_gridspec(1, 2, width_ratios=(1.55, 1.0), wspace=0.42)
    ax = fig.add_subplot(gs[0])
    use = fl["w"] > 0
    t = fl["t"][use] - fl["t"][use][0]
    show = [("實測", None, MEAS, "-", 3.0), (names[1], names[1], "#8a9099", (0, (1.5, 1.5)), 2.2), (names[5], names[5], MODEL, (0, (5, 2)), 2.6)]
    for label, name, color, ls, lw in show:
        m, y = I.compare(next(r for r in table if r["model"] == (name or names[5]) and r["axis"] == "x"), fl, "x")
        ax.plot(t, m if name is None else y, color=color, ls=ls, lw=lw, label={"實測": "實測", names[1]: "一階模型", names[5]: "完整模型"}[label])
    ax.set(xlim=(0, 20), xlabel="時間（s）", ylabel="水平速度（cm/s）", title="沒有用來鑑別的一趟（A7）")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.13))
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.18 * (hi - lo), hi)
    bx = fig.add_subplot(gs[1])
    y = np.arange(len(names))[::-1]
    for off, axis, color in ((0.19, "x", MEAS), (-0.19, "z", "#8fbdf2")):
        v = [next(r for r in table if r["model"] == n and r["axis"] == axis)["test_set"]["rms"] for n in names]
        bx.barh(y + off, v, 0.34, color=color, label={"x": "水平", "z": "垂直"}[axis])
        for a, b in zip(y, v):
            bx.text(b + 0.25, a + off, f"{b:.1f}", va="center", fontsize=12.5)
    bx.set(yticks=y, xlim=(0, 20), xlabel="驗證誤差 RMS（cm/s）", title="驗證誤差：沒有用來鑑別的飛行")
    bx.set_yticklabels(names, color=INK)
    bx.grid(axis="y", visible=False)
    bx.legend(loc="lower right")
    fig.subplots_adjust(left=0.065, right=0.985, top=0.91, bottom=0.145)
    save(fig, "identification")


def fig_bode() -> None:
    """A5、A6：弦波實測的 G(jω) 和鑑別的模型"""
    fig, axs = plt.subplots(2, 2, figsize=(12.1, 5.1), sharex="col", gridspec_kw={"height_ratios": (1.15, 1)})
    for c, (axis, exp, name) in enumerate((("x", "A5", "水平"), ("z", "A6", "垂直"))):
        g = ct.plant(models()[axis], W)
        a, b = axs[:, c]
        a.plot(W, 20 * np.log10(np.abs(g)), color=MODEL, label="模型（弦波實驗之前就定好）")
        b.plot(W, np.degrees(np.unwrap(np.angle(g))), color=MODEL)
        rows = [r for r in results()["hover"] if r["exp"] == exp]
        w, mag, ph = (np.array(v) for v in zip(*[(r["w"], 20 * math.log10(r["G"][0]), r["G"][1]) for r in rows]))
        want = np.degrees(np.interp(w, W, np.unwrap(np.angle(g))))
        ph = ph - 360 * np.round((ph - want) / 360)
        a.plot(w, mag, "o", color=MEAS, ms=10, mec="white", mew=1.2, label="實測（每點一種頻率）")
        b.plot(w, ph, "o", color=MEAS, ms=10, mec="white", mew=1.2)
        dm = mag - np.interp(w, W, 20 * np.log10(np.abs(g)))
        a.set_title(f"{name}：增益差 {dm.min():+.1f}～{dm.max():+.1f} dB，相位差最多 {np.abs(ph - want).max():.0f}°")
        a.set(xscale="log", xlim=(0.4, 12), ylim=(-42, 12), yticks=(-40, -20, 0))
        b.set(xscale="log", ylim=(-290, -80), yticks=(-270, -180, -90), xlabel="頻率 ω（rad/s）", xticks=(0.5, 1, 2, 5, 10))
        b.set_xticklabels(("0.5", "1", "2", "5", "10"))
        b.minorticks_off()
        b.axhline(-180, color=INK, lw=1.2, ls=(0, (4, 3)))
    axs[0][0].set_ylabel("增益（dB）")
    axs[1][0].set_ylabel("相位（°）")
    axs[0][0].legend(loc="lower left")
    fig.tight_layout(h_pad=0.6, w_pad=1.6)
    save(fig, "bode")


# ---------------------------------------------------------------- design
SPEC = {"Mp": 10.0, "tr": 2.0, "ts": 4.5, "PM": 45.0}


def branches(m: AxisModel, gains: np.ndarray, delay: Optional[float]) -> np.ndarray:
    """Poles of the P loop for growing gain, one column per branch (each pole is followed to the nearest one)."""
    from scipy.optimize import linear_sum_assignment

    out = [ct.closed_loop_poles(m, gains[0], 0, 0, delay)]
    for k in gains[1:]:
        p = ct.closed_loop_poles(m, k, 0, 0, delay)
        out.append(p[linear_sum_assignment(np.abs(out[-1][:, None] - p[None, :]))[1]])
    return np.array(out)


def fig_root_locus() -> None:
    """只用 P：根軌跡、臨界增益，以及實測響應算出的極點"""
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 5.1))
    z = -math.log(SPEC["Mp"] / 100) / math.hypot(math.pi, math.log(SPEC["Mp"] / 100))
    for ax, axis, name, lim, exps, spot in zip(axs, "xz", ("水平", "垂直"), ((-1.75, 0.65, 2.9), (-2.6, 1.0, 5.1)), (((0.3, 0.6, 0.9, 1.2)), (1.0, 2.0, 3.0)), ((-1.72, 1.4), (-2.55, 1.9))):
        m = models()[axis]
        crit = results()["theory"]["critical"][axis]
        for delay, color, lw in ((0.0, "#a9aeb5", 2.0), (None, MODEL, 3.0)):
            p = branches(m, np.linspace(0.002, 1.45, 900) * crit["with_delay"], delay)
            for n in range(p.shape[1]):
                q = np.where(p[:, n].imag > 0.01, p[:, n], nan)
                ax.plot(q.real, q.imag, color=color, lw=lw, zorder=3 if delay is None else 2)
            ax.plot([], [], color=color, lw=lw, label="根軌跡（含延遲）" if delay is None else "忽略延遲")
        ax.axvspan(0, lim[1], color="#fbe9ea", lw=0)
        ax.axvline(0, color=INK, lw=1.3)
        yy = np.linspace(0, lim[2], 60)
        x0 = -np.maximum(3.0 / SPEC["ts"], yy * z / math.sqrt(1 - z * z))
        ax.fill_betweenx(yy, lim[0], np.maximum(x0, lim[0]), where=x0 > lim[0], color="#e6f5ef", lw=0)
        ax.text(*spot, "符合規格", color="#007a5e", fontsize=14, fontweight="bold")
        for k in exps:
            r = next(q for q in results()["theory"]["tests"] if q["exp"] == "A1" and q["axis"] == axis and abs(q["kp"] - k) < 1e-6)
            ax.plot(-r["sigma"], r["wd"], "o", ms=11, mfc="white", mec=MODEL, mew=2.4, zorder=5)
            q = hover(axis, exp=("A1", "A2", "A7"), kp=k, ki=0.0, kd=0.0)
            s, w = np.mean([num(v["sigma"]) for v in q]), np.mean([num(v["wd"]) for v in q])
            if num(r["zeta"]) < 0.75:
                ax.plot(-s, w, "o", ms=11, color=MEAS, mec="white", mew=1.2, zorder=6)
                ax.plot([-s, -r["sigma"]], [w, r["wd"]], color=MUTED, lw=1.2, zorder=4)
                ax.annotate(f"{k:g}", (-s, w), {2.0: (-17, 1), 3.0: (8, 6)}.get(k, (8, -9)), textcoords="offset points", va="center", fontsize=14, color=MEAS, fontweight="bold", path_effects=HALO, zorder=8)
        ax.plot(0, crit["w"], "X", ms=14, color=TRACK, mec="white", mew=1.2, zorder=9)
        ax.text(0.37 * lim[1], crit["w"] + 0.03 * lim[2], f"臨界\n{crit['with_delay']:.2f}", color=TRACK, fontsize=14, fontweight="bold", linespacing=1.1, va="top", path_effects=HALO)
        ax.set(xlim=lim[:2], ylim=(0, lim[2]), xlabel="實部（1/s）", title=f"{name}：只調 Kp")
    axs[0].set_ylabel("虛部（rad/s）")
    axs[1].plot([], [], "o", ms=11, mfc="white", mec=MODEL, mew=2.4, label="理論極點")
    axs[1].plot([], [], "o", ms=11, color=MEAS, label="實測極點（標 Kp）")
    h, l = axs[1].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.085, 1, 1), w_pad=1.2)
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=12.5, columnspacing=1.1, handletextpad=0.5)
    save(fig, "root_locus")


def fig_margins() -> None:
    """加上 D、I 與延遲補償後，開迴路 L(jω) 的相位裕度"""
    m, g = models(), config()["controller"]["predictive"]
    gains = {k: g[k] for k in "xz"}
    pr = g["x"]
    cases = [("P：Kp 0.9", ct.pid_loop(m["x"], 0.9, 0, 0, W), W, "#8a9099", "-"), ("PID：Kp 0.9", ct.pid_loop(m["x"], 0.9, 0.15, 0.5, W), W, "#6a4ce2", "-"),
             ("PID：Kp 1.9，沒有延遲補償", ct.pid_loop(m["x"], pr["kp"], pr["ki"], pr["kd"], W), W, MODEL, (0, (3, 1.6))),
             ("PID：Kp 1.9，有延遲補償", *ct.program_loop(config(), m, gains, "x")[::-1], MODEL, "-")]
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.6, 5.1), sharex=True, gridspec_kw={"height_ratios": (1, 1.25)})
    rows = []
    for label, l, w, color, ls in cases:
        q = ct.margins(w, l)
        rows.append((label, q))
        a.plot(q["f"], q["mag"], color=color, ls=ls, label=label)
        b.plot(q["f"], q["ph"], color=color, ls=ls)
        b.plot([q["wc"]] * 2, [-180, q["pm"] - 180], color=color, lw=1.6)
        b.plot(q["wc"], q["pm"] - 180, "o", ms=10, color=color, mec="white", mew=1.2)
    off = {0: (-9, -24), 1: (8, -34), 2: (0, -36), 3: (8, 8)}
    for n, (label, q) in enumerate(rows):
        b.annotate(f"{q['pm']:.0f}°", (q["wc"], q["pm"] - 180), off[n], textcoords="offset points", fontsize=16, fontweight="bold", color=cases[n][3],
                   ha=("right", "left", "center", "left")[n], path_effects=HALO)
    a.axhline(0, color=INK, lw=1.2, ls=(0, (4, 3)))
    b.axhline(-180, color=INK, lw=1.2, ls=(0, (4, 3)))
    a.set(xscale="log", xlim=(0.4, 12), ylim=(-26, 24), yticks=(-20, 0, 20), ylabel="|L|（dB）")
    b.set(ylim=(-262, -84), yticks=(-225, -180, -135, -90), ylabel="相位（°）", xlabel="頻率 ω（rad/s）", xticks=(0.5, 1, 2, 5, 10))
    b.set_xticklabels(("0.5", "1", "2", "5", "10"))
    b.minorticks_off()
    b.text(0.41, -177, "−180°：不穩定界線", color=MUTED, fontsize=12, va="bottom")
    fig.tight_layout(h_pad=0.5, rect=(0, 0, 1, 0.88))
    fig.legend(*a.get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=13, columnspacing=1.6, labelspacing=0.3, bbox_to_anchor=(0.53, 1.0))
    save(fig, "margins")


def fig_delay() -> None:
    """延遲補償：多出來的延遲對裕度與循跡誤差的影響"""
    from dataclasses import replace

    m, g = models(), config()["controller"]["predictive"]
    gains = {k: g[k] for k in "xz"}
    extra = np.array([0, 25, 50, 75, 100, 125, 150, 175, 200, 250]) / 1000.0
    f, l0 = ct.program_loop(config(), m, gains, "x")
    pm = lambda w, l: ct.margins(w, l)["pm"]
    comp = [pm(f, l0 * np.exp(-1j * f * e)) for e in extra]
    plain = [pm(W, ct.pid_loop(replace(m["x"], delay_s=m["x"].delay_s + e), g["x"]["kp"], g["x"]["ki"], g["x"]["kd"], W)) for e in extra]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.1, 4.5))
    a.axhspan(-60, 0, color="#fbe9ea", lw=0)
    a.axhline(0, color=INK, lw=1.3)
    a.plot(1000 * extra, comp, color=MODEL)
    a.plot(1000 * extra, plain, color=MODEL, ls=(0, (3, 2)))
    a.set(xlim=(0, 250), ylim=(-45, 65), yticks=(-30, 0, 30, 60), xlabel="比模型多出來的延遲（ms）", ylabel="相位裕度（°）", title="理論：水平方向的相位裕度")
    a.text(120, comp[5] + 6, "有延遲補償", fontsize=14, fontweight="bold")
    a.text(66, plain[3] - 15, "沒有補償", fontsize=14, fontweight="bold")
    a.text(246, -42, "不穩定", color=TRACK, fontweight="bold", ha="right", va="bottom")
    x = np.array([0, 50, 100, 150, 200])
    for tag, ls, label in (("full", "-", "有延遲補償"), ("no_pred", (0, (3, 2)), "沒有補償")):
        v = [mean_sd(sim_laps(f"delay/{k}/{tag}", "g_rmse")) for k in x]
        y, s = np.array([q[0] for q in v]), np.array([q[1] for q in v])
        b.fill_between(x, y - s, y + s, color=SIM, alpha=0.13, lw=0)
        b.plot(x, y, color=SIM, ls=ls, marker="o", ms=9, mec="white", mew=1.2)
        for q, w in ((0, y[0]), (4, y[4])):
            b.annotate(f"{w:.1f}", (x[q], w), (0, -20 if (tag, q) == ("full", 0) else 10), textcoords="offset points", ha="center", fontsize=13)
        b.annotate(label, (x[3], y[3]), (8, -20) if tag == "full" else (-10, 12), textcoords="offset points", ha="left" if tag == "full" else "right", fontsize=14, fontweight="bold")
    b.set(xlim=(-8, 212), ylim=(0, 12.5), xticks=x, xlabel="比模型多出來的延遲（ms）", ylabel="一圈的 RMSE（cm）", title="模擬：方形快速，每點 24 趟")
    fig.tight_layout(w_pad=2.5)
    save(fig, "delay")


def fig_kd_poles() -> None:
    """A2：Kd 愈大，實數極點愈靠近，二階公式就不能用"""
    m = models()["x"]
    kd = np.linspace(0, 0.9, 60)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.1, 4.5), gridspec_kw={"width_ratios": (1.15, 1)})
    pair, real, form, mod = [], [], [], []
    for k in kd:
        p = ct.closed_loop_poles(m, 0.9, 0, k)
        p = p[np.abs(p) < 25]
        o = p[p.imag > 0.3]
        d = o[np.argmax(o.real)]
        z = -d.real / abs(d)
        pair.append(-d.real)
        real.append(-max((q.real for q in p if abs(q.imag) <= 0.3), default=nan))
        form.append(100 * math.exp(-math.pi * z / math.sqrt(1 - z * z)))
        t, y = ct.simulate_step(config(), models(), {k_: config()["controller"]["predictive"][k_] for k_ in "xz"}, "x", 40.0, 5.0, test={"kp": 0.9, "ki": 0.0, "kd": float(k)})
        mod.append(ct.step_specs(t, y, 40.0)["M_p_pct"])
    a.plot(kd, form, color="#8a9099", ls=(0, (1.6, 1.4)), label="二階公式（只看主極點）")
    a.plot(kd, smooth(np.array(mod), 5), color=MODEL, label="完整模型")
    for q in tests("A2", "x"):
        v = mean_sd([r_["M_p_pct"] for r_ in hover("x", exp=("A1", "A2", "A7"), kp=0.9, ki=0.0, kd=q["kd"], pred=None)])
        a.errorbar(q["kd"], v[0], v[1], fmt="o", ms=11, color=MEAS, mec="white", mew=1.2, elinewidth=2, capsize=4, label="實測（平均 ± 標準差）" if q["kd"] == 0 else None, zorder=5)
    a.set(xlim=(-0.03, 0.9), ylim=(-3, 68), xlabel="Kd（水平，Kp = 0.9）", ylabel="超越量（%）", title="公式在 Kd ≥ 0.5 時完全失準")
    a.legend(loc="upper right")
    ratio = np.array(real) / np.array(pair)
    b.axhspan(0, 4, color="#fbe9ea", lw=0)
    b.axhline(4, color=TRACK, lw=1.8, ls=(0, (5, 3)))
    b.plot(kd, np.clip(ratio, 0, 30), color=MODEL)
    b.set(xlim=(-0.03, 0.9), ylim=(0, 14), xlabel="Kd（水平，Kp = 0.9）", ylabel="實數極點 ÷ 主極點（實部）", title="原因：實數極點不再「快 4 倍以上」")
    b.text(0.88, 4.35, "4 倍：課本的主極點條件", ha="right", color=TRACK, fontsize=13.5, fontweight="bold")
    for k in (0.25, 0.5, 0.8):
        v = float(np.interp(k, kd, ratio))
        b.plot(k, v, "o", ms=11, mfc="white", mec=MODEL, mew=2.4)
        b.annotate(f"{v:.1f} 倍", (k, v), (0, 12 if k > 0.3 else 13), textcoords="offset points", ha="center" if k > 0.3 else "left", fontsize=14, fontweight="bold", path_effects=HALO)
    fig.tight_layout(w_pad=2.2)
    save(fig, "kd_poles")


def fig_a3() -> None:
    """A3：加入固定擾動，比較沒有積分與兩種 Ki"""
    fig, axs = plt.subplots(1, 2, figsize=(12.1, 4.6))
    for ax, axis, name in zip(axs, "xz", ("水平：擾動 12 cm/s", "垂直：擾動 10 cm/s")):
        rows = [r for r in results()["hover"] if r["exp"] == "A3" and r["axis"] == axis]
        on = tests("A3", axis)[0]["on_s"]
        ax.axvspan(1, 1 + on, color="#eef1f4", lw=0)
        ax.axhline(0, color=INK, lw=1.4, ls=(0, (4, 3)))
        ends = []
        for r, color in zip(rows, ("#8a9099", "#6fa8f0", "#0e3d7e")):
            t, e = np.array(r["t"], float), -np.array([num(v) for v in r["e"]])
            e = np.interp(t, t[np.isfinite(e)], e[np.isfinite(e)])
            e -= e[t < 1].mean()
            ax.plot(t, smooth(e, 11), color=color, label=f"Ki = {num(r['ki']):g}")
            ends.append((float(-num(r["steady"])), color))
        lo, hi = ax.get_ylim()
        ax.set(xlim=(0, t[-1]), ylim=(lo, hi + 0.42 * (hi - lo)), xlabel="時間（s）", title=name)
        ax.text(1 + on / 2, ax.get_ylim()[1] * 0.985, "擾動作用中", ha="center", va="top", color=MUTED)
        ax.legend(loc="upper right", title="穩態誤差：" + "、".join(f"{abs(v):.1f}" for v, _ in ends) + " cm", title_fontsize=13, alignment="right")
    axs[0].set_ylabel("被推離目標的距離（cm）")
    fig.tight_layout(w_pad=2.0)
    save(fig, "a3")


def fig_a4() -> None:
    """A4：等速斜坡，PD、PID、PD + 前饋的落後量"""
    fig, axs = plt.subplots(2, 3, figsize=(12.1, 5.1), sharey="row")
    for row, axis in zip(axs, "xz"):
        for ax, q in zip(row, tests("A4", axis)):
            r = next(v for v in results()["hover"] if v["exp"] == "A4" and v["axis"] == axis and v["label"] == q["label"])
            t, y, ref = (np.array([num(v) for v in r[k]]) for k in ("t", "y", "r"))
            ax.plot(t, ref, color=INK, lw=2.0, ls=(0, (4, 2.4)), label="目標")
            ax.plot(t, y, color=MEAS, label="實測")
            ax.set_title({"PD": "PD", "PID": "PID（加積分）"}.get(q["label"], "PD ＋ 前饋"), pad=22, fontsize=14)
            want = theory(axis, "A4", q["label"])["lag"]
            ax.text(0.5, 1.03, f"落後 實測 {abs(num(r['lag'])):.1f} cm，理論 {want:.1f} cm", transform=ax.transAxes, ha="center", va="bottom", fontsize=12.5)
            ax.set_xlim(0, t[-1])
        row[0].set_ylabel(f"{'水平' if axis == 'x' else '垂直'}位置（cm）")
    for ax in axs[1]:
        ax.set_xlabel("時間（s）")
    axs[0][0].legend(loc="upper right", fontsize=12.5, labelspacing=0.25)
    fig.tight_layout(h_pad=0.9, w_pad=1.0)
    save(fig, "a4")


@lru_cache(None)
def gain_scan(axis: str = "x") -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Specs of the model for a grid of Kp and Kd (Ki = 0)."""
    top = (2.0, 1.2, 40.0, 8.0) if axis == "x" else (7.0, 2.0, 15.0, 5.0)
    kp, kd = np.linspace(0.05 * top[0], top[0], 40), np.linspace(0, top[1], 31)
    g = {k: config()["controller"]["predictive"][k] for k in "xz"}
    out = {k: np.full((len(kd), len(kp)), nan) for k in ("Mp", "tr", "ts", "PM", "GM")}
    m = models()[axis]
    for i, d in enumerate(kd):
        for j, p in enumerate(kp):
            q = ct.margins(W, ct.pid_loop(m, p, 0, d, W))
            out["PM"][i, j], out["GM"][i, j] = q["pm"], q["gm"]
            if ct.closed_loop_poles(m, p, 0, d).real.max() >= 0:
                continue
            t, y = ct.simulate_step(config(), models(), g, axis, top[2], top[3], test={"kp": float(p), "ki": 0.0, "kd": float(d)})
            s = ct.step_specs(t, y, top[2])
            out["Mp"][i, j], out["tr"][i, j], out["ts"][i, j] = s["M_p_pct"], s["t_r_s"], s["t_s_s"]
    return kp, kd, out


def fig_gain_map() -> None:
    """增益掃描：Kp、Kd 與超越量的關係，標出實飛點和合理範圍"""
    from matplotlib.colors import LinearSegmentedColormap

    kp, kd, z = gain_scan("x")
    cmap = LinearSegmentedColormap.from_list("seq", ["#f3f8fe", "#8fbdf2", "#257de0", "#0e3d7e"])
    unstable = ~np.isfinite(z["Mp"])
    mp = np.where(unstable, 100.0, z["Mp"])
    fig = plt.figure(figsize=(12.1, 5.2))
    ax = fig.add_axes((0.065, 0.135, 0.47, 0.775))
    ax.contourf(kp, kd, mp, levels=[0, 5, 10, 20, 30, 40, 50, 60, 80, 200], colors=[cmap(v) for v in (0.0, 0.08, 0.2, 0.34, 0.47, 0.6, 0.73, 0.86, 1.0)])
    lines = ax.contour(kp, kd, mp, levels=[10, 30, 50], colors="white", linewidths=1.2)
    ax.clabel(lines, fmt="%d %%", fontsize=12)
    far = lambda v, lim: (lim - np.where(np.isfinite(v), v, 9e9)) / lim
    room = np.min([far(z["Mp"], SPEC["Mp"]), far(z["tr"], SPEC["tr"]), far(z["ts"], SPEC["ts"]), z["PM"] / SPEC["PM"] - 1, z["GM"] / 6 - 1], 0)
    ax.contour(kp, kd, np.clip(np.nan_to_num(room, nan=-1.0), -0.12, 0.12), levels=[0], colors=TRACK, linewidths=3)
    ax.annotate("合理範圍", (0.62, 0.40), (0.13, 0.67), color=TRACK, fontsize=16, fontweight="bold", path_effects=HALO, arrowprops={"arrowstyle": "-|>", "color": TRACK, "lw": 2})
    flown = [(q["kp"], q["kd"]) for q in tests("A1", "x") + tests("A2", "x")[1:]] + [(0.66, 0.0)]
    seen = [(p, d, mean_sd([r["M_p_pct"] for r in hover("x", exp=("A1", "A2", "A7"), kp=p, ki=0.0, kd=d, pred=None)])[0]) for p, d in flown]
    for p, d, v in seen:
        ax.plot(p, d, "o", ms=12, color="#ffb000", mec=INK, mew=1.4, clip_on=False, zorder=6)
        ax.annotate(f"{v:.0f}", (p, d), ({0.6: -8, 0.66: 10}.get(p, 0), 11), textcoords="offset points", ha="center", fontsize=14, fontweight="bold", path_effects=HALO, zorder=7)
    ax.set(xlabel="Kp（RC/cm）", ylabel="Kd（RC·s/cm）", title="超越量（%）：底色 = 模型，黃點 = 實測", xlim=(kp[0], 2.0), ylim=(0, 1.2))
    ax.grid(False)
    j, i = np.meshgrid(kp, kd)
    bx = fig.add_axes((0.565, 0.0, 0.41, 1.02), projection="3d", computed_zorder=False)
    bx.plot_surface(j, i, np.where(unstable, nan, z["Mp"]), cmap=cmap, vmin=0, vmax=75, lw=0.3, edgecolor="#ffffff66", rstride=1, cstride=1, alpha=0.9)
    for p, d, v in seen:
        base = float(z["Mp"][np.argmin(np.abs(kd - d)), np.argmin(np.abs(kp - p))])
        bx.plot([p, p], [d, d], [base, v], color=INK, lw=1.6, zorder=9)
        bx.scatter([p], [d], [v], s=85, color="#ffb000", edgecolor=INK, linewidth=1.3, depthshade=False, zorder=10)
    bx.view_init(24, -58)
    bx.set_box_aspect((1.25, 1, 0.85), zoom=0.95)
    bx.set_xlabel("Kp", labelpad=2)
    bx.set_ylabel("Kd", labelpad=2)
    bx.set_title("超越量（%）", y=0.93)
    bx.set(xticks=(0.5, 1, 1.5, 2), yticks=(0, 0.4, 0.8, 1.2), zticks=(0, 25, 50, 75), zlim=(0, 82))
    bx.tick_params(labelsize=12, pad=0)
    save(fig, "gain_map")


def fig_trends() -> None:
    """Q1：Kp、Kd、Ki 對暫態與穩態的影響（水平方向）"""
    g = {k: config()["controller"]["predictive"][k] for k in "xz"}
    fig, axs = plt.subplots(2, 3, figsize=(12.1, 5.2))

    def model(vals: np.ndarray, make: Callable[[float], Dict[str, float]], key: str) -> List[float]:
        out = []
        for v in vals:
            t, y = ct.simulate_step(config(), models(), g, "x", 40.0, 12.0 if key == "t_s_s" else 5.0, test=make(float(v)))
            out.append(ct.step_specs(t, y, 40.0)[key])
        return out

    def dots(ax: Any, points: List[Tuple[float, List[Dict[str, Any]]]], key: str) -> None:
        for v, rows in points:
            m = mean_sd([r[key] for r in rows])
            ax.errorbar(v, m[0], m[1], fmt="o", ms=11, color=MEAS, mec="white", mew=1.2, elinewidth=2, capsize=4, zorder=5)

    every = ("A1", "A2", "A7")
    kps = [(q["kp"], hover("x", exp=every, kp=q["kp"], ki=0.0, kd=0.0, pred=None)) for q in tests("A1", "x")] + [(0.66, hover("x", exp=every, kp=0.66, ki=0.0, kd=0.0, pred=None))]
    kds = [(q["kd"], hover("x", exp=every, kp=0.9, ki=0.0, kd=q["kd"], pred=None)) for q in tests("A2", "x")]
    a, b = np.linspace(0.25, 1.25, 26), np.linspace(0, 0.85, 26)
    for ax, x, make, key, pts in ((axs[0][0], a, lambda v: {"kp": v, "ki": 0.0, "kd": 0.0}, "M_p_pct", kps), (axs[1][0], a, lambda v: {"kp": v, "ki": 0.0, "kd": 0.0}, "t_r_s", kps),
                                  (axs[0][1], b, lambda v: {"kp": 0.9, "ki": 0.0, "kd": v}, "M_p_pct", kds), (axs[1][1], b, lambda v: {"kp": 0.9, "ki": 0.0, "kd": v}, "t_r_s", kds)):
        ax.plot(x, smooth(np.array(model(x, make, key)), 3), color=MODEL)
        dots(ax, pts, key)
    m = models()["x"]
    ki = np.linspace(0, 0.65, 27)
    rows = [r for r in results()["hover"] if r["exp"] == "A3" and r["axis"] == "x"]
    late = []
    for k in ki:                                           # 6 s of constant push: how much is left at the end
        p, v, u, z, dt = 0.0, 0.0, 0.0, 0.0, 0.005
        n = int((m.delay_s + 0.5 / 30) / dt)
        buf, acc = [0.0] * n, 0.0
        end = []
        for _ in range(int(6 / dt)):
            z += -p * dt
            w = m.gain * (0.9 * -p + k * z - 0.5 * v)
            buf.append(w)
            acc += (m.wn**2 * (buf.pop(0) - u) - 2 * m.zeta * m.wn * acc) * dt
            u += acc * dt
            v = u + 12.0
            p += v * dt
            end.append(p)
        late.append(abs(float(np.mean(end[-int(2 / dt):]))))         # like the measurement: mean of the last 2 s
    axs[0][2].plot(ki, late, color=MODEL)
    axs[0][2].plot([num(r["ki"]) for r in rows], [abs(num(r["steady"])) for r in rows], "o", ms=11, color=MEAS, mec="white", mew=1.2)
    x7 = [(num(r["ki"]), r) for r in results()["hover"] if r["axis"] == "x" and r["exp"] in ("A2", "A7") and abs(num(r["kp"]) - 0.9) < 0.12 and num(r["kd"]) in (0.5, 0.32)]
    groups: Dict[float, List[Dict[str, Any]]] = {}
    for k, r in x7:
        groups.setdefault(k, []).append(r)
    k2 = np.linspace(0, 0.65, 14)
    axs[1][2].plot(k2, smooth(np.array(model(k2, lambda v: {"kp": 0.9, "ki": v, "kd": 0.5}, "M_p_pct")), 3), color=MODEL)
    dots(axs[1][2], [(k, v) for k, v in groups.items() if k in (0.0, 0.15)], "M_p_pct")
    axs[0][0].set(title="Kp 變大", ylabel="超越量（%）", ylim=(-4, 95))
    axs[1][0].set(xlabel="Kp（只用 P）", ylabel="上升時間（s）", ylim=(0, 2.9))
    axs[0][1].set(title="Kd 變大", ylabel="超越量（%）", ylim=(-4, 95))
    axs[1][1].set(xlabel="Kd（Kp = 0.9）", ylabel="上升時間（s）", ylim=(0, 2.9))
    axs[0][2].set(title="Ki 變大", ylabel="擾動下的誤差（cm）", ylim=(0, 9))
    axs[1][2].set(xlabel="Ki（Kp = 0.9，Kd = 0.5）", ylabel="超越量（%）", ylim=(-4, 95))
    axs[0][0].plot([], [], "o", ms=11, color=MEAS, label="實測")
    axs[0][0].plot([], [], color=MODEL, label="模型")
    axs[0][0].legend(loc="upper left")
    fig.tight_layout(h_pad=0.8, w_pad=1.6)
    save(fig, "trends")


# ---------------------------------------------------------------- laps
def laps(**want: Any) -> List[Dict[str, Any]]:
    return [r for r in results()["laps"] if all((r[k] in v) if isinstance(v, tuple) else r[k] == v for k, v in want.items())]


def folder(r: Dict[str, Any]) -> Path:
    return (HERE / "logs" / r["exp"] if r["exp"] else ROOT / "logs") / r["run"]


def lap_figure(name: str, figure: str, speed: Tuple[str, ...]) -> None:
    from flight_report import Flight

    rows = sorted(laps(figure=figure, speed=speed, view="board", experiment="full", finished=True, drone="drone1"), key=lambda r: r["rmse"])
    f = Flight(folder(rows[0]))
    line = np.vstack([f.line, f.line[:1]])
    fig = plt.figure(figsize=(12.1, 5.15))
    ax = fig.add_axes((0.055, 0.12, 0.40, 0.80))
    scale = 0.80 * 5.15 * 72 / 214.0                                    # points per cm: the red track is 20 cm wide
    ring = np.vstack([f.line, f.line[:4]])
    ax.plot(ring[:, 0], -ring[:, 1], color="#efb0b3", lw=20 * scale, solid_joinstyle="round", solid_capstyle="butt", zorder=1)
    ax.plot(line[:, 0], -line[:, 1], color="white", lw=4.5, zorder=2, solid_joinstyle="miter")
    ax.plot(line[:, 0], -line[:, 1], color=INK, lw=1.6, ls=(0, (4, 3)), zorder=3, label="理想白線")
    for n, r in enumerate(rows[1:]):
        g = Flight(folder(r))
        ax.plot(g.p["board"][g.track, 0], -g.p["board"][g.track, 1], color="#8fbdf2", lw=1.5, zorder=4, label="其他趟" if not n else None)
    ax.plot(f.p["board"][f.track, 0], -f.p["board"][f.track, 1], color=MEAS, lw=2.8, zorder=5, label="最好的一趟")
    ax.set(xlim=(-107, 107), ylim=(26, 240), xlabel="水平位置（cm）", ylabel="高度（cm）", title=f"實際軌跡（{len(rows)} 趟）", xticks=(-100, -50, 0, 50, 100), yticks=(50, 100, 150, 200))
    ax.set_aspect("equal")
    ax.legend(loc="center", fontsize=13.5)
    tr = f.track
    t = f.t[tr] - f.t[tr][0]
    late = lambda k: np.interp(f.t[tr], (f.t + f.models[k].delay_s)[np.isfinite(f[f"{k}_ref"])], f[f"{k}_ref"][np.isfinite(f[f"{k}_ref"])])
    b = fig.add_axes((0.55, 0.50, 0.435, 0.42))
    b.plot(t, late("x"), color=INK, lw=1.8, ls=(0, (4, 2.4)), label="目標")
    b.plot(t, -late("z"), color=INK, lw=1.8, ls=(0, (4, 2.4)))
    b.plot(t, f.p["board"][tr, 0], color=MEAS, label="水平位置")
    b.plot(t, -f.p["board"][tr, 1], color="#00a583", label="高度")
    b.set(ylabel="位置（cm）", xlim=(0, t[-1]), title="最好的一趟：位置與目標", yticks=(-100, 0, 100, 200), ylim=(-105, 305))
    b.tick_params(labelbottom=False)
    b.legend(ncol=3, loc="upper center", fontsize=13)
    c = fig.add_axes((0.55, 0.12, 0.435, 0.30))
    e = f.e["board"][tr]
    c.axhspan(-2, 2, color="#e6f5ef", lw=0)
    c.axhline(0, color=INK, lw=1.2)
    c.plot(t, e, color=MEAS, lw=2.2)
    c.set(xlabel="開始循跡後的時間（s）", ylabel="離白線（cm）", xlim=(0, t[-1]), ylim=(-11, 11), yticks=(-10, -5, 0, 5, 10))
    c.text(0.985, 0.95, f"RMSE {rows[0]['rmse']:.2f} cm，{rows[0]['time']:.1f} 秒", transform=c.transAxes, ha="right", va="top", fontsize=15, fontweight="bold", path_effects=HALO)
    c.text(0.985, 0.04, "綠帶：±2 cm（滿分）", transform=c.transAxes, ha="right", va="bottom", fontsize=12.5, color="#007a5e", path_effects=HALO)
    save(fig, name)


def fig_circle() -> None:
    """圓形：實際軌跡與白線、位置對時間、誤差"""
    lap_figure("circle", "circle", ("fast", "ultra"))


def fig_square() -> None:
    """方形：實際軌跡與白線、位置對時間、誤差"""
    lap_figure("square", "square", ("fast",))


CASES = [("B0", "完整版"), ("B1", "拿掉前饋"), ("B2", "拿掉延遲補償"), ("B3", "Kp 減半"), ("B4", "拿掉 Kd"), ("B5", "拿掉 Ki"), ("B6", "Kp 1.4 倍")]


def fig_ablation() -> None:
    """B0～B6：拿掉一個元件，一圈的 RMSE、時間和落後"""
    fig, axs = plt.subplots(1, 3, figsize=(12.1, 4.9), sharey=True, gridspec_kw={"width_ratios": (1.15, 1.15, 1)})
    y = {k: len(CASES) - 1 - n for n, (k, _) in enumerate(CASES)}
    for ax, key, sim, title in zip(axs, ("rmse", "time", "lag"), ("g_rmse", "g_time", ""), ("誤差 RMSE（cm）", "一圈時間（s）", "落後目標點（cm）")):
        for k, _ in CASES:
            v = [num(r[key]) for r in laps(exp=k, finished=True)]
            up = 0.13 if sim else 0.0
            ax.plot(v, [y[k] + up] * len(v), "o", ms=12, color=MEAS, mec="white", mew=1.2, zorder=5)
            if sim:
                m = mean_sd(sim_laps(f"lap/{k}", sim))
                ax.plot([m[0] - m[1], m[0] + m[1]], [y[k] - 0.2] * 2, color=SIM, lw=2.4, zorder=3)
                ax.plot(m[0], y[k] - 0.2, "D", ms=9, color=SIM, mec="white", mew=1.2, zorder=4)
        base = mean_sd([r[key] for r in laps(exp="B0", finished=True)])[0]
        ax.axvline(base, color=INK, lw=1.3, ls=(0, (4, 3)), zorder=1)
        ax.set_title(title)
        ax.set_ylim(-0.6, len(CASES) - 0.4)
        ax.set_yticks(list(y.values()))
        ax.set_yticklabels([n for _, n in CASES], fontsize=14.5, color=INK)
        ax.tick_params(axis="y", length=0)
    axs[0].set_xlim(0, 5)
    axs[1].set(xlim=(14, 28), xticks=(15, 20, 25))
    axs[2].set_xlim(0, 5.4)
    axs[0].plot([], [], "o", ms=12, color=MEAS, label="實飛（每點一趟）")
    axs[0].plot([], [], "D", ms=9, color=SIM, label="模擬 48 趟（平均 ± 標準差）")
    axs[0].plot([], [], color=INK, lw=1.3, ls=(0, (4, 3)), label="完整版的實飛平均")
    fig.tight_layout(rect=(0, 0.075, 1, 1), w_pad=1.6)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=13.5)
    save(fig, "ablation")


def fig_speed() -> None:
    """速度與精確度的取捨，加上等分數線"""
    from score import lap_grade

    fig, ax = plt.subplots(figsize=(7.9, 5.2))
    t, e = np.linspace(6, 30, 241), np.linspace(1, 6.2, 209)
    ax.contour(t, e, np.array([[lap_grade(b, a)["grade"] for a in t] for b in e]), levels=[94, 95, 96, 97, 98, 99], colors="#c3c8ce", linewidths=1.4)
    for g in range(94, 99):                                     # where the line of this grade crosses 25.5 s
        ax.text(25.5, 15 - 13 * ((g - 75) * 4 - 30 * (60 - 25.5) / 45) / 70, f"{g} 分", color=MUTED, fontsize=13, ha="center", va="center", bbox={"fc": "white", "ec": "none", "pad": 2})
    ax.fill_between([6, 15], 1, 2, color="#e6f5ef", lw=0)
    ax.text(6.3, 1.12, "100 分", color="#007a5e", fontsize=15, fontweight="bold")
    for fig_, mark, name in (("circle", "o", "圓形"), ("square", "s", "方形")):
        m = [(mean_sd(sim_laps(f"speed/{fig_}/{s}", "g_time"))[0], mean_sd(sim_laps(f"speed/{fig_}/{s}", "g_rmse"))[0]) for s in ("conservative", "safe", "fast", "ultra")]
        ax.plot(*zip(*m), color=SIM, lw=2.4, marker=mark, ms=9, mec="white", mew=1.2, label=f"{name}：模擬四種速度")
        for drone, face in (("drone1", MEAS), ("drone2", "white")):
            q = laps(figure=fig_, speed=("safe", "fast", "ultra"), view="board", experiment="full", finished=True, drone=drone)
            ax.plot([r["time"] for r in q], [r["rmse"] for r in q], mark, ms=10, color=face, mec=MEAS if face == "white" else "white", mew=2 if face == "white" else 1.2, zorder=5,
                    label=f"{name}：實飛{'一' if drone == 'drone1' else '二'}號機")
    ax.set(xlim=(6, 28), ylim=(1, 6.2), xlabel="一圈時間（s）", ylabel="RMSE（cm）")
    ax.grid(False)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    h, l = ax.get_legend_handles_labels()
    order = [l.index(f"{a}：{b}") for b in ("實飛一號機", "實飛二號機", "模擬四種速度") for a in ("圓形", "方形")]
    fig.legend([h[k] for k in order], [l[k] for k in order], loc="lower center", ncol=3, fontsize=13, columnspacing=1.4)
    save(fig, "speed")


def fig_robust() -> None:
    """強健性：馬達推力改變時的一圈（模擬）"""
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.9))
    x = np.array([0.6, 0.8, 1.0, 1.25, 1.5])
    for ax, key, label, lim in zip(axs, ("g_rmse", "g_time"), ("RMSE（cm）", "一圈時間（s）"), ((0, 5), (0, 22))):
        v = [mean_sd(sim_laps(f"gain/{k}", key)) for k in x]
        y, s = np.array([q[0] for q in v]), np.array([q[1] for q in v])
        ax.fill_between(100 * x - 100, y - s, y + s, color=SIM, alpha=0.15, lw=0)
        ax.plot(100 * x - 100, y, color=SIM, marker="o", ms=10, mec="white", mew=1.2)
        for a, b in zip(100 * x - 100, y):
            ax.annotate(f"{b:.1f}", (a, b), (0, 11), textcoords="offset points", ha="center", fontsize=13)
        ax.set(ylim=lim, xlabel="推力比模型多（%）", title=label, xlim=(-47, 57), xticks=(-40, -20, 0, 25, 50))
    fig.tight_layout(w_pad=1.8)
    save(fig, "robust")


# ---------------------------------------------------------------- third course
def fig_third_path() -> None:
    """第三關：路線、實際軌跡和經過的時間"""
    import score

    def path(r: Dict[str, Any]) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
        c = score.race_track(ROOT / "classmate" / "logs" / r["run"])
        ok = np.isfinite(c["real"]).all(1) & (c["t"] > 0.3) & (c["t"] <= num(r["to_c"]) + 0.2)
        return c, c["t"][ok], np.column_stack([smooth(c["real"][ok, k], 5) for k in (0, 1)])

    rows = sorted([r for r in results()["races"] if r["version"] == "L67" and r["to_c"]], key=lambda r: r["clock"])
    best = rows[0]
    c, t, p = path(best)
    fig, ax = plt.subplots(figsize=(6.4, 5.3))
    scale = 72 * 0.80 * 5.3 / 262.0
    ax.plot(*c["red"].T, color="#efb0b3", lw=20 * scale, solid_joinstyle="miter", solid_capstyle="butt", zorder=1)
    ax.plot(*c["red"].T, color="white", lw=3, zorder=2)
    for q, name in ((c["B"], "B"), (c["C"], "C")):
        ax.add_patch(plt.Rectangle(q - 10, 20, 20, color="#1b4fd1", zorder=2))
        ax.text(q[0] + (0 if name == "B" else 14), q[1] + (18 if name == "B" else -3), name, fontsize=18, fontweight="bold", color="#1b4fd1", ha="center" if name == "B" else "left", va="center", path_effects=HALO, zorder=9)
    lo, hi = c["black"]
    ax.add_patch(plt.Rectangle(lo, *(hi - lo), color="#2b2f36", zorder=2))
    ax.text((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, "障礙物", color="white", ha="center", va="center", fontsize=13, zorder=3)
    for r in rows[1:]:
        _, _, q = path(r)
        ax.plot(q[:, 0], q[:, 1], color="#8fbdf2", lw=1.2, zorder=4)
    ax.plot(p[:, 0], p[:, 1], color=MEAS, lw=3.0, zorder=6)
    for s in (4, 6, 8, 10, 12):
        if s < t[-1]:
            q = p[np.argmin(np.abs(t - s))]
            ax.plot(*q, "o", ms=8, color="white", mec=MEAS, mew=2, zorder=7)
            ax.annotate(f"{s} s", q, (2, -19) if s == 10 else (8, 5), textcoords="offset points", fontsize=13, path_effects=HALO, zorder=8)
    lim = np.vstack([c["red"], c["C"][None], p])
    ax.set(xlabel="水平位置（cm）", ylabel="高度（cm）", xlim=(lim[:, 0].min() - 22, lim[:, 0].max() + 26), ylim=(0, 268), title=f"L67 最快的一趟（{best['clock']:.1f} 秒）與其他 {len(rows) - 1} 趟")
    ax.set_aspect("equal")
    ax.grid(False)
    fig.tight_layout()
    save(fig, "third_path")


VERSIONS = [(("L63", "L65"), "L63、L65"), (("L66",), "L66"), (("L67",), "L67"), (("L68",), "L68")]


def fig_third_versions() -> None:
    """第三關每一版的計分秒數與停上平台的比例"""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.1, 4.6), gridspec_kw={"width_ratios": (1.7, 1)})
    rng = np.random.default_rng(3)
    for n, (codes, _) in enumerate(VERSIONS):
        q = [r for r in results()["races"] if r["version"] in codes]
        for off, d, color in ((-0.17, "1", MEAS), (0.17, "2", "#6a4ce2")):
            v = [r for r in q if r["drone"] == d and r["clock"] is not None]
            x = n + off + rng.uniform(-0.075, 0.075, len(v))
            for a, r in zip(x, v):
                ax.plot(a, r["clock"], "o", ms=10, color=color if r["platform"] else "white", mec=color, mew=2.0, zorder=5)
            if v:
                m = float(np.median([r["clock"] for r in v]))
                ax.plot([n + off - 0.14, n + off + 0.14], [m, m], color=INK, lw=2.6, zorder=6)
                ax.text(n + off, 9.4, f"{m:.1f}", ha="center", fontsize=13.5, fontweight="bold", color=color)
        for off, d, color in ((-0.19, "1", MEAS), (0.19, "2", "#6a4ce2")):
            v = [r for r in q if r["drone"] == d]
            ok = sum(bool(r["platform"]) for r in v)
            bx.bar(n + off, 100 * ok / max(1, len(v)), 0.34, color=color)
            bx.text(n + off, 100 * ok / max(1, len(v)) + 2, f"{ok}/{len(v)}", ha="center", fontsize=13)
    for color, label in ((MEAS, "一號機"), ("#6a4ce2", "二號機")):
        ax.plot([], [], "o", ms=10, color=color, label=label)
    ax.plot([], [], "o", ms=10, color="white", mec=MUTED, mew=2, label="空心：沒停在平台")
    ax.plot([], [], color=INK, lw=2.6, label="中位數（下方數字）")
    ax.legend(ncol=4, loc="upper center", fontsize=12.5, columnspacing=1.0, handletextpad=0.4)
    ax.set(xticks=range(4), ylim=(8.2, 28.5), yticks=(10, 15, 20, 25), ylabel="計分秒數（愈少愈好）", title="每一趟的成績")
    if sum(bool(r["windows_open"]) for r in results()["races"]):
        ax.text(3, 25.2, "8 趟中有 6 趟開窗", ha="center", fontsize=12.5, color=MUTED)
    bx.set(xticks=range(4), ylim=(0, 116), ylabel="停在平台上（%）", title="停上平台的趟數", yticks=(0, 25, 50, 75, 100))
    for a in (ax, bx):
        a.set_xticklabels([v[1] for v in VERSIONS], color=INK, fontsize=14)
        a.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=2.0)
    save(fig, "third_versions")


def fig_distance() -> None:
    """離板距離：側拍影片的真值和程式的估計（L67 與 L68）"""
    side = {p.stem: list(csv.DictReader(p.open(encoding="utf-8"))) for p in sorted((HERE / "side_truth").glob("*.csv"))}
    err = lambda k: np.array([float(r["estimated_cm"]) - float(r["true_cm"]) for r in side[k]])
    fig, axs = plt.subplots(1, 2, figsize=(12.1, 4.5), sharey=True)
    for ax, k, code, keys in ((axs[0], "204822", "L67", [v for v in side if "204000" <= v < "205000"]), (axs[1], "212508", "L68", [v for v in side if v >= "212000"])):
        t, a, b = (np.array([float(r[c]) for r in side[k]]) for c in ("time_s", "true_cm", "estimated_cm"))
        ax.plot(t, smooth(a, 7), color=MEAS, label="真值（側拍影片）")
        ax.plot(t, smooth(b, 7), color="#f2a600", ls=(0, (5, 2)), label="程式的估計")
        e = np.concatenate([err(v) for v in keys])
        ax.set(xlabel="時間（s）", title=f"{code}：{len(keys)} 趟平均差 {e.mean():+.0f} cm", xlim=(t[0], t[-1]))
        ax.axhline(65, color=INK, lw=1.2, ls=(0, (4, 3)))
    axs[0].set(ylabel="離板距離（cm）", ylim=(20, 150))
    axs[1].text(axs[1].get_xlim()[1] * 0.99, 59, "目標 65 cm", ha="right", va="top", color=INK, fontsize=13.5, path_effects=HALO)
    axs[0].legend(loc="upper left")
    fig.tight_layout(w_pad=1.6)
    save(fig, "distance")


# ---------------------------------------------------------------- what the model leaves out
def fig_static() -> None:
    """靜態特性：搖桿指令與速度，死區和高度的影響"""
    import identify as I

    fig, axs = plt.subplots(1, 2, figsize=(7.9, 4.5))
    runs = [r for e in ("A1", "A4", "A5", "A6", "A7", "B0", "B1", "B2", "C1") for r in sorted((I.LOGS / e).glob("*_live")) if "183448" not in r.name]
    data = [d for d in map(I._load, runs) if d]
    m = models()
    edge = np.arange(-46, 47, 4.0)
    for ax, axis, name, parts in ((axs[0], "x", "水平", ((165, 260, "165 cm 以上", "#0e3d7e"), (40, 105, "105 cm 以下", "#6fa8f0"))), (axs[1], "z", "垂直", ((40, 260, "", MEAS),))):
        q = m[axis]
        for low, high, label, color in parts:
            u, v = [], []
            for f in data:
                rc = I.respond((f["a"] if axis == "x" else f["c"]).astype(float), q.wn, q.zeta, q.delay_s)
                speed = I.savgol_filter(f["x"] if axis == "x" else f["y"], I.WIN, 2, deriv=1, delta=I.H)
                h = np.clip((f["y_mid"] - f["y"]) / 75.0, -1.2, 1.2)
                w = q.gain * (1 + q.height_slope * h) * np.sign(rc) * np.maximum(0, np.abs(rc) - q.deadzone_rc)
                use = f["w"] > 0
                speed = speed - (speed - w)[use].mean()              # constant drift of this flight
                use &= (-f["y"] > low) & (-f["y"] < high)
                u.append(rc[use])
                v.append(speed[use])
            u, v = np.concatenate(u), np.concatenate(v)
            mid = [(0.5 * (a + b), float(np.median(v[(u >= a) & (u < b)]))) for a, b in zip(edge[:-1], edge[1:]) if ((u >= a) & (u < b)).sum() > 60]
            x = np.linspace(-46, 46, 200)
            h = np.clip(((205.0 if low > 100 else 65.0) - 135.0) / 75.0, -1.2, 1.2) if label else 0.0
            ax.plot(x, q.gain * (1 + q.height_slope * h) * np.sign(x) * np.maximum(0, np.abs(x) - q.deadzone_rc), color=MODEL, lw=2.2, ls="-" if not label or low > 100 else (0, (3, 1.6)))
            ax.plot(*zip(*mid), "o", ms=8, color=color, mec="white", mew=1, label=f"實測：{label}" if label else "實測", zorder=5)
        ax.axvspan(-q.deadzone_rc, q.deadzone_rc, color="#e9ecf0", lw=0)
        ax.plot([], [], color=MODEL, label="模型")
        ax.set(title=f"{name}：死區 ±{q.deadzone_rc:g} RC", xlabel="搖桿指令（RC）", xlim=(-46, 46))
        ax.legend(loc="upper left", fontsize=12, labelspacing=0.25, handletextpad=0.4, borderaxespad=0.1)
    axs[0].set(ylabel="速度（cm/s）", ylim=(-95, 118))
    axs[1].set(ylim=(-37, 46))
    fig.tight_layout(w_pad=1.2)
    save(fig, "static")


def fig_parity() -> None:
    """每一組增益：模型預測與實測的超越量、上升時間"""
    fig, axs = plt.subplots(1, 2, figsize=(8.0, 4.4))
    sets: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    for q in results()["theory"]["tests"]:
        if q["exp"] in ("A1", "A2", "A7"):
            sets.setdefault((q["axis"], q["kp"], q["ki"], q["kd"], q["pred"]), q)
    for ax, key, lim, title in zip(axs, ("M_p_pct", "t_r_s"), ((-5, 92), (0, 3.2)), ("超越量（%）", "上升時間（s）")):
        ax.plot(lim, lim, color=INK, lw=1.3, ls=(0, (4, 3)))
        d = []
        for axis, mark, color, name in (("x", "o", MEAS, "水平"), ("z", "s", "#6a4ce2", "垂直")):
            for (a, kp, ki, kd, pred), q in sets.items():
                if a != axis:
                    continue
                v = mean_sd([r[key] for r in hover(a, exp=("A1", "A2", "A7"), kp=kp, ki=ki, kd=kd, pred=True if pred else None)])
                ax.errorbar(num(q[f"model_{key}"]), v[0], v[1], fmt=mark, ms=10, color=color, mec="white", mew=1.2, elinewidth=1.6, capsize=0, zorder=5)
                d.append(v[0] - num(q[f"model_{key}"]))
            ax.plot([], [], mark, ms=10, color=color, label=name)
        d = np.array(d)[np.isfinite(d)]
        ax.set(xlim=lim, ylim=lim, xlabel="模型預測", ylabel="實測", title=title)
        ax.set_aspect("equal")
        ax.text(0.97, 0.05, f"平均差 {d.mean():+.1f}\nRMS {np.sqrt(np.mean(d**2)):.1f}" if key == "M_p_pct" else f"平均差 {d.mean():+.2f}\nRMS {np.sqrt(np.mean(d**2)):.2f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=13)
    axs[0].legend(loc="upper left")
    fig.tight_layout(w_pad=1.4)
    save(fig, "parity")


def loop_row(name: str, exp: str, axis: str, titles: Sequence[str], said: Callable[[Dict[str, Any], List[Dict[str, Any]], np.ndarray], str],
             size_in: Tuple[float, float]) -> None:
    """One panel per test of A8 / A9: measured over the step of the identified model. Before the first flight all panels are the
    complete simulation, so that measured and simulated numbers are never compared with each other."""
    spec = yaml.safe_load((HERE / "hover_tests.yaml").read_text(encoding="utf-8"))[exp]
    size, t_end = float(spec[f"{axis}_step_cm"]), float(spec[f"{axis}_hold_s"])
    gains = {k: config()["controller"]["predictive"][k] for k in "xz"}
    fig, axs = plt.subplots(1, len(titles), figsize=size_in, sharey=True)
    flown = waiting = False
    any_flown = any(hover(axis, exp=(exp,), label=(q["label"],)) for q in tests(exp, axis))
    for ax, q, title in zip(axs, tests(exp, axis), titles):
        rows = hover(axis, exp=(exp,), label=(q["label"],)) + (hover(axis, exp=q["same_as"][:1], label=q["same_as"][1:]) if "same_as" in q and any_flown else [])
        real = bool(rows)
        flown, waiting = flown or real, waiting or not real
        sim = [r for r in results()["sim"]["hover"] if (r["exp"], r["axis"], r["label"]) == (exp, axis, q["label"])]
        ax.axhspan(95, 105, color="#ececec", lw=0)
        ax.axhline(100, color=INK, lw=1.4, ls=(0, (4, 3)))
        for r in (rows if real else [r for r in sim if r.get("t")]):
            ax.plot(r["t"], 100 * np.array(r["y"], float), color=MEAS if real else SIM, lw=1.6, alpha=0.75)
        t, y = ct.simulate_step(config(), models(), gains, axis, size, t_end, test=q)
        ax.plot(t, 100 * y / size, color=MODEL, lw=2.8, ls=(0, (5, 2)))
        ax.set(xlim=(0, t_end), ylim=(-12, 160), xlabel="時間（s）")
        ax.set_title(title, fontsize=14, pad=22)
        ax.text(0.5, 1.03, ("實測 " if real else "模擬 ") + said(q, rows if real else sim, y), transform=ax.transAxes, ha="center", va="bottom", fontsize=12)
    axs[0].set_ylabel(f"{'水平' if axis == 'x' else '垂直'} {size:.0f} cm\n位置（%）", fontsize=13)
    if flown:
        axs[0].plot([], [], color=MEAS, lw=1.6, label="實測")
    if waiting:
        axs[0].plot([], [], color=SIM, lw=1.6, label="模擬（還沒實飛）")
    axs[0].plot([], [], color=MODEL, lw=2.8, ls=(0, (5, 2)), label="模型")
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=0.8)
    fig.legend(h, l, loc="upper right", ncol=3, fontsize=13)
    save(fig, name)


def fig_lag() -> None:
    """A8：同一組增益多延遲 150、300 ms，再加上延遲補償"""
    pm = [theory("x", "A8", q["label"]).get("PM") for q in tests("A8", "x")]
    title = [f"{q['label'].replace(' 補償', '＋補償')}" + (f"：相位裕度 {p:.0f}°" if p else "") for q, p in zip(tests("A8", "x"), pm)]
    loop_row("lag", "A8", "x", title, lambda q, r, y: f"Mp {mean_sd([v['M_p_pct'] for v in r])[0]:.0f} %，模型 {100 * max(0.0, y.max() / 40.0 - 1):.0f} %", (12.1, 4.3))


def fig_deadzone() -> None:
    """A9：有無死區補償的垂直步階"""
    def said(q: Dict[str, Any], r: List[Dict[str, Any]], y: np.ndarray) -> str:
        return f"最後差 {abs(mean_sd([v['e_ss'] for v in r])[0]):.1f} cm，模型 {abs(15.0 - float(y[-24:].mean())):.1f} cm"

    loop_row("deadzone", "A9", "z", ["PD＋死區補償", "PD，不補償", "PID，不補償"], said, (10.4, 3.9))


def fig_lost_lift() -> None:
    """懸停時突然失去升力：油門全開仍然下墜"""
    from flight_report import Flight

    f = Flight(HERE / "logs" / "A2" / next(p.name for p in (HERE / "logs" / "A2").glob("20261225_185540*")))
    h = -f.p["board"][:, 1]
    up = float(f.cfg["drone"]["axis_mapping"]["z_sign"])
    low = np.flatnonzero((h < 60) & (f.t > 6) & (np.abs(f["rc_c"]) > 60))
    t0 = f.t[low[0]] - 1.6 if len(low) else f.t[-1] - 6
    k = (f.t > t0 - 3) & (f.t < t0 + 3.5)
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.4, 4.6), sharex=True)
    a.plot(f.t[k] - t0, h[k], color=MEAS)
    a.set(ylabel="高度（cm）", ylim=(0, 190))
    b.plot(f.t[k] - t0, -up * f["rc_c"][k] if up < 0 else f["rc_c"][k], color=MODEL, drawstyle="steps-post")
    b.set(ylabel="上升指令（RC）", xlabel="時間（s）", ylim=(-45, 112), yticks=(0, 50, 100))
    b.axhline(100, color=INK, lw=1.2, ls=(0, (4, 3)))
    b.text(-2.9, 90, "上限 100", va="top", color=MUTED)
    fig.tight_layout(h_pad=0.6)
    save(fig, "lost_lift")


FIGURES: Dict[str, Callable[[], None]] = {}


def _run(name: str) -> str:
    t0 = time.time()
    try:
        FIGURES[name]()
        return f"  {name:<14s} {time.time() - t0:4.1f} s"
    except (KeyError, StopIteration, FileNotFoundError, IndexError, ValueError) as exc:      # an experiment that was not flown yet
        plt.close("all")
        return f"  {name:<14s} 沒有畫：{type(exc).__name__} {str(exc)[:110]}"


def main() -> None:
    FIGURES.update({k[4:]: v for k, v in globals().items() if k.startswith("fig_")})
    if "--list" in sys.argv:
        print("\n".join(f"  {k:<14s} {(v.__doc__ or '').strip()}" for k, v in FIGURES.items()))
        return
    if not (OUT / "results.json").exists():
        sys.exit("  還沒有整理過數據：先執行 report_mode/collect.py")
    names = [a for a in sys.argv[1:] if a in FIGURES] or list(FIGURES)
    with ProcessPoolExecutor(min(10, len(names)), initializer=_load) as ex:
        for line in ex.map(_run, names):
            print(line, flush=True)
    print(f"  -> {FIG}")


def _load() -> None:
    FIGURES.update({k[4:]: v for k, v in globals().items() if k.startswith("fig_")})


if __name__ == "__main__":
    main()
