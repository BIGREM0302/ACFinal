"""模擬與實飛同步對照影片：左邊是實飛錄影，右邊畫出同一時間的實測位置（藍）與模擬位置（綠）。

用法：python report_mode/compare_video.py 飛行紀錄資料夾 [-o 輸出.mp4]
需要先跑過 collect.py --sim（模擬的軌跡存在 output/simulation.json）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "python"), str(HERE)]
import figures as F  # noqa: E402  (fonts and colours of the report)
from flight_report import Flight  # noqa: E402

BLUE, GREEN = (224, 125, 37), (131, 165, 0)                             # BGR of the report colours
WIDTH, HEIGHT, LEFT = 1280, 720, 662                                    # picture; width of the camera part of the recording


def typical(version: str, figure: str, speed: str, drone: str) -> dict:
    """The stored simulated flight that is closest to the middle of its group in RMSE and time."""
    laps = json.loads((HERE / "output" / "simulation.json").read_text(encoding="utf-8"))["laps"]
    group = [r for r in laps if r["tag"].startswith(f"version/{version}/{figure}/{speed}/{drone}") and r["g_fin"]]
    m = [float(np.median([r[k] for r in group])) for k in ("g_rmse", "g_time")]
    return min((r for r in group if r.get("course")), key=lambda r: abs(r["g_rmse"] - m[0]) / 0.7 + abs(r["g_time"] - m[1]) / 1.0)


def signed(line: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Distance from the white line, positive on the outside."""
    a, b = line, np.roll(line, -1, 0)
    d, ab = np.full(len(x), np.inf), b - a
    for p, q in zip(a, ab):
        w = np.clip(((x - p[0]) * q[0] + (y - p[1]) * q[1]) / max(1e-9, q @ q), 0, 1)
        d = np.minimum(d, np.hypot(x - p[0] - w * q[0], y - p[1] - w * q[1]))
    out = np.array([cv2.pointPolygonTest(line.astype(np.float32).reshape(-1, 1, 2), (float(u), float(v)), False) if np.isfinite(u + v) else 0 for u, v in zip(x, y)])
    return np.where(np.isfinite(x + y), np.where(out > 0, -d, d), np.nan)


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("run", type=Path)
    a.add_argument("-o", "--out", type=Path, default=HERE / "output" / "video" / "compare.mp4")
    o = a.parse_args()
    f = Flight(o.run, real=True)
    i = f.info
    sim = typical(i["lap_version"], i["figure"], i["speed"], i["drone"])
    q = sim["course"]
    line = f.line
    ts, xs, ys = np.array(q["t"]), np.array(q["x"], float), np.array(q["y"], float)
    tr, xr, yr = f.t, f.p["board"][:, 0], f.p["board"][:, 1]
    t0 = max(ts[0], tr[np.isfinite(xr)][0])
    t1 = max(ts[-1], tr[-1])
    es, er = signed(line, xs, ys), signed(line, xr, yr)
    # what stays the same in every picture
    fig = plt.figure(figsize=((WIDTH - LEFT) / 100, HEIGHT / 100), dpi=100)
    ax = fig.add_axes((0.125, 0.41, 0.85, 0.555))
    ring = np.vstack([line, line[:3]])
    ax.set(xlim=(-125, 125), ylim=(28, 238), xticks=(-100, -50, 0, 50, 100), yticks=(50, 100, 150, 200))
    ax.set_aspect("equal")
    fig.canvas.draw()
    k = ax.transData.transform([(1, 0), (0, 0)])
    cm = float(k[0, 0] - k[1, 0]) * 72 / 100
    joint = "round" if i["figure"] == "circle" else "miter"
    ax.plot(ring[:, 0], -ring[:, 1], color="#efb0b3", lw=20 * cm, solid_joinstyle=joint, solid_capstyle="butt")
    ax.plot(ring[:, 0], -ring[:, 1], color="white", lw=2.4 * cm, solid_joinstyle=joint)
    ax.grid(False)
    ax.set_ylabel("高度（cm）", fontsize=14)
    ax.tick_params(labelsize=12)
    ax.plot([], [], "o", ms=11, color=F.MEAS, label="實飛")
    ax.plot([], [], "o", ms=11, color=F.SIM, label="模擬")
    ax.legend(loc="center", fontsize=17, handletextpad=0.2, bbox_to_anchor=(0.5, 0.60))
    b = fig.add_axes((0.125, 0.085, 0.85, 0.25))
    b.axhspan(-2, 2, color="#e6f5ef", lw=0)
    b.axhline(0, color=F.INK, lw=1.1)
    b.set(xlim=(0, t1 - t0), ylim=(-13, 13), yticks=(-10, 0, 10))
    b.set_ylabel("離白線（cm）", fontsize=14)
    b.set_xlabel("時間（s）", fontsize=14, labelpad=1)
    b.tick_params(labelsize=12)
    fig.canvas.draw()
    base = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)
    at = lambda axis, x, y: (axis.transData.transform(np.column_stack([x, y])) * (1, -1) + (0, HEIGHT))
    plots = [(ts, at(ax, xs, -ys), at(b, ts - t0, np.clip(es, -12.5, 12.5)), GREEN), (tr, at(ax, xr, -yr), at(b, tr - t0, np.clip(er, -12.5, 12.5)), BLUE)]
    clock = ax.transData.transform((0, 105)) * (1, -1) + (0, HEIGHT)
    plt.close(fig)
    video = cv2.VideoCapture(str(o.run / "hud.mp4"))
    total = int(video.get(7))
    before = next(k for k in range(total) if (video.set(1, k), True)[1] and _started(video, k))
    o.out.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(o.out), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (WIDTH, HEIGHT))
    times = np.arange(t0, t1 + 2.0, 1 / 30)
    video.set(1, before + int(round(t0 * 30)))
    shift = 4                                                          # sub-pixel drawing
    for t in times:
        ok, left = video.read()
        if not ok:
            left = last
        last = left
        right = base.copy()
        for when, track, err, color in plots:
            n = int(np.searchsorted(when, t, side="right"))
            for path, thick in ((track, 3), (err, 2)):
                p = path[:n][np.isfinite(path[:n]).all(1)]
                p = p[(when[:n][np.isfinite(path[:n]).all(1)]) >= t0 - 0.05]
                if len(p) > 1:
                    cv2.polylines(right, [np.round(p * 2 ** shift).astype(np.int32).reshape(-1, 1, 2)], False, color, thick, cv2.LINE_AA, shift)
                if len(p) and path is track:
                    c = tuple(int(v) for v in np.round(p[-1] * 2 ** shift))
                    cv2.circle(right, c, 11 * 2 ** shift, (255, 255, 255), -1, cv2.LINE_AA, shift)
                    cv2.circle(right, c, 9 * 2 ** shift, color, -1, cv2.LINE_AA, shift)
        text = f"{min(t, t1) - t0:4.1f} s"
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.95, 2)
        cv2.putText(right, text, (int(clock[0] - tw / 2), int(clock[1])), cv2.FONT_HERSHEY_DUPLEX, 0.95, (40, 35, 30), 2, cv2.LINE_AA)
        w.write(np.hstack([left[:HEIGHT, :LEFT], right]))
    w.release()
    print(f"{o.out}：{len(times) / 30:.1f} 秒；實飛 RMSE {_rmse(o.run):.1f} cm，模擬 {sim['g_rmse']:.1f} cm、{sim['g_time']:.1f} 秒（{sim['tag']}，seed {sim['seed']}）")
    return 0


def _started(video: cv2.VideoCapture, k: int) -> bool:
    """The title of the picture turns orange when SPACE has been pressed."""
    ok, im = video.read()
    head = im[4:28, 240:420].reshape(-1, 3).astype(int)
    lit = head[head.max(1) > 150]
    return bool(ok and len(lit) and np.median(lit[:, 1]) < 190 and np.median(lit[:, 2]) > 200)


def _rmse(run: Path) -> float:
    from score import flight

    r = flight(run)
    return float(r["camera" if r["view"] == "camera" else "board"]["rmse_cm"])


if __name__ == "__main__":
    sys.exit(main())
