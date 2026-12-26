"""Score of a flight by the teaching assistants' rules (December 2026, summary in docs/SCORING.md).

Circle and square, each for itself:   grade = 75 + 25 * raw / 100,  raw = accuracy (70) + time (30)
  accuracy  RMSE of the distance to the white line (square: sharp corners) over the whole lap: 2 cm or less = 70, 15 cm or more = 0
  time      from the first touch of the red track to passing the finish line there: 15 s or less = 30, 60 s or more = 0
  not finished: no time points, accuracy points times the finished part of the lap
Third course (race):  seconds from GO to the lower blue square + 1 for each time outside the red + 3 for each touch of the
  black bar - 3 for standing on the platform within 20 s after the clock stopped.

The assistants use their own camera. Here the drone is projected at right angles onto the board ("board", the assumption of
this team) or along the line of sight of our camera ("camera").

    python python/score.py             the newest 12 real flights of all three courses
    python python/score.py --all       every real flight
    python python/score.py FOLDER ...  these flights
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
OWN = ROOT / "logs" / "scores.csv"
FOCAL_PX, DRONE_CM = 968.0, 17.85   # camera and width of the Tello with guards, measured with the side videos of 2026-12-25
RED_HALF = 10.0            # the red track is 20 cm wide
LANDING_S = 20.0
NO_LAP = "這趟沒有可以計分的一圈（中止、步階或弦波實驗，或沒碰到紅線）"


def lap_grade(rmse_cm: float, time_s: float, finished: bool = True, part: float = 1.0) -> Dict[str, float]:
    accuracy = 70.0 * min(1.0, max(0.0, (15.0 - rmse_cm) / 13.0))
    time = 30.0 * min(1.0, max(0.0, (60.0 - time_s) / 45.0))
    if not finished:
        accuracy, time = accuracy * min(1.0, max(0.0, part)), 0.0
    return {"accuracy": accuracy, "time": time, "grade": 75.0 + 0.25 * (accuracy + time)}


def race_seconds(time_to_c_s: float, left_red: int, black: int, on_platform: bool) -> float:
    return time_to_c_s + 1.0 * left_red + 3.0 * black - (3.0 if on_platform else 0.0)


def _nearest(line: np.ndarray, p: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Signed distance [cm] of every point to the closed line (+ = outside) and its place along the line [cm]."""
    a, b = line, np.roll(line, -1, axis=0)
    d = b - a
    seg = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)
    start = np.r_[0.0, np.cumsum(seg)[:-1]]
    q = p[:, None, :] - a[None]
    u = np.clip((q * d[None]).sum(2) / seg[None] ** 2, 0.0, 1.0)
    foot = a[None] + u[..., None] * d[None]
    dist = np.hypot(*(p[:, None, :] - foot).transpose(2, 0, 1))
    k = dist.argmin(1)
    i = np.arange(len(p))
    # Inside or outside by the winding of the figure
    area = 0.5 * float(np.sum(a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]))
    cross = d[k, 0] * q[i, k, 1] - d[k, 1] * q[i, k, 0]
    side = np.where(cross * area < 0, 1.0, -1.0)
    return side * dist[i, k], start[k] + u[i, k] * seg[k], float(seg.sum())


def score_lap(t: np.ndarray, x: np.ndarray, y: np.ndarray, line: np.ndarray, *, red_half: float = RED_HALF,
              after: float = -math.inf) -> Optional[Dict[str, Any]]:
    """Clock, RMSE and grade of one lap. t [s], path x, y [cm] and closed white line [cm] in board coordinates."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(t) & (t >= after)
    t, p = np.asarray(t, float)[ok], np.column_stack([x[ok], y[ok]]).astype(float)
    if len(t) < 10:
        return None
    e, s, total = _nearest(np.asarray(line, float), p)
    on = np.flatnonzero(np.abs(e) <= red_half)
    if not len(on):
        return None
    i0 = int(on[0])
    ds = np.diff(s[i0:])
    ds = (ds + 0.5 * total) % total - 0.5 * total
    way = np.r_[0.0, np.cumsum(ds)]
    way = way * (1.0 if way[np.argmax(np.abs(way))] >= 0 else -1.0)
    done = np.flatnonzero(way >= total)
    finished = bool(len(done))
    i1 = i0 + int(done[0]) if finished else i0 + int(np.argmax(way))
    if i1 <= i0 + 2:
        return None
    tt, ee = t[i0:i1 + 1], e[i0:i1 + 1]
    dt = np.clip(np.gradient(tt), 0.0, 0.2)
    rmse = float(np.sqrt(np.sum(dt * ee**2) / max(1e-9, np.sum(dt))))
    part = float(min(1.0, way.max() / total))
    g = lap_grade(rmse, float(tt[-1] - tt[0]), finished, part)
    return {"rmse_cm": rmse, "time_s": float(tt[-1] - tt[0]), "finished": finished, "part": part, "start_s": float(tt[0]),
            "stop_s": float(tt[-1]), "max_cm": float(np.abs(ee).max()), "mean_cm": float(np.sum(dt * ee) / np.sum(dt)),
            "i0": i0, "i1": i1, **g}


# ---------------------------------------------------------------- stored flights
def _table(file: Path, names: List[str]) -> Dict[str, np.ndarray]:
    """Number columns of a csv file, nan for empty fields."""
    with file.open(newline="", encoding="utf-8") as f:
        rows = csv.reader(f)
        head = next(rows)
        at = [head.index(n) if n in head else -1 for n in names]
        out: List[List[float]] = [[] for _ in names]
        for r in rows:
            for k, i in enumerate(at):
                try:
                    out[k].append(float(r[i]) if 0 <= i < len(r) and r[i] != "" else math.nan)
                except ValueError:
                    out[k].append(math.nan)
    return {n: np.array(v) for n, v in zip(names, out)}


def measured_gap(run: Path, n: int) -> Optional[np.ndarray]:
    """Distance from the board [cm] that the width of the drone shows, smoothed over the whole flight; n = pictures of the flight.

    The controller has to use the distance it knows at that moment, and P1 underestimates large distances. Afterwards the
    width of every picture is known: from span.csv when the video was measured again (measure_width.py), else from data.csv."""
    gap = _table(run / "span.csv", ["gap_span_cm"])["gap_span_cm"] if (run / "span.csv").exists() else np.zeros(0)
    if len(gap) != n or not np.isfinite(gap).any():
        gap = _table(run / "data.csv", ["gap_span_cm"])["gap_span_cm"]
    if len(gap) != n or np.isfinite(gap).mean() < 0.4:
        return None
    # A silhouette that was cut in two looks like a drone far behind the board: such pictures say nothing
    gap = np.where((gap > -25.0) & (gap < 300.0), gap, math.nan)
    gap = np.where(np.abs(gap - _smooth(gap, 31, 5, np.nanmedian)) < 45.0, gap, math.nan)
    gap = _smooth(_smooth(gap, 9, 3, np.nanmedian), 7, 2, np.nanmean)
    ok = np.isfinite(gap)
    if ok.sum() < 10:
        return None
    i = np.arange(n)
    near = np.abs(i[:, None] - i[ok][None]).min(1) <= 24        # bridge holes of up to 1.6 s
    return np.where(near, np.interp(i, i[ok], gap[ok]), math.nan)


def real_path(run: Path, d: Dict[str, np.ndarray], cam: Dict[str, Any]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Projection onto the board with the measured distance."""
    gap = measured_gap(run, len(d["time_s"]))
    if gap is None:
        return None
    k = (cam["distance_cm"] - gap) / cam["distance_cm"]
    fx, fy = cam["offset_x_cm"], -cam["height_cm"]
    return fx + (d["x_camera_cm"] - fx) * k, fy + (d["y_camera_cm"] - fy) * k


def scored_line(info: Dict[str, Any]) -> Any:
    """The white line with its real corners [cm]. `line_cm` of a flight is what the drone followed (P1, P2: rounded corners)."""
    from scene import white_line
    ideal = white_line(str(info.get("figure")))
    return info.get("white_cm") or (info.get("line_cm") if ideal is None else ideal.tolist())


def lap_flight(run: Path, measured: bool = True) -> Optional[Dict[str, Any]]:
    """Grade of a stored circle / square / polygon flight, both ways of looking at the drone.

    measured=False: with the distance the program believed in during the flight (all numbers of the report of 2026-12-26)."""
    info = json.loads((run / "info.json").read_text(encoding="utf-8"))
    line = scored_line(info) if measured and info.get("line_cm") else info.get("line_cm")
    if not line or info.get("kind", "lap") not in ("lap", "tracking"):
        return None
    d = _table(run / "data.csv", ["time_s", "x_board_cm", "y_board_cm", "x_camera_cm", "y_camera_cm"])
    path = real_path(run, d, info["camera"]) if measured and info.get("camera") else None
    exact = path is not None
    xy = {"board": path or (d["x_board_cm"], d["y_board_cm"]), "camera": (d["x_camera_cm"], d["y_camera_cm"])}
    r = {v: score_lap(d["time_s"], *xy[v], np.array(line, float)) for v in ("board", "camera")}
    view = "camera" if info.get("view") == "camera" else "board"
    if r[view] is None:      # the other view may stay empty: seen from the camera the drone can miss the red track completely
        return None
    return {"course": info.get("figure_label") or info.get("figure"), "drone": info.get("drone", ""), "exact": exact, "path": xy["board"],
            "setting": info.get("speed_label", "") + ("" if info.get("lap_version", "P1") == "P1" else f" {info['lap_version']}"),
            "experiment": info.get("experiment", "full"), "view": info.get("view", "board"), **r}


def _smooth(v: np.ndarray, n: int, least: int, how: Any) -> np.ndarray:
    q = np.lib.stride_tricks.sliding_window_view(np.pad(v, n // 2, constant_values=math.nan), n)
    ok = np.isfinite(q).sum(1) >= least
    out = np.full(len(v), math.nan)
    if ok.any():
        out[ok] = how(q[ok], axis=1)
    return out


def _open_line(line: np.ndarray, p: np.ndarray) -> np.ndarray:
    a, d = line[:-1], np.diff(line, axis=0)
    q = p[:, None] - a[None]
    u = np.clip((q * d[None]).sum(2) / (d**2).sum(1), 0.0, 1.0)
    return np.hypot(*(q - u[..., None] * d[None]).transpose(2, 0, 1)).min(1)


def _runs(m: np.ndarray, t: np.ndarray, join_s: float = 0.15) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    edge = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
    for i, j in zip(edge[::2], edge[1::2] - 1):
        if out and t[i] - t[out[-1][1]] < join_s:
            out[-1] = (out[-1][0], j)
        else:
            out.append((i, j))
    return out


def race_track(run: Path) -> Dict[str, Any]:
    """Course and path of a stored flight of the third course in cm on the board: right, up. `real` = projected onto the board."""
    cfg = yaml.load((run / "config.yaml").read_text(encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    cal, g, v = cfg["alignment"]["calibration"], cfg["geometry"], cfg["survey"]
    d = _table(run / "data.csv", ["race_s", "u", "v", "span"])
    M = np.array(cal["board_cm_to_full_px"], float)
    r = np.linalg.inv(np.array([[FOCAL_PX, 0, 640], [0, FOCAL_PX, 360], [0, 0, 1.0]])) @ M
    r *= 2.0 / (np.linalg.norm(r[:, 0]) + np.linalg.norm(r[:, 1]))
    lens = -np.linalg.inv(np.column_stack([r[:, 0], r[:, 1], np.cross(r[:, 0], r[:, 1])])) @ r[:, 2]   # x, height, distance [cm]
    q = np.column_stack([d["u"] + cal["roi"][0], d["v"] + cal["roi"][1], np.ones(len(d["u"]))]) @ np.linalg.inv(M).T
    seen = q[:, :2] / q[:, 2:]
    width = d["span"] / (1.0 + 0.025 * np.clip((-seen[:, 0] - 30.0) / 40.0, 0.0, 1.0))       # looks wider on the left side
    width = _smooth(_smooth(width, 15, 4, np.nanmedian), 9, 3, np.nanmean)
    k = np.clip(FOCAL_PX * DRONE_CM / width, lens[2] - 150.0, lens[2] - 5.0) / lens[2]
    real = lens[:2] + (seen - lens[:2]) * k[:, None]

    ax, bx, cx = v["A_x"], v["B_x"], v["C_x"]
    z1 = g["first_turn_height"]
    xm, z2 = ax - g["left_length"], z1 + g["up_length"]
    xr, rad = xm + g["right_length"], g["arc_radius"]
    a = np.linspace(0.0, 0.5 * np.pi, 151)
    red = np.vstack([[[ax, g["A_lower_edge"]], [ax, z1], [xm, z1], [xm, z2], [xr, z2]],
                     np.array([xr - rad, z2 + g["pre_arc_up_length"]]) + rad * np.column_stack([np.cos(a), np.sin(a)]), [[bx, g["B_height"]]]])
    B, C = np.array([bx, g["B_height"]]), np.array([cx, g["C_height"]])
    top = g["B_height"] - 10.0 - g["B_bottom_to_obstacle_top"]
    lo, hi = np.array([v["obstacle_left_x"], top - g["obstacle_height"]]), np.array([v["obstacle_left_x"] + g["obstacle_width"], top])
    return {"t": d["race_s"], "real": real, "seen": seen, "red": red, "B": B, "C": C, "black": (lo, hi), "start": g["A_lower_edge"]}


def race_flight(run: Path) -> Optional[Dict[str, Any]]:
    """Clock and penalties of a stored flight of the third course. The clock starts with the space bar."""
    s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    c = race_track(run)
    red, B, C, (lo, hi) = c["red"], c["B"], c["C"], c["black"]

    def one(p: np.ndarray) -> Optional[Dict[str, Any]]:
        ok = np.isfinite(p).all(1) & np.isfinite(c["t"]) & (c["t"] > 0)
        t, p = c["t"][ok], p[ok]
        if len(t) < 30:
            return None
        e = _open_line(red, p)
        in_b = np.abs(p - B).max(1) <= 10.0
        inside = (e <= RED_HALF) | in_b
        first = np.flatnonzero(inside & (p[:, 1] > c["start"]))
        if not len(first):
            return None
        i0 = int(first[0])
        at_b = np.flatnonzero(in_b & (np.arange(len(t)) > i0))
        ib = int(at_b[0]) if len(at_b) else None
        end = ib if ib is not None else len(t)
        out = _runs(~inside[i0:end], t[i0:end])
        res: Dict[str, Any] = {"b_s": None if ib is None else float(t[ib]), "c_s": None, "left_red": len(out), "black": 0, "black_gap": None,
                               "left_at": [round(float(t[i0 + i]), 1) for i, _ in out], "red_rmse": float(np.sqrt(np.mean(e[i0:end] ** 2)))}
        if ib is not None:
            at_c = np.flatnonzero((np.abs(p - C).max(1) <= 10.0) & (np.arange(len(t)) > ib))
            ic = int(at_c[0]) if len(at_c) else None
            way = p[ib:ic if ic is not None else len(t)]
            gap = np.maximum(lo - way, way - hi).max(1)
            res.update(black=len(_runs(gap < 0.0, t[ib:ib + len(way)])), black_gap=float(gap.min()), c_s=None if ic is None else float(t[ic]))
        light = s.get("pad_light_s")
        res["platform"] = bool(light is not None and res["c_s"] is not None and light - res["c_s"] <= LANDING_S)
        res["light_s"] = light
        res["score"] = None if res["c_s"] is None else race_seconds(res["c_s"], res["left_red"], res["black"], res["platform"])
        return res

    r2 = {"board": one(c["real"]), "camera": one(c["seen"])}
    if r2["camera" if s.get("view") == "camera" else "board"] is None:
        return None
    tag = str(s.get("session_id", ""))
    return {"course": "第三關", "drone": tag[tag.rfind("drone"):] if "drone" in tag else "", "setting": s.get("code", ""), "view": s.get("view", "board"), **r2}


def flight(run: Path) -> Optional[Dict[str, Any]]:
    """Result of a stored flight of any course, None when nothing can be scored."""
    try:
        r = lap_flight(run) if (run / "info.json").exists() else race_flight(run) if (run / "summary.json").exists() else None
    except (OSError, ValueError, KeyError, TypeError, IndexError, np.linalg.LinAlgError):
        return None
    if r is not None:
        r["run"] = run.name
    return r


def flights(root: Path = ROOT) -> List[Path]:
    """All real flights, oldest first."""
    found = [q for p in ("logs", "classmate/logs", "report_mode/logs/*") for q in root.glob(f"{p}/*_live")]
    return sorted(found, key=lambda q: q.name[:15])


def remember(r: Dict[str, Any], file: Path = OWN) -> None:
    """One line per flight in logs/scores.csv: the menu shows the range of the flights with the present setting."""
    v = "camera" if r["view"] == "camera" else "board"
    value = r[v]["score"] if r["course"] == "第三關" else r[v]["grade"]
    row = [r["run"], r["course"], r["drone"], r["setting"], r["view"], r.get("experiment", "full"), "" if value is None else f"{value:.2f}"]
    if file.exists() and any(q and q[0] == r["run"] for q in csv.reader(file.open(newline="", encoding="utf-8-sig"))):
        return
    new = not file.exists()
    file.parent.mkdir(exist_ok=True)
    with file.open("a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["flight", "course", "drone", "setting", "view", "experiment", "score"])
        w.writerow(row)


def history(course: str, drone: str, setting: str, view: str, file: Path = OWN) -> List[float]:
    """Scores of the flights on this computer with exactly this setting."""
    if not file.exists():
        return []
    with file.open(newline="", encoding="utf-8-sig") as f:
        return [float(q[6]) for q in csv.reader(f) if len(q) == 7 and q[1:6] == [course, drone, setting, view, "full"] and q[6]]


def text(r: Dict[str, Any]) -> str:
    """The result in one line."""
    v = r["view"] if r["view"] in ("board", "camera") else "board"
    a, b = r[v], r["camera" if v == "board" else "board"]
    other = "看攝影機畫面" if v == "board" else "垂直投影到板子"
    if r["course"] == "第三關":
        if a["score"] is None:
            return f"沒有飛完（{'沒到 C' if a['b_s'] is not None else '沒到 B'}），出界 {a['left_red']} 次"
        return (f"計分 {a['score']:.1f} 秒 ＝ 到 C {a['c_s']:.1f} 秒，出界 {a['left_red']} 次，碰黑 {a['black']} 次，"
                f"{'停在平台上 −3' if a['platform'] else '沒有停在平台上'}")
    end = "" if a["finished"] else f"，只飛了 {a['part'] * 100:.0f} %"
    return f"成績 {a['grade']:.1f}（RMSE {a['rmse_cm']:.1f} cm，{a['time_s']:.1f} 秒{end}）。助教若改用「{other}」：" + (f"{b['grade']:.1f}" if b is not None else "幾乎碰不到紅線，約 75")


def _pad(s: str, n: int) -> str:
    """Chinese letters take two places in the terminal."""
    return s + " " * max(0, n - sum(2 if ord(c) > 0x2E7F or c in "①→" else 1 for c in s))


def table(runs: List[Path]) -> None:
    """One line per flight, newest first."""
    row = lambda *q: print("  " + "".join(_pad(str(v), n) for v, n in zip(q, (13, 8, 6, 10, 7, 10, 9, 9, 10))) + (str(q[9]) if len(q) > 9 else ""))
    row("時間", "關卡", "飛機", "設定", "修正", "成績", "秒數", "RMSE", "最大偏離", "備註")
    print("  " + "-" * 98)
    for run in reversed(runs):
        when = f"{run.name[4:6]}/{run.name[6:8]} {run.name[9:11]}:{run.name[11:13]}"
        r = flight(run)
        if r is None:
            row(when, "", "", "", "", "—", "—", "—", "—", "沒有可以計分的一圈（中止、實驗，或沒碰到紅線）")
            continue
        v = "camera" if r["view"] == "camera" else "board"
        q, head = r[v], (when, r["course"], r["drone"].replace("drone", "") + " 號", r["setting"], {"board": "開", "camera": "關"}.get(r["view"], "折衷"))
        if r["course"] == "第三關":
            if q["score"] is None:
                row(*head, "—", "—", "—", "—", f"沒飛到 {'C' if q['b_s'] is not None else 'B'}，出界 {q['left_red']} 次")
            else:
                row(*head, f"{q['score']:.1f} 秒", f"{q['c_s']:.1f}", "—", "—",
                    f"出界 {q['left_red']}、碰黑 {q['black']}、{'停上平台' if q['platform'] else '沒停上平台'}")
        else:
            note = "" if r.get("exact", True) else "舊算法，約高 1～2 分 "
            note += "" if q["finished"] else f"只飛了 {q['part'] * 100:.0f} %"
            if r.get("experiment", "full") != "full":
                note += f" 實驗 {r['experiment']}"
            row(*head, f"{q['grade']:.1f}", f"{q['time_s']:.1f}", f"{q['rmse_cm']:.2f} cm", f"{q['max_cm']:.1f} cm", note)


def main() -> None:
    ap = argparse.ArgumentParser(description="依助教的評分規則，替實飛紀錄估分數")
    ap.add_argument("runs", nargs="*", help="紀錄資料夾；不給就用最新的")
    ap.add_argument("--all", action="store_true", help="全部實飛")
    ap.add_argument("-n", type=int, default=12, help="最新幾趟")
    ap.add_argument("--table", action="store_true", help="表格，只列圓形、方形、第三關的正式飛行")
    a = ap.parse_args()
    found = [q for q in flights() if q.parent.parent.name != "logs" or q.parent.parent.parent.name != "report_mode"] if a.table else flights()
    runs = [Path(p) for p in a.runs] or (found if a.all else found[-a.n:])
    if not runs:
        print("  還沒有實飛紀錄。")
    if a.table and runs:
        table(runs)
        runs = []
    for run in runs:
        r = flight(run)
        if r is None:
            print(f"  {run.name[:15]}  沒有可以計分的一圈（中止、步階或弦波實驗）")
            continue
        extra = "" if r.get("experiment", "full") == "full" else f"／{r['experiment']}"
        print(f"  {run.name[:15]}  {r['course']}　{r['drone'].replace('drone', '')} 號機　{r['setting']}{extra}　{text(r)}")
    print("\n  這是我們自己量的估計值，正式成績以助教的系統為準。")


if __name__ == "__main__":
    main()
