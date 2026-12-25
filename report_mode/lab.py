"""Report mode: the experiments for the report, kept apart from the flights that count.

Own parameters (hover_tests.yaml), own records (report_mode/logs/<experiment>/). Nothing of the flight program is changed:
its settings are read, the replacements below exist only while this process runs.

A hover experiment (A..) is flown in short pieces: every flight takes only the tests that are still missing, and a test that was
completed before a flight ended early counts. logs/collected.csv lists which flight holds which test.

    python report_mode/lab.py                      menu
    python report_mode/lab.py --list               what has been collected
    python report_mode/lab.py --run A1 [--tests 0,3] ...    one experiment, remaining arguments go to python/main.py
"""
from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "python"), str(HERE)]
import yaml  # noqa: E402

import profiles  # noqa: E402
import score  # noqa: E402
from mission_manager import MissionPhase  # noqa: E402
from signals import duration  # noqa: E402

LOGS, FROZEN = HERE / "logs", HERE / "frozen.yaml"
HOVER: Dict[str, Any] = yaml.safe_load((HERE / "hover_tests.yaml").read_text(encoding="utf-8"))
# Laps: experiment of profiles/experiments.yaml, speed
LAPS = {
    "B0": ("full", "safe", "完整控制器（對照組）"),
    "B1": ("no_ff", "safe", "拿掉前饋"),
    "B2": ("no_pred", "safe", "拿掉延遲補償"),
    "B3": ("kp_low", "safe", "Kp 減半"),
    "B4": ("no_kd", "safe", "拿掉 Kd"),
    "B5": ("no_ki", "safe", "拿掉 Ki 與漂移補償"),
    "B6": ("kp_high", "safe", "Kp 1.4 倍"),
    "C1": ("full", "fast", "正式設定重複飛（快速）"),
}
PLAN = [  # (experiment, how many complete sets until here), in the order in which they are flown
    ("A1", 1), ("A3", 1), ("B0", 1), ("B1", 1), ("B2", 1), ("B4", 1), ("A2", 1), ("A8", 1), ("A9", 1), ("A4", 1), ("A5", 1), ("A7", 1),
    # Repeated flights of one setting scatter by 0.36 cm RMSE, 0.7 s and 0.4 cm lag: three flights each show a difference of 1 cm,
    # the 0.1-0.2 cm of B3, B5 and B6 (simulation) would need more than 40. Those three are flown last or left to the simulation.
    ("B4", 2), ("B2", 2), ("B1", 2), ("B0", 2), ("C1", 3), ("A6", 1), ("B0", 3), ("B4", 3), ("B2", 3), ("B3", 1), ("B5", 1), ("B6", 1),
]
MUST = 12   # the first entries of PLAN are the ones the report cannot do without
PIECE_S = 30.0   # longest hover part of one flight: on 2026-12-25 drone 1 lost its lift after 23, 23, 29 and 42 s of flight
Test = Tuple[str, str]   # (axis, label)
_READ: Dict[Path, Dict[str, Any]] = {}


def title(name: str) -> str:
    return HOVER[name]["label"] if name in HOVER else LAPS[name][2]


def seconds(name: str, q: Dict[str, Any]) -> float:
    return duration(q) if HOVER[name]["kind"] == "signal" else 2.0 * float(HOVER[name][f"{q['axis']}_hold_s"])


# ---------------------------------------------------------------- what a flight contains
def check(run: Path, name: str) -> Dict[str, Any]:
    """What of this flight can be used in the report? Looks only at the completeness of the data, never at how good the result is."""
    info = json.loads((run / "info.json").read_text(encoding="utf-8"))
    with (run / "data.csv").open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["phase"] == "TRACKING"]
    num = lambda r, k: float(r[k]) if r.get(k) not in ("", None) else math.nan
    share = lambda part, ok: sum(ok(r) for r in part) / max(1, len(part))
    seen, guarded = (lambda r: math.isfinite(num(r, "raw_x_cm"))), (lambda r: num(r, "guard") > 0)
    why: List[str] = []
    good: List[Dict[str, Any]] = []
    if name in HOVER:
        flown = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))["step_test"]["tests"]
        last = max([int(num(r, "test_no")) for r in rows], default=-1)
        for n, q in enumerate(flown):
            parts = [[r for r in rows if num(r, "test_no") == k] for k in (2 * n, 2 * n + 1)]
            over = last > 2 * n + 1 or (info["finished"] and last == 2 * n + 1)   # the test ran to its end
            if all(parts) and over and share(parts[0] + parts[1], seen) >= 0.95 and share(parts[0] + parts[1], guarded) <= 0.03:
                good.append({"axis": q["axis"], "label": q["label"], "test_no": 2 * n})
        have = [(g["axis"], g["label"]) for g in good]
        lost = [f"{'水平' if q['axis'] == 'x' else '垂直'} {q['label']}" for q in flown if (q["axis"], q["label"]) not in have]
        if lost:
            why.append("沒有完成：" + "、".join(lost))
    else:
        if not info["finished"]:
            why.append("中途結束")
        else:
            g = score.lap_flight(run)
            if g is None or not g["board"]["finished"]:
                why.append(f"沒有飛滿一圈（{100 * g['board']['part']:.0f} %）" if g else "沒有飛滿一圈")
        if share(rows, seen) < 0.95:
            why.append(f"有 {100 * (1 - share(rows, seen)):.0f} % 的時間沒看到飛機")
    t = [num(r, "time_s") for r in rows]
    rate = 1.0 / max(1e-3, statistics.median([b - a for a, b in zip(t, t[1:])] or [1.0]))
    return {"experiment": name, "label": title(name), "run": run.name, "usable": not why, "why": why, "good_tests": good,
            "seen": round(share(rows, seen), 3), "guard_frames": sum(guarded(r) for r in rows), "loop_hz": round(rate, 1), "drone": info["drone"],
            "figure": info["figure"], "battery_start": info["battery_start"], "battery_end": info["battery_end"]}


def results(name: str) -> List[Dict[str, Any]]:
    out = []
    for run in sorted((LOGS / name).glob("*_live")):
        if (run / "info.json").exists() and (run / "data.csv").exists():
            if run not in _READ:
                _READ[run] = check(run, name)
            out.append(_READ[run])
    return out


def count(name: str, drone: str) -> Dict[Test, int]:
    """Records of every test of a hover experiment. "same_as": the same gains were already flown in another experiment."""
    rec = lambda exp, t: sum((g["axis"], g["label"]) == t for r in results(exp) if r["drone"] == drone for g in r["good_tests"])
    out = {}
    for q in HOVER[name]["tests"]:
        out[(q["axis"], q["label"])] = rec(name, (q["axis"], q["label"])) + (rec(q["same_as"][0], (q["axis"], q["same_as"][1])) if "same_as" in q else 0)
    return out


def current(run: str) -> bool:
    """C1 is the repeatability of the settings in use now: flights with other lap settings are kept, but not counted."""
    part = lambda c: (c["controller"].get("gap_hold"), c["controller"]["predictive"].get("overshoot_cm"))
    read = lambda p: yaml.safe_load(Path(p).read_text(encoding="utf-8"))
    return part(read(LOGS / "C1" / run / "config.yaml")) == part(read(HERE.parent / "config.yaml"))


def lap_drone() -> str:
    """The comparison of the laps is only fair with one drone: the one of the first flight."""
    first = sorted((r["run"], r["drone"]) for n in LAPS if n[0] == "B" for r in results(n) if r["usable"])
    return first[0][1] if first else ""


def sets(name: str) -> int:
    if name in HOVER:
        return max(min(count(name, d).values()) for d in ("drone1", "drone2"))
    runs = [r for r in results(name) if r["usable"] and r["drone"] == (lap_drone() or r["drone"])]
    return sum(name != "C1" or current(r["run"]) for r in runs)


def missing(name: str, drone: str) -> List[int]:
    """Indices of the tests for the next flight: the least flown ones, as many as fit into one short hover."""
    n = count(name, drone)
    low, out, total = min(n.values()), [], 0.0
    for i, q in enumerate(HOVER[name]["tests"]):
        if n[(q["axis"], q["label"])] == low and (not out or total + seconds(name, q) <= PIECE_S):
            out.append(i)
            total += seconds(name, q)
    return out


def write_list() -> None:
    LOGS.mkdir(exist_ok=True)
    with (LOGS / "collected.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "axis", "test", "drone", "run", "test_no_first", "test_no_second", "battery_start", "loop_hz", "note"])
        for name in sorted({n for n, _ in PLAN}):
            for r in results(name):
                tail = [r["battery_start"], r["loop_hz"], "；".join(r["why"])]
                for g in r["good_tests"]:
                    w.writerow([name, g["axis"], g["label"], r["drone"], r["run"], g["test_no"], g["test_no"] + 1, *tail])
                if name in LAPS:
                    w.writerow([name, "", title(name), r["drone"], r["run"], "", "", *tail])


# ---------------------------------------------------------------- one flight
def grounded(base: Any, *extra: Any) -> Any:
    """The hover experiments stay above 90 cm. A drone that has dropped to the floor is landed (motors off), not pushed upward."""
    class Watched(base):
        was_up, low_s = False, 0.0

        def step(self, dt: float, *a: Any, **k: Any) -> Dict[str, Any]:
            out = super().step(dt, *a, **k)
            pc = self.pc
            if pc is None or not pc.awake or pc.pos is None:
                return out
            h = -pc.pos[1]
            self.was_up = self.was_up or h > 90.0
            self.low_s = self.low_s + dt if self.was_up and h < 25.0 else 0.0
            if self.low_s > 0.3 and not out["should_land"]:
                print("[Safety] 飛機掉到地面，停止實驗並降落。")
                self.phase = MissionPhase.LANDED
                out.update(should_land=True, rc=(0, 0, 0, 0), phase=self.phase)
            return out

    return lambda cfg, ref, px2cm: Watched(cfg, ref, px2cm, *extra)


def freeze(cfg: Dict[str, Any], old: Dict[str, Any]) -> None:
    for k, v in old.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict) and k != "gap_hold":
            freeze(cfg[k], v)
        else:
            cfg[k] = v


def patch(name: str, tests: Optional[List[int]] = None) -> Any:
    """Load python/main.py and give it, for this process only, the experiment and its own log folder."""
    import experiments
    import flight_report
    import main
    from signals import SignalMission, step_mission

    load = main.load_config

    def load_config(*a: Any, **k: Any) -> Dict[str, Any]:
        cfg = load(*a, **k)
        if name != "C1":     # the first round was flown with these settings, the comparison must not mix two versions
            freeze(cfg, yaml.safe_load(FROZEN.read_text(encoding="utf-8")))
        cfg["_meta"]["output_dir"] = str(LOGS / name)
        (LOGS / name).mkdir(parents=True, exist_ok=True)
        return cfg

    main.load_config = load_config
    flight_report.summary = lambda *a, **k: []          # logs/summary.xlsx belongs to the normal flights
    if name in HOVER:
        spec = {"experiment": name, **HOVER[name]}
        if tests:
            spec["tests"] = [HOVER[name]["tests"][i] for i in tests]
        if spec["kind"] == "step":
            read = profiles.read
            experiments.profiles.read = lambda p: spec if Path(p).name == "step_test.yaml" else read(p)
            main.StepTestMission = grounded(step_mission(spec["tests"]))
        else:
            main.StepTestMission = grounded(SignalMission, spec)
            flight_report.fig_steps = lambda plt, f, specs: specs.update(step_tests=[])   # these are not steps, analysed later
    return main


def fly_one(name: str, rest: List[str]) -> None:
    tests = None
    if "--tests" in rest:
        i = rest.index("--tests")
        tests, rest = [int(k) for k in rest[i + 1].split(",")], rest[:i] + rest[i + 2:]
    before = set((LOGS / name).glob("*")) if (LOGS / name).exists() else set()
    main = patch(name, tests)
    sys.argv = ["main.py", *rest]
    try:
        main.main()
    finally:
        for run in sorted(set((LOGS / name).glob("2*")) - before):
            if (run / "info.json").exists() and (run / "data.csv").exists():
                q = check(run, name)
                (run / "quality.json").write_text(json.dumps(q, ensure_ascii=False, indent=1), encoding="utf-8")
                if q["usable"]:
                    said = "數據完整，可用於報告。"
                elif q["good_tests"]:
                    said = f"完成 {len(q['good_tests'])} 項並已保留。{q['why'][0]}，下一趟會自動補。"
                else:
                    said = "這趟不能用，要重飛。" + "；".join(q["why"])
                print(f"\n  【{name} {title(name)}】{said}")
                if q["loop_hz"] < 26.0:
                    print(f"  注意：程式每秒只跑 {q['loop_hz']:.0f} 次（正常約 30）。請插上電源、關掉其他程式。")
        write_list()


def new_round(config: Path = HERE.parent / "config.yaml") -> Path:
    """After a change of the system all of A and B has to be flown again. Nothing is deleted: the records move to logs/round_<time>,
    and the controller settings of now are stored in frozen.yaml, so that later changes cannot mix two versions in one round."""
    now = datetime.now()
    old = LOGS / f"round_{now:%Y%m%d_%H%M%S}"
    old.mkdir(parents=True)
    for p in [LOGS / n for n in sorted({n for n, _ in PLAN})] + [LOGS / "collected.csv"]:
        if p.exists():
            p.rename(old / p.name)
    (old / FROZEN.name).write_bytes(FROZEN.read_bytes())
    c = yaml.safe_load(config.read_text(encoding="utf-8"))["controller"]
    text = yaml.safe_dump({"controller": {k: c[k] for k in ("gap_hold", "predictive")}}, allow_unicode=True, sort_keys=False)
    FROZEN.write_text(f"# A、B 組這一輪固定使用的控制器設定，{now:%Y-%m-%d %H:%M} 從 config.yaml 存下來。要換新設定：run_report.bat 按 N。\n" + text, encoding="utf-8")
    _READ.clear()
    return old


# ---------------------------------------------------------------- menu
def next_one() -> Optional[str]:
    return next((n for n, k in PLAN if sets(n) < k), None)


def piece(name: str, drone: str) -> Tuple[List[int], str]:
    pick = missing(name, drone)
    tests = [HOVER[name]["tests"][i] for i in pick]
    words = "、".join(("水平 " if q["axis"] == "x" else "垂直 ") + q["label"] for q in tests)
    return pick, f"{words}（約 {sum(seconds(name, q) for q in tests) + 8:.0f} 秒）"


def show(menu: Any, choice: Dict[str, Any], nxt: Optional[str], drone: str) -> None:
    want: Dict[str, int] = {}
    for n, k in PLAN:
        want[n] = max(k, want.get(n, 0))
    must = {n for n, _ in PLAN[:MUST]}
    out = ["=" * 72, "  報告實驗模式（紀錄存在 report_mode\\logs，和正式飛行分開）", f"  {menu.drone_now(choice, fresh=False)['text']}",
           f"  固定使用：方形、評分修正開｜起飛點：{menu.launch_text(choice)}", "-" * 72, "  A＝定點實驗（停在板子中間，每趟最多約 40 秒，掉下來也會保留已完成的項目）"]
    for n in sorted(want):
        if n == "B0":
            out.append("  B＝飛一圈的對照實驗（安全速度，沿用第一輪的設定）　C＝正式設定重複飛")
        q, note = sets(n), ""
        if n in HOVER and q < want[n]:
            c = count(n, drone)
            note = f"（{sum(v > q for v in c.values())}/{len(c)} 項）"
        out.append(f"  {'→' if n == nxt else '  '} {n} {'★' if n in must else '　'}{'完成' if q >= want[n] else '　　'} {q}/{want[n]}  {title(n)}{note}")
    out += ["-" * 72, "  ★ = 報告一定要有。Enter = 飛下一個" + (f"：{nxt} {title(nxt)}" if nxt else "（全部完成）")]
    if nxt in HOVER:
        out.append("  　　這趟飛 " + piece(nxt, drone)[1])
    out += ["  也可以直接輸入代號，例如 A1。　1 校正　2 檢查飛機　W 暖機　R 重讀 Wi-Fi　Q 離開",
            "  N 開始新的一輪：控制器改過就要按（舊紀錄會搬走保留，不會刪除）", "=" * 72]
    menu.os.system("cls")
    print("\n".join(out))
    if not menu.plugged_in():
        print("  ★ 筆電沒有插電：程式會變慢，實驗數據會失準。請先插電。")


def main_menu() -> None:
    import menu

    normal = menu.run
    choice = {**menu.load_choice(), "task": "square", "view": "board", "speed": "safe"}   # never saved
    menu.drone_now(choice)
    write_list()
    while True:
        nxt, drone = next_one(), menu.drone_now(choice, fresh=False)["drone"] or lap_drone() or "drone1"
        show(menu, choice, nxt, drone)
        k = menu.ask("  請輸入：")
        name = (k.upper() or nxt or "")
        if k == "q":
            return
        if k == "1":
            menu.calibrate(choice)
        elif k == "2":
            menu.check_drone(choice)
        elif k == "w":
            menu.warm_up(choice)
        elif k == "r":
            menu.drone_now(choice)
            continue
        elif k == "n":
            print("\n  控制器、增益或離板控制改過，前後的數據就不能放在一起比較，要全部重飛。")
            print("  現在的紀錄會搬到 report_mode\\logs\\round_日期，之後 A、B 組都用「現在」的 config.yaml。")
            if menu.ask("  確定要開始新的一輪，請輸入 y：") != "y":
                continue
            print(f"\n  完成。舊紀錄在 {new_round().relative_to(HERE.parent)}")
            write_list()
        elif name in HOVER or name in LAPS:
            drone = menu.drone_now(choice)["drone"] or drone     # the Wi-Fi may have changed while the menu was open
            print(f"\n  實驗 {name}：{title(name)}")
            if name[0] == "B" and drone != (lap_drone() or drone):
                print(f"  B 組前面都用{menu.label('drone', lap_drone())}飛。換一台就不能比較，這趟也不會列入。")
                if menu.ask("  仍然要飛請輸入 y：") != "y":
                    continue
            pick, words = piece(name, drone) if name in HOVER else ([], "")
            args = ["--run", name, *(["--tests", ",".join(map(str, pick))] if pick else [])]
            menu.run = lambda script, *a, **kw: normal("report_mode/lab.py", *args, *a, **kw)
            try:
                if name in HOVER:
                    print(f"  這趟飛 {words}")
                    print("  飛機會飛到板子中間，做完動作再降落。它「不會」沿紅線飛，只會左右或上下移動、甚至擺盪，這是正常的。")
                    menu.fly(choice, "--step-test")
                else:
                    menu.fly({**choice, "speed": LAPS[name][1]}, "--experiment", LAPS[name][0])
            finally:
                menu.run = normal
        else:
            continue
        menu.ask("\n  按 Enter 回選單…")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--run":
        fly_one(sys.argv[2], sys.argv[3:])
    elif "--list" in sys.argv:
        write_list()
        print((LOGS / "collected.csv").read_text(encoding="utf-8-sig"))
    else:
        main_menu()
