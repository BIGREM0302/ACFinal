"""Start menu: choose the course, then the same four steps for every course (Enter = next step)."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

import profiles
import score
from config_loader import FINAL_DIR

PY = sys.executable
CLASSMATE = FINAL_DIR / "classmate"
FIGURES = {"c": "circle", "s": "square", "t": "triangle", "r": "rectangle", "p": "pentagon", "h": "hexagon", "8": "octagon", "e": "ellipse", "x": "star", "l": "lshape", "d": "diamond"}
VIEW_TEXT = {"board": "開（投影到板子，飛機看起來在白線外側）", "middle": "折衷（修正一半，不知道助教怎麼算時用）", "camera": "關（直接看攝影機畫面，飛機壓在白線上）"}
TASKS = {"1": "circle", "2": "square", "3": "laser", "4": "other"}
TASK_TEXT = {"circle": "圓形", "square": "方形", "laser": "第三關（綠光筆）", "other": "其他形狀"}
STEPS = {"1": "校正", "2": "檢查飛機", "4": "實飛"}
# Third course (classmate's program). L63-L68 fly exactly as on 2026-12-25, only L69-L71 can change their speed
VERSIONS = {"auto": "L70", "auto71": "L71 待試飛", "next": "L69 待試飛", "mine": "自訂", "new": "L68", "evening": "L67", "previous": "L66", "backup": "L65", "official": "L63"}
OLDER = ("new", "evening", "previous", "backup", "official")        # second line of the list
VERSION_TEXT = {"auto": "自動算出鏡頭和平台的位置，降落前用測距儀摸到平台前緣。12/26 實飛 11 趟都到 C、9 趟停上平台",
                "auto71": "L70 拿掉圓弧的 4 cm 下壓，想減少圓弧內側出界。只在模擬飛過",
                "next": "L70 的前身，只在模擬飛過",
                "mine": "自己調的版本：改 profiles/my_laser.yaml，其他版本不受影響",
                "new": "12/25 最後一版：經過 C 時準，計分的 8 趟有 6 趟開著窗，成績起伏大",
                "evening": "12/25 成績最好的版本：11 趟全部飛到 C，9 趟停上平台",
                "previous": "12/25 傍晚的版本：一號機 10 趟都停上平台，但經過 C 時偏右，可能不算進 C",
                "backup": "同學 12/24 的備用版", "official": "同學 12/24 的正式版"}
LAP_FILE = profiles.read(profiles.FOLDER / "lap_versions.yaml")
LAPS = {k: str(LAP_FILE[k]["label"]) for k in reversed(profiles.LAPS)}     # circle, square and other figures, newest first
PACES = {"safe": "安全", "fast": "快速", "ultra": "極速"}     # L69 / L70 / L71
PACED_LASERS = ("next", "auto", "auto71")
FINAL = profiles.read(profiles.FOLDER / "expected.yaml")["recommended"]     # what R sets: the version for the competition
VIEW_SHORT = {"board": "開（投影到板子）", "middle": "折衷", "camera": "關（看攝影機畫面）"}
LAUNCH_CM = {("circle", "board"): 58, ("circle", "middle"): 52, ("circle", "camera"): 46,
             ("square", "board"): 75, ("square", "middle"): 69, ("square", "camera"): 64}
LAUNCH_RIGHT = {("circle", "board"): 75, ("circle", "middle"): 69, ("circle", "camera"): 63}      # P2 and P3 join the circle on its right side
MIN_BATTERY = 40
WIFI_FRESH_S = 60.0  # S and V must answer at once, asking Windows for the Wi-Fi takes a while
_NET: Dict[str, Any] = {"t": -1e9, "names": []}
_CHECK: Dict[str, Any] = {"wifi": "", "bat": None}


def load_choice() -> Dict[str, Any]:
    c = {"drone": "auto", "task": "circle", "speed_of": {}, **FINAL["laser"], **FINAL["circle"], **profiles.read(profiles.CHOICE_FILE)}
    for key, names in (("view", VIEW_SHORT), ("speed", profiles.SPEEDS), ("laser", VERSIONS), ("pace", PACES), ("lap", LAPS)):
        if c[key] not in names:
            c[key] = next(iter(names))
    return c


def save_choice(c: Dict[str, Any]) -> None:
    with profiles.CHOICE_FILE.open("w", encoding="utf-8") as f:
        yaml.safe_dump(c, f, allow_unicode=True, sort_keys=False)


def span_text(a: float, b: float) -> str:
    return f"{a:.1f}～{b:.1f}" if a < b else f"{a:.1f}"


def is_final(choice: Dict[str, Any]) -> bool:
    return all(choice[k] == v for k, v in FINAL[choice["task"]].items())


def names_of(kind: str, names: Dict[str, str]) -> Dict[str, str]:
    """Names of the versions, the one for the competition marked."""
    best = FINAL["laser" if kind == "laser" else "circle"][kind]
    return {k: f"{t} 最終版" if k == best else t for k, t in names.items()}


def setting_text(c: Dict[str, Any], laser: bool) -> str:
    """Version, speed and scoring view in one line."""
    view = "修正" + VIEW_SHORT[c["view"]].split("（")[0]
    if laser:
        return "、".join([VERSIONS[c["laser"]].split(" ")[0], *([PACES[c["pace"]]] if c["laser"] in PACED_LASERS else []), view])
    return "、".join([c["lap"], label("speeds", c["speed"]), view])


def label(kind: str, name: str) -> str:
    if kind == "drone":
        return str(profiles.read(profiles.FOLDER / f"{name}.yaml").get("label", name))
    if kind == "speeds":
        return str(profiles.speed_preset(name).get("label", name))
    return str(profiles.read(profiles.FOLDER / f"{kind}.yaml").get(name, {}).get("label", name))


def run(script: str, *args: str, cwd: Path = FINAL_DIR, python: str = PY) -> int:
    print()
    try:
        return subprocess.run([python, "-u", script, *args], cwd=str(cwd)).returncode
    except KeyboardInterrupt:
        return 1


def plugged_in() -> bool:
    """On battery Windows slows the laptop down: the control loop fell from 30 to 20 Hz on 2026-12-25."""
    if os.name != "nt":
        return True
    import ctypes
    state = (ctypes.c_ubyte * 12)()     # SYSTEM_POWER_STATUS, first byte: 0 = on battery
    return not (ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(state)) and state[0] == 0)


def ask(text: str) -> str:
    try:
        return input(text).strip().lower()
    except EOFError:
        return "q"


def drone_now(choice: Dict[str, Any], fresh: bool = True) -> Dict[str, str]:
    """Which drone file will be used: the Wi-Fi decides, the manual choice counts only for an unknown network."""
    if fresh or time.monotonic() - _NET["t"] > WIFI_FRESH_S:
        _NET.update(names=profiles.connected_networks(), t=time.monotonic())
    names = _NET["names"]
    found, wifi = profiles.drone_from_wifi(names)
    if found:
        return {"drone": found, "wifi": wifi, "text": f"{label('drone', found)}（已連上 {wifi}）"}
    manual = choice["drone"]
    if wifi:
        return {"drone": manual if manual != "auto" else "", "wifi": wifi, "text": f"未知的 Tello Wi-Fi「{wifi}」" + (f"，使用 {label('drone', manual)} 的設定" if manual != "auto" else "，請先按 D 指定")}
    return {"drone": manual if manual != "auto" else "", "wifi": "", "text": "尚未連上 Tello 的 Wi-Fi" + (f"（手動指定：{label('drone', manual)}）" if manual != "auto" else "")}


def launch_text(choice: Dict[str, Any]) -> str:
    if choice["task"] == "laser":
        return f"A 中線往左 {13 if view_now(choice) == 'camera' else 2} cm、離板 72 cm、機頭朝板"
    at = (choice["task"], choice["view"])
    cm = LAUNCH_RIGHT.get(at, LAUNCH_CM.get(at)) if choice["lap"] != "P1" else LAUNCH_CM.get(at)
    return (f"中線往右 {cm} cm" if cm else "左右位置看畫面上的紫色圈") + "、離板 65 cm、機頭朝板"


# ---------------------------------------------------------------- expected and flown scores
def laser_role(choice: Dict[str, Any]) -> str:
    return f"{choice['laser']}_{choice['pace']}" if choice["laser"] in PACED_LASERS else choice["laser"]


def view_now(choice: Dict[str, Any]) -> str:
    """The half-way view exists only for the figures: it would put the drone at the edge of the red track."""
    return "board" if choice["task"] == "laser" and choice["view"] == "middle" else choice["view"]


def expected_text(choice: Dict[str, Any], drone: str) -> str:
    d = profiles.read(profiles.FOLDER / "expected.yaml")
    name = label("drone", drone) if drone else ""
    if choice["task"] == "laser":
        e = d["laser"][laser_role(choice)]
        flown = {k: v for k, v in e.items() if k.startswith("drone")}
        q = flown.get(drone)
        if not e:
            text = "先跑模擬：.venv\\Scripts\\python classmate\\laser\\race_bench.py MY L70F -n 100"
        elif q:
            text = f"{name} 實飛 {q['n']} 趟 {span_text(*q['score'])} 秒（{q['done']} 趟到 C、{q['pad']} 趟停上平台）"
        elif flown:
            text = "　".join(f"{label('drone', k)} {span_text(*v['score'])} 秒" for k, v in flown.items())
        else:
            text = f"模擬約 {e['sim']:.0f} 秒（L68 在同一個模擬是 {d['laser_sim_reference']:.0f} 秒），還沒實飛"
        if view_now(choice) == "camera":
            text = "評分修正「關」在這一關還沒實飛，先用模擬看過路線"
        setting = {"mine": "MY"}.get(choice["laser"], VERSIONS[choice["laser"]][:3]) + ({"safe": "S", "fast": "F", "ultra": "U"}[choice["pace"]] if choice["laser"] in PACED_LASERS else "")
    else:
        e = d["laps"].get(choice["task"], {}).get(choice["speed"], {})
        q, (a, b) = e.get(drone), d["views"][choice["view"]]
        if choice["view"] == "middle":
            text = f"模擬：助教用投影算約 {a}、看攝影機畫面算約 {b}"
        elif choice["view"] == "camera":
            text = f"助教看攝影機畫面算約 {b}、用投影算約 {a}"
        elif q:
            text = f"{name} 實飛 {q[2]} 趟 {span_text(q[0], q[1])}；助教若看攝影機畫面算約 {b}"
        elif e:
            text = f"約 {e['sim']}（模擬）" if "sim" in e else "　".join(f"{label('drone', k)} {span_text(v[0], v[1])}" for k, v in e.items())
        elif choice["speed"] == "mine":
            text = "先跑模擬：.venv\\Scripts\\python python\\merge_benchmark.py --speeds mine,fast --views board --n 20"
        else:
            text = "這個形狀還沒飛過"
        setting = label("speeds", choice["speed"]) + ("" if choice["lap"] == "P1" else f" {choice['lap']}")
        if choice["lap"] != "P1":
            s = d["laps_sim"].get(choice["task"], {}).get(choice["speed"])
            flown = d["laps_flown"].get(choice["lap"], {}).get(choice["task"], {}).get(choice["speed"], {})
            flown = {k: v for k, v in flown.items() if not drone or k == drone}
            if choice["view"] == "board":
                text = "　".join(f"{label('drone', k)} 實飛 {v[2]} 趟 {span_text(v[0], v[1])}" for k, v in flown.items()) if flown else f"{choice['lap']} 這個設定還沒實飛"
                if s:
                    text += f"（模擬 {s[profiles.LAPS.index(choice['lap'])]}）"
            else:
                text += "；這個修正很少實飛，先飛一趟確認"
    own = score.history(TASK_TEXT[choice["task"]][:3] if choice["task"] == "laser" else TASK_TEXT[choice["task"]], drone, setting, view_now(choice))
    if own:
        text += f"\n  {'　' * 8}這台電腦的紀錄 {len(own)} 趟：{span_text(min(own), max(own))}"
    return text


def last_result(since: datetime) -> str:
    """Estimated score of the flight that has just ended, also kept in logs/scores.csv."""
    new = [q for q in score.flights()[-3:] if q.name[:15] >= f"{since:%Y%m%d_%H%M%S}"]
    r = score.flight(new[-1]) if new else None
    if r is None:
        return score.NO_LAP if new else "沒有新的飛行紀錄（沒有起飛，或程式中途關閉）"
    score.remember(r)
    return score.text(r)


# ---------------------------------------------------------------- the third course (classmate's program + our versions)
def classmate_python() -> str:
    for py in (CLASSMATE / ".venv", FINAL_DIR / ".venv", FINAL_DIR.parent / "Final" / ".venv"):
        exe = py / "Scripts" / "python.exe"
        if exe.exists():
            return str(exe)
    return PY


def run_classmate(script: str, *args: str) -> int:
    return run(script, *args, cwd=CLASSMATE, python=classmate_python())


def changed(path: Path, action: Any) -> bool:
    """True when the action saved a new file: closing a calibration window without saving does not count."""
    before = path.stat().st_mtime_ns if path.exists() else None
    action()
    return path.exists() and path.stat().st_mtime_ns != before


def calibrate_laser() -> bool:
    align, pad = CLASSMATE / "laser" / "alignment.yaml", CLASSMATE / "laser" / "pad_reference.npz"
    k = ""
    if align.exists():
        k = ask("\n  Enter = 全部重做（相機動過就要選這個）　2 = 只重做平台（相機沒動、只動了平台或護槳）：")
        if k == "q":
            return False
    if k != "2":
        print("""
  【1／2 白板】關掉綠光，飛機移開，平台留著。
  程式會自動辨識紅線、藍塊 B/C、黑塊與鏡頭位置；確認框線貼合後按空白鍵存檔。
  辨識失敗或想改用手動：按 M 切回手動點四角（左上→右上→右下→左下），A 切回自動。（R 重試、Q 放棄）""")
        if not changed(align, lambda: run_classmate("laser/flight.py", "ALIGN")):
            print("\n  白板沒有存檔，校正未完成。")
            return False
    print("""
  【2／2 平台】人離開畫面，點一下影像視窗。
  按 B 拍空平台 → 綠十字要在 H 中心 → 把「關機」的飛機放在 H 正中央 → 人離開畫面按 P。""")
    ok = changed(pad, lambda: run_classmate("laser/pad_survey.py"))
    print("\n  校正完成。" if ok else "\n  平台沒有存檔，校正未完成。")
    return ok


def run_laser(choice: Dict[str, Any], mode: str, drone: str) -> None:
    session = f"{datetime.now():%Y%m%d_%H%M%S}_{drone}"  # stored in config.yaml and summary.json of the flight
    run_classmate("laser/flight.py", mode, laser_role(choice), session, "--view", view_now(choice))


def laser_help(choice: Dict[str, Any]) -> str:
    early = choice["laser"] in PACED_LASERS and choice["pace"] != "safe" or choice["laser"] == "mine"
    return f"""  畫面出現後，點一下影像視窗：
    按 B 學背景 → 看到 H LOCK 和 PAD OK → 人離開畫面 → 按「一次」空白鍵。
  綠光筆看畫面提示：
    ARC 開始         先把光點放在 B 中心
    LIGHT B          照住 B 中心{'；飛機飛到圓弧最後一段，光點就開始往左帶' if early else '不動'}
    GO / Trace to C  從黑塊上方往左，沿左邊白色走廊往下，接到 C
    RETURN ...       回到最後的黃圈再繼續
    LASER OFF        關掉綠光"""


# ---------------------------------------------------------------- the four steps
def calibrate(choice: Dict[str, Any]) -> bool:
    if choice["task"] == "laser":
        return calibrate_laser()
    print("\n  人和飛機離開畫面。線有框對圖形，就點一下影像視窗按空白鍵存檔（Q 放棄）。")
    return changed(FINAL_DIR / "config.yaml", lambda: run("python/auto_calibrate.py", "--video", "camera", "--mode", "theme1"))


def flight_args(choice: Dict[str, Any], *extra: str) -> List[str]:
    args = ["--mode", "theme1", "--speed-preset", choice["speed"], "--view", choice["view"], "--lap", choice["lap"]]
    if choice["drone"] != "auto":
        args += ["--drone", choice["drone"]]
    return [*args, *extra]


def fly(choice: Dict[str, Any], *extra: str) -> str:
    """Returns the estimated score of the flight as text."""
    d = drone_now(choice)
    if not d["drone"]:
        print(f"\n  {d['text']}。請先連上飛機的 Wi-Fi 再試一次。")
        return ""
    print(f"\n  {TASK_TEXT[choice['task']]}｜{d['text']}")
    if choice["task"] == "laser":
        print(f"""  控制器：{setting_text({**choice, 'view': view_now(choice)}, True)}{'（最終版）' if is_final(choice) else '（不是最終版）'}
  把飛機放到起飛點：{launch_text(choice)}（畫面上的黃色十字）。綠光先關掉。
{laser_help(choice)}
  只有危險時才按：L = 降落、E = 立刻斷電。螺旋槳停了按 G 回選單。""")
    else:
        print(f"""  控制器：{setting_text(choice, False)}{'（最終版）' if is_final(choice) else '（不是最終版）'}
  1. 先讓人和飛機離開畫面，再按 Enter（程式會自動校正，約 3 秒）。
  2. 看到畫面後放飛機：{launch_text(choice)}（畫面上的紫色圈）。
  3. 人退開，點一下影像視窗，按「一次」空白鍵。之後不要碰鍵盤，會自動降落。
  4. 降落後畫面會停住並顯示成績，看完按 G 回選單。
     只有危險時才按：L = 降落、E = 立刻斷電。""")
    if ask("\n  準備好按 Enter（輸入 q 取消）：") == "q":
        return ""
    begin = datetime.now()
    if choice["task"] == "laser":
        run_laser(choice, "LIVE", d["drone"])
    else:
        run("python/main.py", *flight_args(choice, "--live", "--video", "camera", "--auto-calibrate", *extra))
    result = last_result(begin)
    if result:
        print(f"\n{'=' * 72}\n  ★ 這趟估計：{result}\n{'=' * 72}")
    return result


def simulate(choice: Dict[str, Any]) -> None:
    if choice["task"] == "laser":
        print(f"\n  真飛機不會動，請先把它移開。需要真的綠光筆。\n{laser_help(choice)}")
        run_laser(choice, "SIM", "sim")
        return
    print("\n  圖形： Enter = 用現場攝影機的畫面（最能確認抓線對不對）")
    print("  c 圓  s 方  t 三角  r 長方  d 菱形  p 五邊  h 六邊  8 八邊  e 橢圓  x 星形  l L 形")
    k = ask("  選擇：")
    video = f"synthetic_{FIGURES[k]}" if k in FIGURES else "camera"
    print("  視窗出現後按一次空白鍵開始，真飛機不會動。")
    run("python/main.py", *flight_args(choice, "--dry-run", "--video", video, *(["--auto-calibrate"] if video == "camera" else [])))


def check_drone(choice: Dict[str, Any]) -> bool:
    from config_loader import load_config
    from tello_driver import TelloUDPDriver

    print(f"\n  {drone_now(choice)['text']}")
    drv = TelloUDPDriver(load_config(None))
    ready = False
    try:
        ok = drv.connect()
        st = drv.get_state()
        bat = int(st.get("bat", 0) or 0)
        ready = bool(ok) and bat >= MIN_BATTERY
        _CHECK.update(wifi=drone_now(choice, fresh=False)["wifi"], bat=bat if ok else None)
        print(f"  連線正常｜電量 {bat} %｜溫度 {st.get('temph', '?')} °C" if ok else "  連線失敗。")
        if ok and not ready:
            print(f"  電量偏低，請換一顆電池（{MIN_BATTERY} % 以下不建議飛計時賽）。")
        if not ok:
            print("  請確認飛機已開機（燈號閃黃）、電腦連上 TELLO-xxxxxx，而且同時只開一台飛機。")
    except Exception as exc:  # noqa: BLE001
        print(f"  連線失敗：{exc}")
    finally:
        drv.close()
    return ready


def warm_up(choice: Dict[str, Any]) -> None:
    d = drone_now(choice)
    if not d["wifi"]:
        print(f"\n  {d['text']}。請先連上飛機的 Wi-Fi 再試一次。")
        return
    print(f"""
  暖機起降｜{d['text']}
  飛機會真的起飛：升到約 85 cm，停 1 秒就降落，不會循跡。
  放在平坦的地上，周圍 1 公尺內不要有人。""")
    if ask("\n  準備好按 Enter（輸入 q 取消）：") != "q":
        run("python/warm_up.py")


# ---------------------------------------------------------------- report data and tools
def on_figure(choice: Dict[str, Any]) -> bool:
    if choice["task"] != "laser":
        return True
    print("\n  這項是給圓形、方形用的。請先按 0 換關卡，並把相機對到那塊板子。")
    return False


def experiment(choice: Dict[str, Any]) -> None:
    ex = profiles.read(profiles.FOLDER / "experiments.yaml")
    names = list(ex)
    print("\n  報告用的對照實驗：每次只改控制器的一個部分，用「安全」速度飛一圈。")
    for n, k in enumerate(names):
        print(f"    {n}  {ex[k]['label']}")
    k = ask("  選擇（Enter 取消）：")
    if k.isdigit() and int(k) < len(names):
        fly({**choice, "speed": "safe"}, "--experiment", names[int(k)])


def choose_task(choice: Dict[str, Any]) -> bool:
    """False = quit."""
    while True:
        os.system("cls")
        print(f"""========================================================================
  Tello 期末專題　合併版
========================================================================
  要飛哪一關？

    1  圓形　　　　　　　最終版 {setting_text(FINAL['circle'], False)}
    2  方形　　　　　　　最終版 {setting_text(FINAL['square'], False)}
    3  第三關（綠光筆）　最終版 {setting_text(FINAL['laser'], True)}
    4  其他形狀（三角、多邊形…）

    Enter = 上次的「{TASK_TEXT[choice['task']]}」　　Q = 離開
------------------------------------------------------------------------""")
        k = ask("  請輸入：")
        if k == "q":
            return False
        if k == "" or k in TASKS:
            choice["speed_of"][choice["task"]] = choice["speed"]      # every figure keeps its own speed
            choice["task"] = TASKS.get(k, choice["task"])
            best = FINAL[choice["task"]]
            choice["speed"] = choice["speed_of"].get(choice["task"]) or best.get("speed", choice["speed"])
            save_choice(choice)
            return True


def options(names: Dict[str, str], now: str) -> str:
    """All choices in one line, the present one in brackets and inverted."""
    return "  ".join(f"\x1b[7m[{t}]\x1b[0m" if k == now else f" {t} " for k, t in names.items())


def settings(choice: Dict[str, Any]) -> List[Tuple[str, str]]:
    if choice["task"] == "laser":
        two, names = {k: VIEW_SHORT[k] for k in ("board", "camera")}, names_of("laser", VERSIONS)
        return [("C  控制器", options({k: t for k, t in names.items() if k not in OLDER}, choice["laser"])),
                ("較早的版本", options({k: names[k] for k in OLDER}, choice["laser"])),
                ("", VERSION_TEXT[choice["laser"]]),
                ("S  速度", options(PACES, choice["pace"]) if choice["laser"] in PACED_LASERS else
                 "由 profiles/my_laser.yaml 決定" if choice["laser"] == "mine" else "固定，和 12/25 實飛時一樣（L69～L71 才能換）"),
                ("V  評分修正", options(two, view_now(choice)))]
    return [("C  控制器", options(names_of("lap", LAPS), choice["lap"])),
            ("", str(LAP_FILE[choice["lap"]]["note"])),
            ("S  速度", options({k: label("speeds", k) for k in profiles.SPEEDS}, choice["speed"])),
            ("V  評分修正", options(VIEW_SHORT, choice["view"]))]


def show(choice: Dict[str, Any], drone: Dict[str, str], done: Dict[str, bool], step: str, news: str = "") -> None:
    mark = {k: "✓" if done.get(k) else " " for k in STEPS}
    point = {k: "→" if k == step else "  " for k in STEPS}
    bat = f"｜檢查時電量 {_CHECK['bat']} %" if _CHECK["bat"] is not None and _CHECK["wifi"] == drone["wifi"] and drone["wifi"] else ""
    lines = [*settings(choice), ("預期得分", expected_text(choice, drone["drone"])), ("起飛點", launch_text(choice))]
    bar = "\n".join(f"  {name if name[1:2] == ' ' else '   ' + name}{'　' * (6 - sum(ord(c) > 255 for c in name))}{text}" for name, text in lines)
    state = "★ 目前是最終版設定" if is_final(choice) else f"▲ 目前不是最終版。按 R 換回：{setting_text(FINAL[choice['task']], choice['task'] == 'laser')}"
    os.system("cls")
    print(f"""========================================================================
  【{TASK_TEXT[choice['task']]}】 {drone['text']}{bat}
  {state}
------------------------------------------------------------------------
{bar}
========================================================================
  {point['1']} 1  校正 {mark['1']}
  {point['2']} 2  檢查飛機 {mark['2']}
     W  暖機起降（剛開機或剛換電池，一定要先做一次）
     3  模擬（可跳過，真飛機不會動）
  {point['4']} 4  實飛

  Enter = 下一步：{STEPS[step]}
------------------------------------------------------------------------
  R 最終版設定　　0 換關卡　　9 報告與更多功能　　Q 離開
------------------------------------------------------------------------""")
    if news:
        print(f"  ★ {news}")
    if not plugged_in():
        print("  ★ 筆電沒有插電：程式會變慢，飛行會變差。請先插電。")


def show_more() -> str:
    os.system("cls")
    print("""========================================================================
  報告與更多功能
========================================================================
  報告數據（圓形、方形）
    5  步階試飛：自動比較 10 組 P／PD／PID（約 80 秒）
    6  對照實驗：拿掉前饋、延遲補償、Kd…再飛一圈
    7  重做所有報告圖表與總表
  無人機
    M  用最近的實飛更新無人機模型
    D  手動指定無人機（平常看 Wi-Fi 自動判斷）
  其他程式
    T  同學的原版選單（圓形、方形、第三關）
    O  舊版選單（手動校正、選相機、MATLAB）
    P  最近 15 趟實飛的估計成績

  Enter = 返回
------------------------------------------------------------------------""")
    return ask("  請輸入：")


def main() -> None:
    first = not profiles.CHOICE_FILE.exists()
    choice = load_choice()
    if first:                                 # new computer: start every course with the final version
        choice["speed"] = ""
    if not choose_task(choice):
        return
    calibrated = False
    news, fresh = "", True
    checked = ""  # Wi-Fi name of the drone that passed the check: another drone has to be checked again
    while True:
        drone = drone_now(choice, fresh)
        done = {"1": calibrated, "2": bool(checked) and checked == drone["wifi"]}
        step = next((k for k in ("1", "2") if not done[k]), "4")
        show(choice, drone, done, step, news)
        news, fresh = "", True
        k = ask("  請輸入：") or step
        if k == "9":
            k = show_more()
        if k == "q":
            return
        if k == "0":
            old = choice["task"]
            if not choose_task(choice):
                return
            calibrated = calibrated and choice["task"] == old  # another board: the camera moves
        elif k == "r":
            choice.update(FINAL[choice["task"]])
            news, fresh = f"已套用最終版：{setting_text(choice, choice['task'] == 'laser')}", False
        elif k == "c" and choice["task"] == "laser":
            names = list(VERSIONS)
            choice["laser"] = names[(names.index(choice["laser"]) + 1) % len(names)]
            news, fresh = f"已改成：控制器 {VERSIONS[choice['laser']]}", False
        elif k == "c":
            names = list(LAPS)
            choice["lap"] = names[(names.index(choice["lap"]) + 1) % len(names)]
            news, fresh = f"已改成：控制器 {LAPS[choice['lap']]}。起飛點：{launch_text(choice)}", False
        elif k == "s" and choice["task"] == "laser":
            if choice["laser"] in PACED_LASERS:
                names = list(PACES)
                choice["pace"] = names[(names.index(choice["pace"]) + 1) % len(names)]
                news = f"已改成：速度「{PACES[choice['pace']]}」"
            else:
                news = f"「{VERSIONS[choice['laser']]}」的速度是固定的。要換速度，先按 C 選 L69、L70 或 L71"
            fresh = False
        elif k == "s":
            choice["speed"] = profiles.SPEEDS[(profiles.SPEEDS.index(choice["speed"]) + 1) % len(profiles.SPEEDS)]
            news, fresh = f"已改成：速度「{label('speeds', choice['speed'])}」", False
        elif k == "v":
            names = ["board", "camera"] if choice["task"] == "laser" else list(VIEW_SHORT)
            choice["view"] = names[(names.index(view_now(choice)) + 1) % len(names)]
            news, fresh = f"已改成：評分修正 {VIEW_SHORT[choice['view']]}。起飛點也變了：{launch_text(choice)}", False
        elif k == "d":
            q = ask("\n  1 = 一號機、2 = 二號機、Enter = 依 Wi-Fi 自動判斷：")
            choice["drone"] = {"1": "drone1", "2": "drone2"}.get(q, "auto")
        elif k == "1":
            calibrated = calibrate(choice)
        elif k == "2":
            checked = drone_now(choice)["wifi"] if check_drone(choice) else ""
            if checked:
                print("  剛開機或剛換電池的話，回選單後先按 W 暖機一次，正式起飛才不會卡住。")
        elif k == "w":
            warm_up(choice)
        elif k == "3":
            simulate(choice)
        elif k == "4":
            result = fly(choice)
            news = f"上一趟估計：{result}" if result else ""
        elif k == "5":
            if on_figure(choice):
                fly({**choice, "speed": "safe"}, "--step-test")
        elif k == "6":
            if on_figure(choice):
                experiment(choice)
        elif k == "7":
            run("python/flight_report.py", "--all")
        elif k == "m":
            run("python/fit_tello_model.py", "--profiles")
        elif k == "p":
            run("python/score.py", "--table", "-n", "15")
        elif k == "t":
            run_classmate("python/field_session.py")
        elif k == "o":
            subprocess.run(["cmd", "/c", "archive\\old_menu.bat"], cwd=str(FINAL_DIR))
        save_choice(choice)
        if k in tuple("1234567mptw"):
            ask("\n  按 Enter 回選單…")


if __name__ == "__main__":
    main()
