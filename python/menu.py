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
from config_loader import FINAL_DIR

PY = sys.executable
CLASSMATE = FINAL_DIR / "classmate"
FIGURES = {"c": "circle", "s": "square", "t": "triangle", "r": "rectangle", "p": "pentagon", "h": "hexagon", "8": "octagon", "e": "ellipse", "x": "star", "l": "lshape", "d": "diamond"}
VIEW_TEXT = {"board": "開（投影到板子，飛機看起來在白線外側）", "camera": "關（直接看攝影機畫面，飛機壓在白線上）"}
TASKS = {"1": "circle", "2": "square", "3": "laser", "4": "other"}
TASK_TEXT = {"circle": "圓形", "square": "方形", "laser": "第三關（綠光筆）", "other": "其他形狀"}
STEPS = {"1": "校正", "2": "檢查飛機", "4": "實飛"}
VERSIONS = {"new": "L68 新版（距離修正）", "previous": "L66 上一版", "official": "L63 同學正式版", "backup": "L65 同學備用版"}
VIEW_SHORT = {"board": "開（投影到板子）", "camera": "關（看攝影機畫面）"}
LAUNCH_CM = {("circle", "board"): 58, ("circle", "camera"): 46, ("square", "board"): 75, ("square", "camera"): 64}
MIN_BATTERY = 40
WIFI_FRESH_S = 60.0  # S and V must answer at once, asking Windows for the Wi-Fi takes a while
_NET: Dict[str, Any] = {"t": -1e9, "names": []}
_CHECK: Dict[str, Any] = {"wifi": "", "bat": None}


def load_choice() -> Dict[str, Any]:
    return {"view": "board", "speed": "safe", "drone": "auto", "task": "circle", "laser": "new", **profiles.read(profiles.CHOICE_FILE)}


def save_choice(c: Dict[str, Any]) -> None:
    with profiles.CHOICE_FILE.open("w", encoding="utf-8") as f:
        yaml.safe_dump(c, f, allow_unicode=True, sort_keys=False)


def label(kind: str, name: str) -> str:
    if kind == "drone":
        return str(profiles.read(profiles.FOLDER / f"{name}.yaml").get("label", name))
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
        return "A 中線往左 2 cm、離板 72 cm、機頭朝板"
    cm = LAUNCH_CM.get((choice["task"], choice["view"]))
    return (f"中線往右 {cm} cm" if cm else "左右位置看畫面上的紫色圈") + "、離板 65 cm、機頭朝板"


# ---------------------------------------------------------------- the third course (classmate's program + versions L66 and L68)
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
  依序用滑鼠點白板的 左上 → 右上 → 右下 → 左下，再按空白鍵存檔。（R 重點、Q 放棄）""")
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
    run_classmate("laser/flight.py", mode, choice["laser"], session)


LASER_HELP = """  畫面出現後，點一下影像視窗：
    按 B 學背景 → 看到 H LOCK 和 PAD OK → 人離開畫面 → 按「一次」空白鍵。
  綠光筆看畫面提示：
    LIGHT B          照住 B 中心不動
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
    args = ["--mode", "theme1", "--speed-preset", choice["speed"], "--view", choice["view"]]
    if choice["drone"] != "auto":
        args += ["--drone", choice["drone"]]
    return [*args, *extra]


def fly(choice: Dict[str, Any], *extra: str) -> None:
    d = drone_now(choice)
    if not d["drone"]:
        print(f"\n  {d['text']}。請先連上飛機的 Wi-Fi 再試一次。")
        return
    print(f"\n  {TASK_TEXT[choice['task']]}｜{d['text']}")
    if choice["task"] == "laser":
        print(f"""  版本：{VERSIONS[choice['laser']]}
  把飛機放到起飛點：{launch_text(choice)}。綠光先關掉。
{LASER_HELP}
  只有危險時才按：L = 降落、E = 立刻斷電。螺旋槳停了按 G 回選單。""")
    else:
        print(f"""  速度：{label('speeds', choice['speed'])}｜評分修正：{VIEW_TEXT[choice['view']]}
  1. 先讓人和飛機離開畫面，再按 Enter（程式會自動校正，約 3 秒）。
  2. 看到畫面後放飛機：{launch_text(choice)}（畫面上的紫色圈）。
  3. 人退開，點一下影像視窗，按「一次」空白鍵。之後不要碰鍵盤，會自動降落。
     只有危險時才按：L = 降落、E = 立刻斷電。""")
    if ask("\n  準備好按 Enter（輸入 q 取消）：") == "q":
        return
    if choice["task"] == "laser":
        run_laser(choice, "LIVE", d["drone"])
    else:
        run("python/main.py", *flight_args(choice, "--live", "--video", "camera", "--auto-calibrate", *extra))


def simulate(choice: Dict[str, Any]) -> None:
    if choice["task"] == "laser":
        print(f"\n  真飛機不會動，請先把它移開。需要真的綠光筆。\n{LASER_HELP}")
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

    1  圓形
    2  方形
    3  第三關（綠光筆）
    4  其他形狀（三角、多邊形…）

    Enter = 上次的「{TASK_TEXT[choice['task']]}」　　Q = 離開
------------------------------------------------------------------------""")
        k = ask("  請輸入：")
        if k == "q":
            return False
        if k == "" or k in TASKS:
            choice["task"] = TASKS.get(k, choice["task"])
            save_choice(choice)
            return True


def options(names: Dict[str, str], now: str) -> str:
    """All choices in one line, the present one in brackets and inverted."""
    return "  ".join(f"\x1b[7m[{t}]\x1b[0m" if k == now else f" {t} " for k, t in names.items())


def settings(choice: Dict[str, Any]) -> List[Tuple[str, str]]:
    if choice["task"] == "laser":
        return [("S  版本", options(VERSIONS, choice["laser"]))]
    return [("S  速度", options({k: label("speeds", k) for k in profiles.SPEEDS}, choice["speed"])),
            ("V  評分修正", options(VIEW_SHORT, choice["view"]))]


def show(choice: Dict[str, Any], drone: Dict[str, str], done: Dict[str, bool], step: str, news: str = "") -> None:
    mark = {k: "✓" if done.get(k) else " " for k in STEPS}
    point = {k: "→" if k == step else "  " for k in STEPS}
    bat = f"｜檢查時電量 {_CHECK['bat']} %" if _CHECK["bat"] is not None and _CHECK["wifi"] == drone["wifi"] and drone["wifi"] else ""
    bar = "\n".join(f"  {name}{'　' * (6 - sum(ord(c) > 255 for c in name))}{text}" for name, text in settings(choice))
    os.system("cls")
    print(f"""========================================================================
  【{TASK_TEXT[choice['task']]}】 {drone['text']}{bat}
------------------------------------------------------------------------
{bar}
  起飛點　　　　 {launch_text(choice)}
========================================================================
  {point['1']} 1  校正 {mark['1']}
  {point['2']} 2  檢查飛機 {mark['2']}
     W  暖機起降（剛開機或剛換電池時做一次）
     3  模擬（可跳過，真飛機不會動）
  {point['4']} 4  實飛

  Enter = 下一步：{STEPS[step]}
------------------------------------------------------------------------
  0 換關卡　　9 報告與更多功能　　Q 離開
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
    R  重新整理

  Enter = 返回
------------------------------------------------------------------------""")
    return ask("  請輸入：")


def main() -> None:
    choice = load_choice()
    if choice["laser"] not in VERSIONS:
        choice["laser"] = "new"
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
        elif k == "s" and choice["task"] == "laser":
            names = list(VERSIONS)
            choice["laser"] = names[(names.index(choice["laser"]) + 1) % len(names)]
            news, fresh = f"已改成：版本 {VERSIONS[choice['laser']]}", False
        elif k == "s":
            choice["speed"] = profiles.SPEEDS[(profiles.SPEEDS.index(choice["speed"]) + 1) % len(profiles.SPEEDS)]
            news, fresh = f"已改成：速度「{label('speeds', choice['speed'])}」", False
        elif k == "v" and choice["task"] != "laser":
            choice["view"] = "camera" if choice["view"] == "board" else "board"
            news, fresh = f"已改成：評分修正 {VIEW_SHORT[choice['view']]}", False
            if choice["task"] in ("circle", "square"):
                news += f"。起飛點也變了：中線往右 {LAUNCH_CM[(choice['task'], choice['view'])]} cm"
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
            fly(choice)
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
        elif k == "t":
            run_classmate("python/field_session.py")
        elif k == "o":
            subprocess.run(["cmd", "/c", "archive\\old_menu.bat"], cwd=str(FINAL_DIR))
        save_choice(choice)
        if k in tuple("1234567mtw"):
            ask("\n  按 Enter 回選單…")


if __name__ == "__main__":
    main()
