"""Standalone Tello Wi-Fi Diagnostic & Low-Latency RC / Step Control Test (No Camera Needed)."""

import socket
import subprocess
import sys
import time
import msvcrt

from config_loader import load_config
from tello_driver import TelloUDPDriver


def diagnose_network(tello_ip: str = "192.168.10.1") -> bool:
    print("========================================================")
    print(" 1. 檢查電腦網路與 Tello Wi-Fi 連線狀態")
    print("========================================================")
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.connect((tello_ip, 8889))
        src_ip = probe.getsockname()[0]
        probe.close()
    except OSError as exc:
        print(f"[錯誤] 無法建立網路路由至 {tello_ip}: {exc}")
        return False

    print(f"電腦前往 {tello_ip} 的本機 IP：{src_ip}")
    if not src_ip.startswith("192.168.10."):
        print("\n[問題找到了！] 你的電腦目前【沒有】連在 Tello 的 Wi-Fi 網段 (192.168.10.x)！")
        print("-> 請點右下角 Wi-Fi，連接 TELLO-xxxxxx（通常會顯示『無網際網路，開啟』）。")
        print("-> 注意：Windows 常會因為沒有網路而自動跳回原本家裡/學校 Wi-Fi，請先把常用 Wi-Fi 的『自動連線』取消勾選。")
        return False

    print(f"正在 Ping {tello_ip} ...")
    res = subprocess.run(["ping", "-n", "2", "-w", "1000", tello_ip], capture_output=True, text=True)
    if res.returncode != 0:
        print(f"[失敗] Ping {tello_ip} 不通！請確認無人機電源已開、電池有電，或長按電源鍵 5 秒重置 Wi-Fi。")
        return False
    print(f"[OK] Ping {tello_ip} 成功！網路層暢通。")
    return True


def main() -> None:
    cfg = load_config()
    tello_ip = str(cfg["drone"].get("ip", "192.168.10.1"))

    if not diagnose_network(tello_ip):
        print("\n請先解決上方網路連線問題後再執行一次！")
        sys.exit(1)

    print("\n========================================================")
    print(" 2. 嘗試 Tello SDK UDP 握手與延遲測試 (Port 8889 / 8890)")
    print("========================================================")
    driver = TelloUDPDriver(cfg)
    if not driver.connect():
        print("\n[連線失敗] Ping 通但收不到 SDK 回應，請檢查 Windows 防火牆是否允許 python.exe！")
        driver.close()
        sys.exit(1)

    t0 = time.perf_counter()
    sdk_ver = driver._send_command("sdk?", wait_timeout=1.5)
    rtt_ms = (time.perf_counter() - t0) * 1000.0
    state = driver.get_state()
    print(f"[成功！] 已連上 Tello！電量 = {state.get('bat', '--')}% | SDK = {sdk_ver} | UDP RTT = {rtt_ms:.1f} ms")

    print("\n========================================================")
    print(" 3. 即時低延遲 RC 遙控測試 (焦點留在本視窗)")
    print("========================================================")
    print("  [M] 切換模式：目前預設 = RC 即時連發 (無延遲，與主程式飛控相同)")
    print("               可切換為 STEP 定距指令 (up/left 25cm，會等飛行結束才回 ok)")
    print("  [T] 起飛 (takeoff)         [L] 降落 (land)")
    print("  [W / S] 上升 / 下降        [A / D] 左移 / 右移")
    print("  [I / K] 前進 / 後退        [J / U] 左轉 / 右轉")
    print("  [空白鍵] 立刻煞車懸停 rc 0 0 0 0")
    print("  [E] 緊急停槳 (emergency)   [B] 查詢電量與高度   [Q] 降落並離開")
    print("========================================================")

    rc_mode = True
    rc_power = 35
    rc_hold_until = 0.0
    active_rc = (0, 0, 0, 0)

    try:
        last_rc_send = 0.0
        last_keepalive = time.time()
        while True:
            now = time.perf_counter()
            if msvcrt.kbhit():
                ch = msvcrt.getwch().lower()
                if ch == "m":
                    rc_mode = not rc_mode
                    driver.send_rc(0, 0, 0, 0)
                    active_rc = (0, 0, 0, 0)
                    print(f"[模式切換] 目前模式：{'RC 即時無阻尼搖桿 (低延遲)' if rc_mode else 'STEP 阻塞式定距指令 (高延遲)'}")
                elif ch == "t":
                    driver.takeoff()
                elif ch == "l":
                    active_rc = (0, 0, 0, 0)
                    driver.land()
                elif ch == "e":
                    active_rc = (0, 0, 0, 0)
                    driver.emergency()
                elif ch == " ":
                    active_rc = (0, 0, 0, 0)
                    driver.send_rc(0, 0, 0, 0)
                    print("-> 煞車懸停 rc 0 0 0 0")
                elif ch == "b":
                    st = driver.get_state()
                    print(f"狀態 -> 電量={st.get('bat')}% | 高度={st.get('h')}cm | ToF={st.get('tof')}cm")
                elif ch == "q":
                    break
                elif rc_mode:
                    rc_map = {
                        "w": (0, 0, rc_power, 0),
                        "s": (0, 0, -rc_power, 0),
                        "a": (-rc_power, 0, 0, 0),
                        "d": (rc_power, 0, 0, 0),
                        "i": (0, rc_power, 0, 0),
                        "k": (0, -rc_power, 0, 0),
                        "j": (0, 0, 0, -rc_power),
                        "u": (0, 0, 0, rc_power),
                    }
                    if ch in rc_map:
                        active_rc = rc_map[ch]
                        rc_hold_until = now + 0.35
                        driver.send_rc(*active_rc)
                        print(f"-> rc {active_rc[0]} {active_rc[1]} {active_rc[2]} {active_rc[3]}")
                else:
                    step_map = {
                        "w": "up 25",
                        "s": "down 25",
                        "a": "left 25",
                        "d": "right 25",
                        "i": "forward 25",
                        "k": "back 25",
                        "j": "ccw 30",
                        "u": "cw 30",
                    }
                    if ch in step_map:
                        cmd = step_map[ch]
                        print(f"-> {cmd}: {driver._send_command(cmd, 4.0)}")

            # Stream RC at ~25 Hz and auto-center when key pulse expires
            if rc_mode and driver.is_flying:
                if now > rc_hold_until and active_rc != (0, 0, 0, 0):
                    active_rc = (0, 0, 0, 0)
                    driver.send_rc(0, 0, 0, 0)
                if now - last_rc_send >= 0.04:
                    driver.send_rc(*active_rc)
                    last_rc_send = now

            if driver.is_flying and (time.time() - last_keepalive > 8.0):
                driver._send_command("battery?", 1.0)
                last_keepalive = time.time()
            time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        driver.close()
        print("已安全關閉連線。")


if __name__ == "__main__":
    main()
