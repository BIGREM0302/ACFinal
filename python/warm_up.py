"""Short take-off and landing after a battery change, before the flight that counts.

On 2026-12-25 14 of the 15 slow take-offs (4-9 s until the drone obeyed instead of 3.5 s) were the first flight after
switching on. The drone rises to about 85 cm, hovers for a second and lands; nothing is controlled by the camera.
"""

from __future__ import annotations

import sys
import time

from config_loader import load_config
from tello_driver import TelloUDPDriver


def main() -> int:
    cfg = load_config(None)
    drv = TelloUDPDriver(cfg)
    try:
        if not drv.connect():
            print("  連線失敗，沒有起飛。")
            return 1
        bat = int(drv.get_state().get("bat", 0) or 0)
        if bat < int(cfg["drone"].get("min_battery_pct", 20)):
            print(f"  電量只有 {bat} %，沒有起飛。")
            return 1
        print(f"  電量 {bat} %。起飛中，請不要靠近（危險時按 Ctrl+C 會降落）...")
        t0 = time.perf_counter()
        ok = drv.takeoff()
        waited = time.perf_counter() - t0
        if ok:
            until = time.perf_counter() + 1.0
            while time.perf_counter() < until:
                drv.send_rc(0, 0, 0, 0)
                time.sleep(0.05)
        landed = drv.land()      # also after a failed take-off: it may still rise late
        if ok:
            print(f"  暖機完成：起飛花了 {waited:.1f} 秒（正常約 3.5 秒）。" + ("" if landed else " 請確認飛機已落地！"))
        else:
            print("  飛機沒有起飛。請重插電池、等飛機降溫，再試一次。")
        return 0 if ok and landed else 1
    except KeyboardInterrupt:
        drv.land()
        return 1
    finally:
        drv.close()


if __name__ == "__main__":
    sys.exit(main())
