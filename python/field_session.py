"""Single menu for circle setup and one manually selected run at a time."""
from datetime import datetime
import subprocess
import sys

from config_loader import FINAL_DIR
from field_profile import PROFILES


SETUP = {
    "1": ("StreamCam preview / select", "camera_preview.py"),
    "2": ("Automatic calibration (ROI, scale, red, light)", "auto_calibrate.py", "--video", "camera"),
    "3": ("Manual ROI", "calibrate_roi.py", "--video", "camera"),
    "4": ("Manual scale (150 cm diameter)", "calibrate_scale.py", "--video", "camera"),
    "5": ("Manual red HSV", "calibrate_hsv.py", "--video", "camera"),
    "6": ("Tello ground link check (no takeoff)", "ground_check.py"),
}


def command_for(choice, session):
    prefix = [sys.executable, "-B", "-u"]
    choice = choice.strip().lower()
    if choice in SETUP:
        _, script, *options = SETUP[choice]
        return [*prefix, "python/" + script, *options]
    parts = choice.split()
    if len(parts) != 2 or parts[0] not in ("sim", "live") or parts[1] not in PROFILES:
        return None
    return [*prefix, "python/main.py", parts[0].upper(), parts[1], "--session-id", session]


def main():
    session = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"\nR423  |  Circle  |  Session {session}")
    print("Setup")
    for key, (label, *_) in SETUP.items():
        print(f"  {key}  {label}")
    print("\n                 Simulation         Tello")
    for role, code in PROFILES.items():
        print(f"  {role:<8} {code:<5} SIM {role:<12} LIVE {role}")
    print("Place the body centre 50 cm RIGHT facing the board, gap 65 cm.")
    print("Circle: cyan = board, gold = flight image. Check margins and floor in SIM.")
    print("\nSIM uses the camera when available. LIVE requires the camera and Tello.")
    print("Keep the frame clear during background learning. SPACE once in the HUD.")
    print("L land | Q / ESC land and exit | E emergency motor cut")
    print("Confirm landing and stopped motors before each new selection. Q quits.")
    while True:
        try:
            choice = input("\n1-6 / SIM official / SIM backup / LIVE official / LIVE backup / Q > ")
        except (EOFError, KeyboardInterrupt):
            return
        if choice.strip().lower() == "q":
            return
        cmd = command_for(choice, session)
        if cmd is None:
            print("Invalid selection. No run started.")
            continue
        try:
            result = subprocess.run(cmd, cwd=FINAL_DIR)
        except KeyboardInterrupt:
            print("Interrupted. Check the aircraft before leaving the session.")
            return
        if result.returncode:
            print(f"Process exited with code {result.returncode}. Check the message above.")


if __name__ == "__main__":
    main()
