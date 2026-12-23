"""Single menu for C/S releases and the experimental T course."""
from datetime import datetime
import subprocess
import sys

from config_loader import FINAL_DIR
from field_profile import CONFIGS, ROLES


SETUP = {
    "1": ("StreamCam preview / select", "camera_preview.py"),
    "2": ("Automatic calibration (ROI, scale, red, light)", "auto_calibrate.py", "--video", "camera"),
    "3": ("Manual ROI", "calibrate_roi.py", "--video", "camera"),
    "4": ("Manual scale (150 cm diameter or side)", "calibrate_scale.py", "--video", "camera"),
    "5": ("Manual red HSV", "calibrate_hsv.py", "--video", "camera"),
    "6": ("Tello ground link check (no takeoff)", "ground_check.py"),
}


def command_for(choice, session, shape="circle"):
    if shape not in ROLES:
        return None
    prefix = [sys.executable, "-B", "-u"]
    choice = choice.strip().lower()
    if choice in SETUP:
        _, script, *options = SETUP[choice]
        if choice != "6":
            options.extend(["--config", CONFIGS[shape]])
        return [*prefix, "python/" + script, *options]
    parts = choice.split()
    if len(parts) != 2 or parts[0] not in ("sim", "live") or parts[1] not in ROLES[shape]:
        return None
    return [*prefix, "python/main.py", parts[0].upper(), parts[1], "--session-id", session, "--shape", shape]


def show_menu(shape, session):
    print(f"\nR423  |  {shape.upper()}  |  Session {session}  |  {CONFIGS[shape]}")
    for key, (label, *_) in SETUP.items():
        print(f"  {key}  {label}")
    print("\n                 Simulation         Tello")
    for role, code in ROLES[shape].items():
        print(f"  {role:<8} {code:<5} SIM {role:<12} LIVE {role}")
    offset = 50 if shape == "circle" else 75
    print(f"Body centre {offset} cm RIGHT of board centre, 65 cm from board, nose toward board.")
    print("Learn background with the frame clear. Place drone at WAIT_START. SPACE once.")
    print("L land | Q / ESC land and exit | E emergency motor cut")
    print("Check landing, stopped motors and conditions before selecting another run.")


def main():
    session = datetime.now().strftime("%Y%m%d_%H%M%S")
    shapes = {"c": "circle", "s": "square"}
    laser = FINAL_DIR / "laser" / "session.py"
    shape = None
    while True:
        try:
            if shape is None:
                prompt = "C Circle (R10/R8) | S Square (S16/S18) | Q quit"
            else:
                prompt = f"{shape.upper()} | 1-6 / SIM or LIVE + official or backup / C / S / Q"
            if laser.is_file():
                prompt += " | T Laser"
            choice = input("\n" + prompt + " > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return
        if choice == "q":
            return
        if choice == "t" and laser.is_file():
            subprocess.run([sys.executable, "-B", "-u", str(laser), session], cwd=laser.parent)
            shape = None
            continue
        if choice in shapes:
            shape = shapes[choice]
            show_menu(shape, session)
            continue
        cmd = command_for(choice, session, shape)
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
        show_menu(shape, session)


if __name__ == "__main__":
    main()
