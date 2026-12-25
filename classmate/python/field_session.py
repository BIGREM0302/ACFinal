"""Single menu for the three released courses."""
from datetime import datetime
import subprocess
import sys

from config_loader import FINAL_DIR
from field_profile import CONFIGS, ROLES, LASER_PROFILES

ALL_ROLES = {**ROLES, "laser": LASER_PROFILES}
SHAPES = {"c": "circle", "s": "square", "t": "laser"}


SETUP = {
    "1": ("StreamCam preview / select", "camera_preview.py"),
    "2": ("Automatic calibration (ROI, scale, red, light)", "auto_calibrate.py", "--video", "camera"),
    "3": ("Manual ROI", "calibrate_roi.py", "--video", "camera"),
    "4": ("Manual scale (150 cm diameter or side)", "calibrate_scale.py", "--video", "camera"),
    "5": ("Manual red HSV", "calibrate_hsv.py", "--video", "camera"),
    "6": ("Tello ground link check (no takeoff)", "ground_check.py"),
}


def command_for(choice, session, shape="circle"):
    if shape not in ALL_ROLES:
        return None
    prefix = [sys.executable, "-B", "-u"]
    choice = choice.strip().lower()
    if shape == "laser" and choice in SETUP and choice != "6":
        if choice == "1":
            return [*prefix, "laser/flight.py", "ALIGN"]
        if choice == "2":
            return [*prefix, "laser/pad_survey.py"]
        return None
    if choice in SETUP:
        _, script, *options = SETUP[choice]
        if choice != "6":
            options.extend(["--config", CONFIGS[shape]])
        return [*prefix, "python/" + script, *options]
    parts = choice.split()
    if len(parts) != 2 or parts[0] not in ("sim", "live") or parts[1] not in ALL_ROLES[shape]:
        return None
    if shape == "laser":
        return [*prefix, "laser/flight.py", parts[0].upper(), parts[1], session]
    return [*prefix, "python/main.py", parts[0].upper(), parts[1], "--session-id", session, "--shape", shape]


def show_menu(shape, session):
    config = CONFIGS.get(shape, "laser/laser.yaml")
    print(f"\nR423  |  {shape.upper()}  |  Session {session}  |  {config}")
    if shape == "laser":
        print("  1  Select StreamCam and align board corners")
        print("  2  Survey H pad (B empty, P powered-off drone centred on H)")
        print("  6 ", SETUP["6"][0])
    else:
        for key, (label, *_) in SETUP.items():
            print(f"  {key}  {label}")
    print("\n                 Simulation         Tello")
    for role, code in ALL_ROLES[shape].items():
        print(f"  {role:<8} {code:<5} SIM {role:<12} LIVE {role}")
    if shape == "laser":
        print("Nose toward board. Start 2 cm LEFT of A, 72 cm from board. Pad centre 65 cm from board.")
        print("Press B with laser off and H empty. SIM needs a real green spot. LIVE may park at A before B.")
        print("Check H LOCK and PAD OK. SPACE once at WAIT. Guide B to C left of the black block.")
    else:
        offset = 50 if shape == "circle" else 75
        print(f"Body centre {offset} cm RIGHT of board centre, 65 cm from board, nose toward board.")
        print("Learn background with the frame clear. Place drone at WAIT_START. SPACE once.")
    print("L land | Q / ESC land and exit | E emergency motor cut")
    print("Check landing, stopped motors and conditions before selecting another run.")


def main():
    session = datetime.now().strftime("%Y%m%d_%H%M%S")
    shape = None
    while True:
        try:
            prompt = "C Circle (R10/R8) | S Square (S16/S18) | T Laser (L63/L65) | Q quit"
            if shape:
                prompt = f"{shape.upper()} | setup / SIM or LIVE + official or backup | " + prompt
            choice = input("\n" + prompt + " > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return
        if choice == "q":
            return
        if choice in SHAPES:
            shape = SHAPES[choice]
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
