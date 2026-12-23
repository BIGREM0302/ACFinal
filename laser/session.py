"""One manually selected trial per subprocess, keeping the ACFinal session ID."""
from datetime import datetime
from pathlib import Path
import subprocess
import sys
from race import TRIALS

ROOT=Path(__file__).resolve().parent


def main(session):
    while True:
        print(f"""
THIRD COURSE   |   {session}   |   A -> B -> green -> C -> D
  1    Align camera (no drone)     6  Ground link / no takeoff
  {'   '.join('SIM '+k for k in TRIALS)}   (camera and green pen)
  {'  '.join('LIVE '+k for k in TRIALS)}   (real Tello)
  L11 reference | L15 pen | L16 earlier depth | L17 back authority
  L18 velocity | L19 drift | L20 combined   (L15-L20 SIM tested only)
  Land automatically. G confirms props stopped. L sends LAND again.
  Q    Back
One flight only. Check touchdown, props stopped, battery and clear field.
""")
        try:
            parts=input("Laser > ").upper().split()
        except (KeyboardInterrupt,EOFError):
            return
        if parts==["Q"]:
            return
        if parts==["6"]:
            cmd=[str(ROOT.parent/"python/ground_check.py")]
        elif parts==["1"]:
            cmd=["flight.py","ALIGN"]
        elif len(parts)==2 and parts[0] in ("SIM","LIVE") and parts[1] in TRIALS:
            cmd=["flight.py",*parts,session]
        else:
            print("Type 1, 6, SIM L15, LIVE L15, ... or Q.")
            continue
        try:
            result=subprocess.run([sys.executable,"-B","-u",*cmd],cwd=ROOT if parts!=["6"] else ROOT.parent)
        except KeyboardInterrupt:
            return
        if result.returncode:
            print("Check the message above before continuing.")


if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else datetime.now().strftime("%Y%m%d_%H%M%S"))
