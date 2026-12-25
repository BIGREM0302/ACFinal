"""Checks a fresh installation: packages, files that must exist, menu, both programs. No camera, no drone, no window."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = {"numpy": "numpy", "cv2": "opencv-python", "scipy": "scipy", "yaml": "PyYAML", "pandas": "pandas",
            "matplotlib": "matplotlib", "xlsxwriter": "xlsxwriter"}

def run(title: str, args: list[str], cwd: Path) -> bool:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([sys.executable, *args], cwd=str(cwd), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(f"  {'OK  ' if r.returncode == 0 else '失敗'}  {title}")
    if r.returncode:
        print("\n".join((r.stdout + r.stderr).strip().splitlines()[-12:]))
    return r.returncode == 0


def main() -> int:
    print(f"\n  Python {sys.version.split()[0]}　{sys.executable}")
    good = True
    for module, package in PACKAGES.items():
        try:
            m = importlib.import_module(module)
            print(f"  OK    {package} {getattr(m, '__version__', '')}")
        except ImportError as exc:
            good = False
            print(f"  失敗  {package}：{exc}")
    for f in ("run_final.bat", "run_report.bat"):
        b = (ROOT / f).read_bytes()
        ok = b.count(b"\n") == b.count(b"\r\n")
        good &= ok
        print(f"  {'OK  ' if ok else '失敗'}  {f} 的換行是 CRLF")
    if good:
        good &= run("圓形、方形程式可以啟動", ["python/main.py", "--help"], ROOT)
        good &= run("報告模式可以啟動", ["-c", "import sys; sys.path[:0] = ['python', 'report_mode']; import lab"], ROOT)
        good &= run("第三關程式可以啟動", ["-c", "import sys; sys.path[:0] = ['laser', 'python']; import flight, race"], ROOT / "classmate")
    print("\n  安裝完成。飛行選單：run_final.bat　報告實驗：run_report.bat\n" if good else "\n  安裝有問題，請看上面標「失敗」的項目。\n")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
