"""All automatic checks in one command (half a minute, no camera, no drone, no window):  python python/run_tests.py

1. circle and square: simulated flights with both drones' models; every one must finish the lap without falling
2. third course: the classmate's tests and those of the landing and of every version in the menu
Run it after every change and before every real flight with a changed program.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MATE, LASER = ROOT / "classmate", ROOT / "classmate" / "laser"
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}


def run(title: str, args: list[str], cwd: Path) -> tuple[str, bool, str, float]:
    t = time.time()
    r = subprocess.run([sys.executable, *args], cwd=str(cwd), env=ENV, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return title, r.returncode == 0, r.stdout + r.stderr, time.time() - t


def names(module: str, folder: Path) -> list[str]:
    """Every single test of a slow module, so that they can run side by side."""
    text = (folder / f"{module}.py").read_text(encoding="utf-8")
    out, cls = [], ""
    for line in text.splitlines():
        if m := re.match(r"class (\w+)\(", line):
            cls = m[1]
        elif m := re.match(r"    def (test\w*)\(", line):
            out.append(f"{module}.{cls}.{m[1]}")
    return out


def main() -> int:
    tests = sorted(p.stem for p in (MATE / "tests").glob("test_*.py"))
    title = {"laps": "圓形、方形：模擬飛行", "mate": "第三關：同學的測試", "race": "第三關：每個版本整趟模擬", "land": "第三關：降落"}
    jobs = [("race", ["-m", "unittest", n], LASER) for n in names("test_laser", LASER)]
    jobs += [("laps", ["python/merge_benchmark.py", "--check", "--workers", "4"], ROOT),
             ("mate", ["-m", "unittest", *(f"tests.{n}" for n in tests)], MATE),
             ("land", ["-m", "unittest", "test_landing_motion", "test_pad_control"], LASER)]
    print("\n  測試中，約半分鐘…\n")
    start = time.time()
    with ThreadPoolExecutor(max(2, min(10, (os.cpu_count() or 4) // 2))) as pool:
        done = list(pool.map(lambda j: run(*j), jobs))
    good = True
    for key, text in title.items():
        part = [d for d in done if d[0] == key]
        ok = bool(part) and all(d[1] for d in part)
        good &= ok
        n = sum(int(m) for d in part for m in re.findall(r"Ran (\d+) test", d[2]))
        print(f"  {'通過' if ok else '失敗'}  {text}{f'（{n} 項）' if n else ''}")
        for d in part:
            if not d[1]:
                print("\n".join("      " + q for q in d[2].strip().splitlines()[-25:]))
    print(f"\n  {'全部通過' if good else '有測試沒過：先修好再實飛'}（{time.time() - start:.0f} 秒）。\n")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
