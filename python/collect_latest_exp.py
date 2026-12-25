"""Collect the latest complete live flight log for Theme 1 and Theme 2 into Final/latest_exp/."""

import argparse
import csv
import math
import shutil
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np

FINAL_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = FINAL_DIR / "logs"
LATEST_DIR = FINAL_DIR / "archive" / "latest_exp"
MODE_SPECS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("theme1", ("theme1", "theme1_circle", "theme1_square")),
    ("theme2_race", ("theme2_race", "theme2")),
)


def _find_latest_run(mode_aliases: Tuple[str, ...], include_sim: bool = False) -> Optional[Path]:
    """Return the newest valid run folder matching any alias in `mode_aliases`."""
    candidates = []
    for alias in mode_aliases:
        candidates += list(LOGS_DIR.glob(f"*_{alias}_live"))
    candidates.sort(key=lambda p: p.name, reverse=True)
    if include_sim:
        sim_cands = []
        for alias in mode_aliases:
            sim_cands += list(LOGS_DIR.glob(f"*_{alias}_sim"))
        sim_cands.sort(key=lambda p: p.name, reverse=True)
        candidates += sim_cands
    for d in candidates:
        if d.is_dir() and (d / "data.csv").exists() and (d / "hud.mp4").exists():
            return d
    return None


def _summarize_csv(csv_path: Path) -> Dict[str, str]:
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {"rows": "0", "dur_s": "0.0", "rmse_cm": "nan", "phases": "-"}
    t0, t1 = float(rows[0]["time_s"]), float(rows[-1]["time_s"])
    phases = []
    for r in rows:
        if not phases or phases[-1] != r["phase"]:
            phases.append(r["phase"])
    errs = [float(r["err_radial_cm"]) for r in rows if r["phase"] == "TRACKING" and r["err_radial_cm"] != "nan"]
    rmse = float(np.sqrt(np.mean(np.square(errs)))) if errs else math.nan
    return {
        "rows": str(len(rows)),
        "dur_s": f"{t1 - t0:.1f}",
        "rmse_cm": f"{rmse:.2f}" if not math.isnan(rmse) else "nan",
        "phases": " -> ".join(phases),
    }


def collect(include_sim: bool = False) -> None:
    LATEST_DIR.mkdir(parents=True, exist_ok=True)
    manifest_lines = [
        "# Latest Experiment Snapshots (`latest_exp/`)\n",
        "\n",
        "自動由 `python/collect_latest_exp.py` 從 `logs/` 收集 Theme 1（任意封閉軌跡）與 Theme 2（計時賽）各自最新一筆完整飛行紀錄。\n",
        "\n",
        "| 場景模式 | 來源紀錄資料夾 | 總時長 (s) | TRACKING RMSE (cm) | 執行階段 |\n",
        "| :--- | :--- | :---: | :---: | :--- |\n",
    ]

    for mode, aliases in MODE_SPECS:
        src = _find_latest_run(aliases, include_sim=include_sim)
        dst = LATEST_DIR / mode
        if src is None:
            print(f"[Collect] 找不到 {mode} 的完整紀錄，略過。")
            manifest_lines.append(f"| `{mode}` | *(尚無紀錄)* | - | - | - |\n")
            continue

        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        info = _summarize_csv(dst / "data.csv")
        (dst / "source_run.txt").write_text(f"source={src.name}\n", encoding="utf-8")
        print(f"[Collect] {mode}: {src.name} -> {dst} (dur={info['dur_s']}s, RMSE={info['rmse_cm']}cm)")
        manifest_lines.append(
            f"| `{mode}` | `{src.name}` | {info['dur_s']} | {info['rmse_cm']} | `{info['phases']}` |\n"
        )

    (LATEST_DIR / "MANIFEST.md").write_text("".join(manifest_lines), encoding="utf-8")
    print(f"[Collect] 已更新索引：{LATEST_DIR / 'MANIFEST.md'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect latest live flight data/videos per mode into latest_exp/")
    parser.add_argument("--include-sim", action="store_true", help="Fallback to _sim logs if no _live exists")
    args = parser.parse_args()
    collect(include_sim=args.include_sim)


if __name__ == "__main__":
    main()
