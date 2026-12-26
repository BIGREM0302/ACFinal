"""Width of the drone measured again in the recorded video, with the brightness of every picture corrected.

Writes span.csv into the folder of the flight; the score then uses it instead of the width measured during the flight.
No recorded file is changed.
    python python/measure_width.py            all circle / square flights that do not have a span.csv yet
    python python/measure_width.py --again    all of them
"""

from __future__ import annotations

import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List

import cv2
import numpy as np

import score
from board_geometry import BoardCamera
from depth_loop import SpanWidth, gap_from_span


def camera(info: dict) -> BoardCamera:
    c = info["camera"]
    return BoardCamera(c["focal_px"], 0.0, 0.0, c["distance_cm"], c["height_cm"], c["offset_x_cm"], c["pitch"], c["yaw"], c["roll"])


def measure(run: Path) -> str:
    info = json.loads((run / "info.json").read_text(encoding="utf-8"))
    d = score._table(run / "data.csv", ["px_x", "px_y", "x_camera_cm", "y_camera_cm"])
    video, frames = cv2.VideoCapture(str(run / "raw.mp4")), []
    while True:
        ok, f = video.read()
        if not ok:
            break
        frames.append(f)
    n = len(d["px_x"])
    if not frames:
        return f"{run.name}: 沒有影片，略過"
    gauge, (h, w) = SpanWidth(), frames[0].shape[:2]
    gauge.relight = "always"
    gauge.learn(cv2.imdecode(np.fromfile(run / "bg.jpg", np.uint8), 1)[:h, :w])      # the video drops the last column of an odd width
    seen = [i for i in range(30, n, 12) if np.isfinite(d["px_x"][i])]
    if len(frames) < n or not seen:
        return f"{run.name}: 影片不完整，略過"

    def darkness(shift: int) -> float:      # the video starts before the records: the shift at which the drone is where the records say
        s = 0.0
        for i in seen:
            x, y = int(d["px_x"][i]), int(d["px_y"][i])
            cut = np.s_[max(0, y - 4):y + 5, max(0, x - 10):x + 11]
            s += float(np.maximum(gauge.bg[cut] - frames[i + shift][cut][:, :, 2], 0.0).mean())
        return s

    shift = max(range(len(frames) - n + 1), key=darkness)
    cam = camera(info)
    with (run / "span.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["span_px", "gap_span_cm"])
        for i in range(n):
            p = (d["px_x"][i], d["px_y"][i])
            s = gauge.measure(frames[i + shift], p) if np.isfinite(p[0]) else None
            w.writerow(["", ""] if s is None else [f"{s:.2f}", f"{gap_from_span(cam, s, (d['x_camera_cm'][i], d['y_camera_cm'][i])):.2f}"])
    return f"{run.name}: 完成"


def main() -> None:
    again = "--again" in sys.argv
    runs: List[Path] = [Path(p) for p in sys.argv[1:] if p != "--again"] or [
        q for q in score.flights() if (q / "info.json").exists() and (q / "raw.mp4").exists() and (q / "data.csv").exists()
        and (again or not (q / "span.csv").exists()) and json.loads((q / "info.json").read_text(encoding="utf-8")).get("camera")]
    with ProcessPoolExecutor(8) as ex:
        for text in ex.map(measure, runs):
            print("  " + text)


if __name__ == "__main__":
    main()
