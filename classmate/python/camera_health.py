"""Camera startup checks and passive diagnostics. No flight decisions."""
from collections import deque
import time

import cv2
import numpy as np


class FrameRate:
    """Count distinct successful reads seen by the consumer in the last two seconds."""

    def __init__(self):
        self.times = deque()

    def observe(self, now, stamp):
        # The control loop can read the same captured frame several times.
        while self.times and self.times[0] < now - 2.0:
            self.times.popleft()
        if stamp >= now - 2.0 and (not self.times or stamp > self.times[-1]):
            self.times.append(stamp)
        if not self.times or now - self.times[0] < 0.9:
            return None
        window_end = self.times[-1] if now-self.times[-1] < .15 else now
        return (len(self.times)-1) / (window_end-self.times[0])


def capture_details(cap):
    """Driver readback is a hint only. The observed delivery rate is logged separately."""
    result = {}
    for field in ("FPS", "FOURCC", "FRAME_WIDTH", "FRAME_HEIGHT", "EXPOSURE", "AUTO_EXPOSURE"):
        try:
            value = cap.get(getattr(cv2, "CAP_PROP_" + field))
            if field == "FOURCC":
                value = int(value).to_bytes(4, "little").decode("ascii").strip("\0 ")
            result[field.lower()] = value
        except (cv2.error, ValueError, OverflowError):
            result[field.lower()] = None
    return result


def startup_sample(cap, target_fps, seconds=1.2):
    """Synchronously measure delivery on a new capture before a reader owns it."""
    minimum = min(25., target_fps * 5 / 6)
    reads = fresh = 0
    previous = None
    start = end = time.perf_counter()
    if cap.isOpened():
        while end - start < seconds:
            ok, frame = cap.read()
            end = time.perf_counter()
            if not ok or frame is None:
                break
            # Check for a driver returning the same pixels at the requested rate.
            # Only keep a sparse sample of the previous frame in memory.
            sample = frame[::8, ::8]
            if previous is None:
                start = end
            elif not np.array_equal(sample, previous):
                fresh += 1
            previous = sample.copy()
            reads += 1
    elapsed = end - start
    fps = fresh / elapsed if elapsed > 0 else 0.
    info = capture_details(cap) if cap.isOpened() else {}
    issues = []
    if not cap.isOpened():
        issues.append("open_failed")
    else:
        if info["fourcc"] != "MJPG":
            issues.append("format")
        if elapsed < seconds or reads < 2:
            issues.append("read_failed")
        elif fps < minimum:
            issues.append("low_fps")
    return dict(info, reads=reads, duplicates=max(0, reads-1-fresh),
                measured_fps=round(fps, 2), minimum_fps=round(minimum, 2), issues=issues)


def open_checked_camera(open_once, target_fps):
    """One initial open and at most one reopen. Only the final capture escapes."""
    history = []
    for attempt in (1, 2):
        cap = open_once()
        try:
            result = startup_sample(cap, target_fps)
        except cv2.error as exc:
            result = dict(issues=["read_failed"], error=str(exc), measured_fps=0.)
        except BaseException:
            cap.release()
            raise
        history.append(result)
        fmt = result.get("fourcc") or "unknown"
        status = ", ".join(result["issues"]) or "OK"
        print(f"[Camera] 啟動檢查 {attempt}/2 | {fmt} | "
              f"{result['measured_fps']:.2f} fps | {status}", flush=True)
        if not result["issues"]:
            return cap, history
        if attempt == 1:
            cap.release()
            print("[Camera] 釋放相機，重新初始化一次並複測。", flush=True)
            time.sleep(.3)
    print("[Camera] 重試後仍異常。請先退出、拔插相機，再用主選單 1 檢查。", flush=True)
    return cap, history
