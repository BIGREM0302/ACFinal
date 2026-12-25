"""Local USB preview only. Never connect to a drone or save camera images."""
import argparse
import time

import cv2

from config_loader import load_config, open_camera_capture, update_yaml_scalar
from camera_health import FrameRate, capture_details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    cfg = load_config(parser.parse_args().config)
    enumerate_devices = getattr(cv2.videoio_registry, "enumerateDevices", None)
    cams = [d for d in enumerate_devices() if d.backend == cv2.CAP_DSHOW
            and "streamcam" in d.cam_name.lower()] if enumerate_devices else []
    if len(cams) == 1:
        idx = cams[0].cam_idx
    else:
        current = cfg["camera"]["index"]
        idx = int(input(f"Select camera index (Enter = {current}) > ") or current)
    print(f"Camera #{idx} | No recording")
    cam = open_camera_capture(idx, cfg, preflight=True)
    title = "R423 | Camera preview"
    try:
        readback = capture_details(cam)
        print("Camera readback", readback, flush=True)
        rate = FrameRate()
        last_update = time.perf_counter()
        while True:
            ok, frame = cam.read()
            now = time.perf_counter()
            hz = rate.observe(now, now)
            if not ok:
                raise RuntimeError("No frame. Close other camera apps and check camera permissions.")
            if cfg["camera"].get("flip_horizontal"):
                frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            preview = cv2.resize(frame, (960, round(h * 960 / w)))
            cv2.rectangle(preview, (0, 0), (960, 67), (46, 33, 16), -1)
            cv2.putText(preview, f"Camera #{idx}  {w}x{h}   |   S: select camera and exit    Q: exit without saving",
                        (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
            measured = "measuring..." if hz is None else f"{hz:.1f} fps"
            driver_fps = readback["fps"]
            driver = f"{driver_fps:.1f}" if driver_fps and driver_fps>0 else "--"
            label = (f"Camera reads  {measured}    |    requested {cfg['camera']['fps']} fps"
                     f"    |    driver {driver} fps    |    {readback['fourcc'] or '--'}")
            warning = readback["fourcc"] != "MJPG" or (hz is not None and hz < 25)
            color = (80,170,255) if warning else (175,250,200)
            cv2.putText(preview, label, (14, 54), 0, .62, color, 1, cv2.LINE_AA)
            if hz is not None and now - last_update >= 2:
                print(label, flush=True)
                last_update = now
            cv2.imshow(title, preview)
            key = cv2.waitKey(1) & 255
            if key in (ord("s"), ord("S")):
                if cfg["camera"]["index"] != idx:
                    update_yaml_scalar(cfg["_meta"]["config_path"], "camera", "index", idx)
                print("Camera selected. If framing changed, redo ROI and scale.")
                break
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
