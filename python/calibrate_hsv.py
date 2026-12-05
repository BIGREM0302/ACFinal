"""Interactive HSV calibrator for Red Track, Blue Zones, Laser Spot, and Drone Marker."""

import argparse
from pathlib import Path
import cv2
import numpy as np

from config_loader import (
    IMAGE_EXTS,
    apply_camera_transforms,
    load_config,
    load_photo_resized,
    open_camera_capture,
    resolve_video_source,
    update_yaml_scalar,
)


def open_hsv_source(cfg: dict):
    """Open synthetic wall, photo, video, or live camera for HSV calibration."""
    src = resolve_video_source(cfg)
    max_w = int(cfg["camera"]["width"])
    max_h = int(cfg["camera"]["height"])
    if isinstance(src, str) and src.lower().startswith("synthetic"):
        from track_extractor import generate_synthetic_wall
        shape = src if src.lower() != "synthetic" else cfg["project"]["mode"]
        static_img = apply_camera_transforms(
            generate_synthetic_wall(shape, max_w, max_h), cfg
        )
        return None, static_img, src
    if isinstance(src, str) and Path(src).suffix.lower() in IMAGE_EXTS:
        static_img = apply_camera_transforms(load_photo_resized(src, max_w, max_h), cfg)
        return None, static_img, src
    cap = open_camera_capture(src, cfg)
    return cap, None, src


def _save_hsv_to_config(cfg: dict, target: str, low: list[int], high: list[int]) -> bool:
    """Save HSV range to config.yaml when target maps to flat YAML keys; return True if saved."""
    path = cfg["_meta"]["config_path"]
    if target == "red":
        h2 = int(cfg["vision_track"]["red_hsv_low2"][0])
        update_yaml_scalar(path, "vision_track", "red_hsv_low1", low)
        update_yaml_scalar(path, "vision_track", "red_hsv_high1", high)
        update_yaml_scalar(path, "vision_track", "red_hsv_low2", [h2, low[1], low[2]])
        update_yaml_scalar(path, "vision_track", "red_hsv_high2", [179, high[1], high[2]])
        return True
    if target == "blue":
        update_yaml_scalar(path, "vision_track", "blue_hsv_low", low)
        update_yaml_scalar(path, "vision_track", "blue_hsv_high", high)
        return True
    if target == "laser_red":
        h2 = int(cfg["vision_laser"]["red_hsv_low2"][0])
        update_yaml_scalar(path, "vision_laser", "color", "red")
        update_yaml_scalar(path, "vision_laser", "red_hsv_low1", low)
        update_yaml_scalar(path, "vision_laser", "red_hsv_high1", high)
        update_yaml_scalar(path, "vision_laser", "red_hsv_low2", [h2, low[1], low[2]])
        update_yaml_scalar(path, "vision_laser", "red_hsv_high2", [179, high[1], high[2]])
        return True
    if target == "laser_green":
        update_yaml_scalar(path, "vision_laser", "color", "green")
        update_yaml_scalar(path, "vision_laser", "green_hsv_low", low)
        update_yaml_scalar(path, "vision_laser", "green_hsv_high", high)
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive HSV Calibration Tool")
    parser.add_argument("--config", default=None)
    parser.add_argument("--video", default=None, help="Override project.video_source (camera / synthetic / video / photo)")
    parser.add_argument("--target", default="red", choices=["red", "blue", "laser_red", "laser_green", "marker"])
    parser.add_argument("--no-save", action="store_true", help="Practice mode: print values on [S] without overwriting config.yaml")
    parser.add_argument("--check-only", action="store_true", help="Load source and exit cleanly without opening GUI")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.video is not None:
        cfg["project"]["video_source"] = args.video

    cap, static_img, src = open_hsv_source(cfg)
    if static_img is not None:
        fh, fw = static_img.shape[:2]
        print(f"[HSV] 來源={src} | 畫面解析度={fw}x{fh} | 目標={args.target}")
    else:
        print(f"[HSV] 來源={src} | 目標={args.target}")
    if args.check_only:
        if cap is not None:
            cap.release()
        return

    win = f"HSV Calibrator ({args.target}) - [S] Save | [P] Print | [Q] Quit"
    cv2.namedWindow(win)

    vt = cfg["vision_track"]
    vl = cfg["vision_laser"]
    vm = cfg["vision_drone"]["marker_assist"]
    defaults = {
        "red": tuple(vt["red_hsv_low1"] + vt["red_hsv_high1"]),
        "blue": tuple(vt["blue_hsv_low"] + vt["blue_hsv_high"]),
        "laser_red": tuple(vl["red_hsv_low1"] + vl["red_hsv_high1"]),
        "laser_green": tuple(vl["green_hsv_low"] + vl["green_hsv_high"]),
        "marker": tuple(vm["hsv_low"] + vm["hsv_high"]),
    }[args.target]

    for name, val, mx in [
        ("H_min", defaults[0], 179),
        ("S_min", defaults[1], 255),
        ("V_min", defaults[2], 255),
        ("H_max", defaults[3], 179),
        ("S_max", defaults[4], 255),
        ("V_max", defaults[5], 255),
    ]:
        cv2.createTrackbar(name, win, val, mx, lambda _: None)

    while True:
        if cap is not None:
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            frame = apply_camera_transforms(frame, cfg)
        else:
            frame = static_img.copy()

        h_min = cv2.getTrackbarPos("H_min", win)
        s_min = cv2.getTrackbarPos("S_min", win)
        v_min = cv2.getTrackbarPos("V_min", win)
        h_max = cv2.getTrackbarPos("H_max", win)
        s_max = cv2.getTrackbarPos("S_max", win)
        v_max = cv2.getTrackbarPos("V_max", win)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([h_min, s_min, v_min]), np.array([h_max, s_max, v_max]))
        if args.target in ("red", "laser_red"):
            h2_low = int(vt["red_hsv_low2"][0] if args.target == "red" else vl["red_hsv_low2"][0])
            mask2 = cv2.inRange(hsv, np.array([h2_low, s_min, v_min]), np.array([179, s_max, v_max]))
            mask = cv2.bitwise_or(mask, mask2)
        res = cv2.bitwise_and(frame, frame, mask=mask)
        ph = 480
        pw = max(160, int(round(frame.shape[1] * (ph / frame.shape[0]))))
        preview = np.hstack([cv2.resize(frame, (pw, ph)), cv2.resize(res, (pw, ph))])
        cv2.imshow(win, preview)
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break

        key = cv2.waitKey(30) & 0xFF
        low = [h_min, s_min, v_min]
        high = [h_max, s_max, v_max]
        if key in (ord("p"), ord("P")):
            print(f"[{args.target}] hsv_low: {low} | hsv_high: {high}")
        elif key in (ord("s"), ord("S"), 13, 32):
            if args.no_save:
                print(f"[{args.target}] (--no-save 練習模式) hsv_low: {low} | hsv_high: {high}")
            elif _save_hsv_to_config(cfg, args.target, low, high):
                print(f"[HSV] 已儲存 {args.target} 至 {cfg['_meta']['config_path']}: low={low}, high={high}")
                break
            else:
                print(f"[{args.target}] 請手動貼入 config.yaml -> vision_drone.marker_assist: hsv_low={low}, hsv_high={high}")
        elif key in (ord("q"), ord("Q"), 27):
            break

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
