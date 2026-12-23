"""Interactive ROI cropper ([x, y, w, h]) that updates camera.roi in config.yaml directly."""

import argparse
from pathlib import Path
import cv2

from config_loader import (
    IMAGE_EXTS,
    load_config,
    load_photo_resized,
    open_camera_capture,
    resolve_video_source,
    update_yaml_scalar,
)


def load_full_frame(cfg: dict):
    """Load an uncropped frame (with optional flip_horizontal) for ROI selection."""
    src = resolve_video_source(cfg)
    max_w = int(cfg["camera"]["width"])
    max_h = int(cfg["camera"]["height"])
    if isinstance(src, str) and src.lower().startswith("synthetic"):
        from track_extractor import generate_synthetic_wall
        shape = src if src.lower() != "synthetic" else cfg["project"]["mode"]
        frame = generate_synthetic_wall(shape, max_w, max_h)
    elif isinstance(src, str) and Path(src).suffix.lower() in IMAGE_EXTS:
        frame = load_photo_resized(src, max_w, max_h)
    else:
        cap = open_camera_capture(src, cfg, preflight=True)
        ret, frame = cap.read()
        cap.release()
        if not ret or frame is None:
            raise RuntimeError("無法擷取畫面進行 ROI 校正")
    if bool(cfg.get("camera", {}).get("flip_horizontal", False)):
        frame = cv2.flip(frame, 1)
    return frame, src


def main() -> None:
    parser = argparse.ArgumentParser(description="Drag ROI box on wall/track and save camera.roi to config.yaml")
    parser.add_argument("--config", default=None)
    parser.add_argument("--video", default=None, help="Override project.video_source (camera / synthetic / video / photo)")
    parser.add_argument("--reset", action="store_true", help="Reset camera.roi to [0, 0, 0, 0]")
    parser.add_argument("--no-save", action="store_true", help="Practice mode without overwriting config.yaml")
    parser.add_argument("--check-only", action="store_true", help="Load frame and exit cleanly without opening GUI")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.video is not None:
        cfg["project"]["video_source"] = args.video

    if args.reset:
        if not args.no_save:
            update_yaml_scalar(cfg["_meta"]["config_path"], "camera", "roi", [0, 0, 0, 0])
        print("[ROI] 已重設 camera.roi = [0, 0, 0, 0] (全畫面)")
        return

    frame, src = load_full_frame(cfg)
    fh, fw = frame.shape[:2]
    print(f"[ROI] 來源={src} | 原始畫面解析度={fw}x{fh}")
    if args.check_only:
        return

    win = "Drag ROI Box -> press ENTER/SPACE to Save, C to Cancel/Reset"
    cv2.putText(
        frame,
        "Drag wall ROI, then press ENTER/SPACE to save (ESC/C = cancel)",
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2,
    )
    roi = cv2.selectROI(win, frame, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()

    x, y, w, h = [int(v) for v in roi]
    if w <= 10 or h <= 10:
        print("[ROI] 未選擇有效區域，已取消（未變更 config.yaml）。")
        return

    if args.no_save:
        print(f"[ROI] (--no-save 練習模式) 選擇區域 camera.roi: [{x}, {y}, {w}, {h}]")
    else:
        update_yaml_scalar(cfg["_meta"]["config_path"], "camera", "roi", [x, y, w, h])
        print(f"[ROI] 已更新 camera.roi = [{x}, {y}, {w}, {h}] 至 {cfg['_meta']['config_path']}")


if __name__ == "__main__":
    main()
