"""Interactive pixel-to-cm (px2cm) scale calibrator that updates config.yaml directly."""

import argparse
import math
from pathlib import Path
import cv2

from config_loader import (
    IMAGE_EXTS,
    apply_camera_transforms,
    load_config,
    load_photo_resized,
    open_camera_capture,
    resolve_video_source,
    update_yaml_scalar,
)


def load_calibration_frame(cfg: dict):
    """Load one frame from synthetic wall, photo, video, or live camera matching main.py geometry."""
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
            raise RuntimeError("無法擷取畫面進行校正")
    return apply_camera_transforms(frame, cfg), src


def main() -> None:
    parser = argparse.ArgumentParser(description="Click 2 points with known distance to calibrate camera.px2cm")
    parser.add_argument("--config", default=None)
    parser.add_argument("--video", default=None, help="Override project.video_source (camera / synthetic / video / photo)")
    parser.add_argument("--known-cm", type=float, default=150.0, help="Known physical distance in cm (default: 150 cm)")
    parser.add_argument("--no-save", action="store_true", help="Practice mode: compute px2cm on [S] without overwriting config.yaml")
    parser.add_argument("--check-only", action="store_true", help="Load frame and exit cleanly without opening GUI")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.video is not None:
        cfg["project"]["video_source"] = args.video

    frame, src = load_calibration_frame(cfg)
    fh, fw = frame.shape[:2]
    print(f"[Calibrate] 來源={src} | 畫面解析度={fw}x{fh} | 已知實體距離={args.known_cm:.1f} cm")
    if args.check_only:
        return

    pts = []
    printed_preview = False
    win = f"Scale Calibration ({args.known_cm:.1f} cm) - [S/Enter] Save | [R] Reset"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 2:
            pts.append((x, y))

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        vis = frame.copy()
        for p in pts:
            cv2.circle(vis, p, 6, (0, 255, 0), -1)
        if len(pts) < 2:
            printed_preview = False
            cv2.putText(
                vis,
                f"Click point {len(pts) + 1}/2 ({args.known_cm:.0f} cm)",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 255, 255),
                2,
            )
        if len(pts) == 2:
            cv2.line(vis, pts[0], pts[1], (0, 255, 255), 2)
            dist_px = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
            px2cm = args.known_cm / max(1e-6, dist_px)
            if not printed_preview:
                print(f"[Calibrate] dist={dist_px:.1f} px -> px2cm={px2cm:.5f} cm/px (請在視窗按 Enter / S 儲存，R 重點)")
                printed_preview = True
            cv2.putText(
                vis,
                f"dist={dist_px:.1f}px -> px2cm={px2cm:.5f}",
                (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
            )
            cv2.putText(
                vis,
                ("[Enter/S] Print  [R] Reset" if args.no_save else "[Enter/S] Save  [R] Reset"),
                (12, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 255, 0),
                2,
            )
        cv2.imshow(win, vis)
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("r"), ord("R")):
            pts.clear()
        elif key in (ord("s"), ord("S"), 13, 32) and len(pts) == 2:
            dist_px = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
            px2cm = round(args.known_cm / max(1e-6, dist_px), 5)
            if args.no_save:
                print(f"[Calibrate] (--no-save 練習模式，未寫入 config.yaml) dist={dist_px:.1f}px -> px2cm={px2cm}")
            else:
                update_yaml_scalar(cfg["_meta"]["config_path"], "camera", "px2cm", px2cm)
                print(f"[Calibrate] 已更新 camera.px2cm = {px2cm} 至 {cfg['_meta']['config_path']}")
            break
        elif key in (ord("q"), ord("Q"), 27):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
