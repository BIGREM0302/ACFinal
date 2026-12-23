"""Configuration loader and saver for NTUEE Automatic Control Final Project."""

from pathlib import Path
from typing import Any, Dict
import yaml


FINAL_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = FINAL_DIR / "config.yaml"
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def load_photo_resized(path: str | Path, max_w: int, max_h: int):
    """Load an image via Unicode-safe np.fromfile and resize inside (max_w, max_h) preserving aspect ratio."""
    import cv2
    import numpy as np

    raw_bytes = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"無法讀取照片檔案：{path}")
    ih, iw = img.shape[:2]
    scale = min(max_w / iw, max_h / ih)
    new_w = max(2, int(round(iw * scale)) & ~1)
    new_h = max(2, int(round(ih * scale)) & ~1)
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def apply_camera_transforms(frame, cfg: Dict[str, Any]):
    """Apply camera.flip_horizontal and camera.roi consistently with main.py."""
    import cv2

    cam_cfg = cfg.get("camera", {})
    if bool(cam_cfg.get("flip_horizontal", False)):
        frame = cv2.flip(frame, 1)
    roi = cam_cfg.get("roi", [0, 0, 0, 0])
    if len(roi) == 4 and roi[2] > 0 and roi[3] > 0:
        fh, fw = frame.shape[:2]
        x, y, w, h = [int(v) for v in roi]
        if 0 <= x < fw and 0 <= y < fh:
            x2 = min(fw, x + w)
            y2 = min(fh, y + h)
            if x2 - x >= 32 and y2 - y >= 32:
                frame = frame[y:y2, x:x2]
    return frame


def open_camera_capture(src: int | str, cfg: Dict[str, Any], warmup_reads: int = 8,
                        allow_fail: bool = False, *, preflight: bool = False):
    """Run optional startup recovery only for a physical camera, before handoff."""
    if not preflight or not isinstance(src, int):
        return _open_camera_once(src, cfg, warmup_reads, allow_fail)

    from camera_health import open_checked_camera

    def open_once():
        return _open_camera_once(src, cfg, warmup_reads, allow_fail=True)

    target = float(cfg.get("camera", {}).get("fps", 30))
    cap, history = open_checked_camera(open_once, target)
    cfg.setdefault("project", {})["camera_preflight"] = history
    if not cap.isOpened() and not allow_fail:
        cap.release()
        raise RuntimeError(f"無法開啟 USB 攝影機 #{src}，請檢查 camera.index 或 USB 連線。")
    return cap


def _open_camera_once(src, cfg, warmup_reads, allow_fail):
    """Request the target resolution, frame rate and MJPG from the camera."""
    import os
    import cv2

    cam_cfg = cfg.get("camera", {})
    if isinstance(src, int):
        backend = str(cam_cfg.get("backend", "dshow")).lower()
        use_dshow = backend == "dshow" or (backend == "auto" and os.name == "nt")
        backend_label = "dshow" if use_dshow else backend
        print(f"[Camera] 正在開啟攝影機 #{src} (backend={backend_label})，約需 2~5 秒...", flush=True)
        cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if use_dshow else cv2.VideoCapture(src)
        if not cap.isOpened():
            if allow_fail:
                return cap
            cap.release()
            raise RuntimeError(f"無法開啟 USB 攝影機 #{src}，請檢查 camera.index 或 USB 連線。")
        mjpg = cv2.VideoWriter_fourcc(*"MJPG")
        if not use_dshow:
            cap.set(cv2.CAP_PROP_FOURCC, mjpg)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cam_cfg.get("width", 1280)))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cam_cfg.get("height", 720)))
        cap.set(cv2.CAP_PROP_FPS, int(cam_cfg.get("fps", 30)))
        if use_dshow:
            # StreamCam resets MJPG to YUY2 when switching from 640x480 to 720p.
            # Select the intended format after DirectShow commits the size and rate.
            cap.set(cv2.CAP_PROP_FOURCC, mjpg)
            if cap.get(cv2.CAP_PROP_FOURCC) != mjpg:
                print("[Camera] 驅動未採用 MJPG，請確認實際畫面更新率。", flush=True)
        for _ in range(warmup_reads):
            cap.read()
        print(f"[Camera] 攝影機 #{src} 開啟完成！", flush=True)
        return cap
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟影片檔：{src}")
    return cap


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load config.yaml and attach resolved base paths."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        if path.exists():
            path = path.resolve()
        else:
            path = (FINAL_DIR / path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"找不到設定檔：{path}")

    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError(f"設定檔格式錯誤：{path}")

    cfg["_meta"] = {
        "config_path": str(path),
        "final_dir": str(FINAL_DIR),
    }

    out_dir = Path(cfg["project"].get("output_dir", "logs"))
    if not out_dir.is_absolute():
        out_dir = (FINAL_DIR / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg["_meta"]["output_dir"] = str(out_dir)

    return cfg


def calibration_wall(cfg):
    """Use the same board as the active calibration, including in manual setup."""
    if "square_geometry" in cfg:
        from square_track import generate_synthetic_wall
    else:
        from track_extractor import generate_synthetic_wall
    camera = cfg["camera"]
    return generate_synthetic_wall(cfg["project"]["mode"], camera["width"], camera["height"])


def resolve_video_source(cfg: Dict[str, Any]) -> str | int:
    """Resolve video_source to either camera index (int) or absolute video path (str)."""
    src = cfg["project"].get("video_source", "camera")
    if isinstance(src, str) and src.lower() == "camera":
        return int(cfg["camera"].get("index", 0))
    if isinstance(src, str) and src.lower().startswith("synthetic"):
        return src.lower()
    p = Path(str(src))
    if not p.is_absolute():
        if p.exists():
            p = p.resolve()
        else:
            p = (FINAL_DIR / p).resolve()
    return str(p)


def update_yaml_scalar(config_path: str | Path, section: str, key: str, new_value: Any) -> None:
    """Update a scalar value in config.yaml while preserving comments and formatting."""
    path = Path(config_path)
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)

    in_section = False
    updated = False
    section_header = f"{section}:"

    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        # Top-level section detection (no leading spaces)
        if not line[0].isspace():
            in_section = stripped.startswith(section_header)
            continue
        if in_section:
            # Match indented key: value
            if stripped.startswith(f"{key}:"):
                indent = line[: len(line) - len(line.lstrip())]
                comment = ""
                if "#" in line:
                    idx = line.index("#")
                    comment = "  " + line[idx:].rstrip("\r\n")
                val_str = yaml.safe_dump(new_value, default_flow_style=True).strip()
                if val_str.endswith("..."):
                    val_str = val_str[:-3].strip()
                lines[i] = f"{indent}{key}: {val_str}{comment}\n"
                updated = True
                break

    if not updated:
        raise KeyError(f"無法在 {path} 找到 {section}.{key}")

    path.write_text("".join(lines), encoding="utf-8")
