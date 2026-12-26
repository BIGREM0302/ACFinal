"""Choice of drone, scoring view, speed and experiment: small files in profiles/ laid over config.yaml.

The settings that were really used are stored with every flight (logs/<flight>/config.yaml and info.json)."""

from __future__ import annotations

import copy
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from config_loader import FINAL_DIR

FOLDER = FINAL_DIR / "profiles"
POSE_FILE = FOLDER / "camera_pose.yaml"     # written by the one-key calibration (circle or square)
CHOICE_FILE = FOLDER / "last_choice.yaml"   # what the menu used last
MY_LAP = FOLDER / "my_lap.yaml"             # speed "mine": the team's own numbers
SPEEDS = ("conservative", "safe", "fast", "ultra", "mine")
VIEWS = ("board", "middle", "camera")
LAPS = ("P1", "P2", "P3")           # versions of the lap controller, profiles/lap_versions.yaml


def read(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def merge(base: Dict[str, Any], extra: Dict[str, Any]) -> None:
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            merge(base[k], v)
        else:
            base[k] = copy.deepcopy(v)


def drone_files() -> List[Path]:
    return sorted(FOLDER.glob("drone*.yaml"))


def connected_networks() -> List[str]:
    """Names of the networks this computer is connected to (Windows; no administrator rights needed)."""
    hide = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:  # quick; refused when Windows does not allow access to the location
        q = subprocess.run(["netsh", "wlan", "show", "interfaces"], capture_output=True, timeout=4.0, creationflags=hide)
        if q.returncode == 0:
            pairs = [s.split(":", 1) for s in q.stdout.decode("utf-8", errors="ignore").splitlines() if ":" in s]
            return [v.strip() for k, v in pairs if k.strip() == "SSID" and v.strip()]
    except (OSError, subprocess.SubprocessError):
        pass
    try:  # slow (several seconds)
        out = subprocess.run(["powershell", "-NoProfile", "-Command", "[Console]::OutputEncoding=[Text.Encoding]::UTF8; (Get-NetConnectionProfile).Name"], capture_output=True, timeout=12.0,
                             creationflags=hide).stdout
        return [s.strip() for s in out.decode("utf-8", errors="ignore").splitlines() if s.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def drone_from_wifi(names: Optional[List[str]] = None) -> Tuple[Optional[str], str]:
    """(profile name, Wi-Fi name) of the Tello this computer is connected to, (None, name) for an unknown one."""
    names = connected_networks() if names is None else names
    for n in names:
        for f in drone_files():
            if any(str(tag).upper() in n.upper() for tag in read(f).get("wifi", [])):
                return f.stem, n
    return None, next((n for n in names if "TELLO" in n.upper() or "RMTT" in n.upper()), "")


def apply_drone(cfg: Dict[str, Any], drone: str) -> str:
    d = read(FOLDER / f"{drone}.yaml")
    if not d:
        raise FileNotFoundError(f"找不到無人機設定檔 profiles/{drone}.yaml")
    merge(cfg["tello_model"], d["tello_model"])
    cfg["drone"]["size_const"] = float(d.get("size_const", 4500.0))
    cfg["project"]["drone"] = drone
    return str(d.get("label", drone))


def apply_view(cfg: Dict[str, Any], view: str) -> str:
    d = read(FOLDER / f"score_{view}.yaml")
    if not d:
        raise FileNotFoundError(f"找不到評分設定檔 profiles/score_{view}.yaml")
    label = str(d.pop("label", view))
    merge(cfg, d)
    return label


def speed_preset(speed: str) -> Dict[str, Any]:
    return dict(read(MY_LAP) if speed == "mine" else read(FOLDER / "speeds.yaml")[speed])


def apply_speed(cfg: Dict[str, Any], speed: str) -> str:
    d = speed_preset(speed)
    label = str(d.pop("label", speed))
    p = cfg["controller"]["predictive"]
    unknown = set(d) - set(p)
    if unknown:
        raise ValueError(f"profiles/{MY_LAP.name}: 沒有這個設定 {', '.join(sorted(unknown))}")
    # The threshold of the fall guard is descent_cm_s + margin: the team's own numbers must not raise it above "ultra"
    if speed == "mine" and (float(d.get("descent_cm_s", 0.0)) > 44.0 or any("guard" in k or "emergency" in k for k in d)):
        raise ValueError(f"profiles/{MY_LAP.name}: 防墜保護不能調低（descent_cm_s 最多 44）")
    merge(p, d)
    p["theme2_fast"] = None
    cfg["project"]["speed"] = speed
    return label


def apply_lap(cfg: Dict[str, Any], lap: str) -> str:
    """Version of the lap controller. P1 changes nothing: it is the program that flew on 2026-12-25 and 26."""
    d = dict(read(FOLDER / "lap_versions.yaml")[lap])
    label = str(d.pop("label", lap))
    d.pop("note", None)
    merge(cfg, d)
    cfg["project"]["lap_version"] = lap
    return label


def apply_experiment(cfg: Dict[str, Any], name: str) -> str:
    """One changed part of the controller; everything else stays the same (ablation for the report)."""
    d = dict(read(FOLDER / "experiments.yaml")[name])
    label = str(d.pop("label", name))
    p = cfg["controller"]["predictive"]
    for key, k in (d.pop("scale", None) or {}).items():
        for axis in ("x", "z"):
            p[axis][key] = float(p[axis][key]) * float(k)
    merge(p, d)
    cfg["project"]["experiment"] = name
    return label


def load_pose(cfg: Dict[str, Any]) -> None:
    pose = read(POSE_FILE)
    if pose:
        cfg.setdefault("geometry", {})["pose"] = pose


def save_pose(cam: Any) -> None:
    if cam.shape in ("circle", "square"):
        d = cam.to_dict()
        d["height_fit_cm"] = d["height_fit_cm"] or read(POSE_FILE).get("height_fit_cm")
        with POSE_FILE.open("w", encoding="utf-8") as f:
            f.write("# 一鍵校正時由圓形或方形算出的相機姿態；換成多邊形而相機沒動時會沿用\n")
            yaml.safe_dump({k: d[k] for k in ("distance_cm", "pitch", "yaw", "roll", "shape", "fit_cm", "height_fit_cm")}, f, sort_keys=False)
