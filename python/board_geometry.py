"""Camera <-> wall geometry: where the drone is in front of the board, and how far it is away from it.

Board coordinates used by the controller: x to the right [cm] (0 = centre line of the figure), y DOWN [cm] (0 = floor), so
the lowest point of every course figure lies at y = -60 and a circle of 150 cm has its centre at (0, -135).

Two views of the same drone (project.scoring_view, chosen before every flight):
  "camera" : where the camera sees the drone ON the board (line of sight extended to the board, no correction)
  "board"  : the drone projected at right angles onto the board (corrected for its distance from the board)
Both belong to one pinhole model: with the drone `gap` cm in front of the board,
  p_board = foot + (p_camera - foot) * (D - gap) / D,      foot = foot of the camera's perpendicular on the board.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

Vec2 = Tuple[float, float]


# ----------------------------------------------------------------------------------------------------------------------
# Pinhole camera
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class BoardCamera:
    focal_px: float
    cx: float                 # principal point in the picture that the tracker sees (after the crop)
    cy: float
    distance: float = 430.0   # lens to board [cm]
    height: float = 110.0     # lens above the floor [cm]
    offset_x: float = 0.0     # lens to the right of the figure's centre line [cm]
    pitch: float = 0.0        # [rad], + = looks down
    yaw: float = 0.0          # [rad], + = looks to the right
    roll: float = 0.0         # [rad]
    shape: str = "other"      # circle / square / other, recognised by the fit
    fit_cm: float = math.nan  # rms distance between the figure in the picture and the ideal one [cm]
    notes: List[str] = field(default_factory=list)
    height_fit: Optional[float] = None  # height of the lens that the perspective of the square shows [cm]

    def __post_init__(self) -> None:
        self._update()

    def _update(self) -> None:
        cp, sp, cy, sy, cr, sr = (math.cos(self.pitch), math.sin(self.pitch), math.cos(self.yaw), math.sin(self.yaw),
                                  math.cos(self.roll), math.sin(self.roll))
        yaw = np.array([[cy, 0.0, -sy], [0.0, 1.0, 0.0], [sy, 0.0, cy]])
        pitch = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
        roll = np.array([[cr, sr, 0.0], [-sr, cr, 0.0], [0.0, 0.0, 1.0]])
        self.R = roll @ pitch @ yaw   # world (x right, y down, z to the board) -> camera

    @property
    def foot(self) -> Vec2:
        return self.offset_x, -self.height

    def to_plane(self, px: Any, depth: Optional[float] = None) -> np.ndarray:
        """Picture points -> points [cm] on the plane `depth` cm in front of the lens (default: the board itself)."""
        q = np.atleast_2d(np.asarray(px, float))
        d = self.distance if depth is None else float(depth)
        v = np.column_stack([(q[:, 0] - self.cx) / self.focal_px, (q[:, 1] - self.cy) / self.focal_px, np.ones(len(q))]) @ self.R
        return np.column_stack([self.offset_x + v[:, 0] / v[:, 2] * d, -self.height + v[:, 1] / v[:, 2] * d])

    def to_picture(self, p: Any, depth: Optional[float] = None) -> np.ndarray:
        """Points [cm] on the plane `depth` cm in front of the lens -> picture."""
        q = np.atleast_2d(np.asarray(p, float))
        d = self.distance if depth is None else float(depth)
        v = np.column_stack([q[:, 0] - self.offset_x, q[:, 1] + self.height, np.full(len(q), d)]) @ self.R.T
        return np.column_stack([self.cx + self.focal_px * v[:, 0] / v[:, 2], self.cy + self.focal_px * v[:, 1] / v[:, 2]])

    def project(self, p_camera: Vec2, gap: float) -> Vec2:
        """Point where the camera sees the drone on the board -> drone projected at right angles onto the board."""
        k = (self.distance - gap) / self.distance
        fx, fy = self.foot
        return fx + (p_camera[0] - fx) * k, fy + (p_camera[1] - fy) * k

    def to_dict(self) -> Dict[str, Any]:
        r = lambda v, n=5: round(float(v), n)
        return {"focal_px": r(self.focal_px, 1), "distance_cm": r(self.distance, 1), "height_cm": r(self.height, 1),
                "offset_x_cm": r(self.offset_x, 1), "pitch": r(self.pitch), "yaw": r(self.yaw), "roll": r(self.roll),
                "shape": self.shape, "fit_cm": r(self.fit_cm, 2), "height_fit_cm": None if self.height_fit is None else r(self.height_fit, 1)}


# ----------------------------------------------------------------------------------------------------------------------
# Finding the camera pose from the figure on the board
# ----------------------------------------------------------------------------------------------------------------------
def shape_error(p: np.ndarray, shape: str, size: float, center: Vec2) -> np.ndarray:
    """Signed distance [cm] from board points to the ideal circle / square (+ = outside)."""
    q = p - np.asarray(center)
    h = 0.5 * size
    if shape == "circle":
        return np.hypot(q[:, 0], q[:, 1]) - h
    a = np.abs(q) - h
    outside = np.hypot(np.maximum(a[:, 0], 0.0), np.maximum(a[:, 1], 0.0))
    return np.where((a > 0.0).any(axis=1), outside, a.max(axis=1))


def _solve(cam: BoardCamera, names: List[str], residual, x0: List[float], scale: List[float], n_iter: int = 25) -> BoardCamera:
    """Small damped Gauss-Newton fit of the named camera parameters."""
    x = np.array(x0, float)
    s = np.array(scale, float)

    def put(v: np.ndarray) -> None:
        for k, name in enumerate(names):
            setattr(cam, name, float(v[k]))
        cam._update()

    put(x)
    r = residual(cam)
    cost, lam = float(r @ r), 1e-3
    for _ in range(n_iter):
        J = np.empty((len(r), len(x)))
        for k in range(len(x)):
            q = x.copy()
            q[k] += 1e-3 * s[k]
            put(q)
            J[:, k] = (residual(cam) - r) / 1e-3
        A, g = J.T @ J, J.T @ r
        for _ in range(8):
            step = np.linalg.solve(A + lam * np.diag(np.maximum(np.diag(A), 1e-9)), -g) * s
            put(x + step)
            r_new = residual(cam)
            c_new = float(r_new @ r_new)
            if np.isfinite(c_new) and c_new < cost:
                x, r, lam = x + step, r_new, max(1e-9, 0.3 * lam)
                break
            lam *= 6.0
        else:
            break
        if cost - c_new < 1e-7 * (1.0 + cost):
            cost = c_new
            break
        cost = c_new
    put(x)
    return cam


def height_from_square(cam: BoardCamera, pts: np.ndarray, size: float, center: Vec2) -> BoardCamera:
    """The same camera with a free height: seen from above or below, the sides of the square converge."""
    c = BoardCamera(cam.focal_px, cam.cx, cam.cy, cam.distance, cam.height, cam.offset_x, cam.pitch, cam.yaw, cam.roll, "square", cam.fit_cm, list(cam.notes))
    q = np.abs(cam.to_plane(pts) - np.asarray(center))
    straight = np.minimum(q[:, 0], q[:, 1]) < 0.5 * size - 12.0
    res = lambda k: np.clip(np.nan_to_num(shape_error(k.to_plane(pts), "square", size, center)[straight], nan=99.0), -30.0, 30.0)
    names = ["distance", "pitch", "yaw", "roll", "height"]
    _solve(c, names, res, [getattr(cam, n) for n in names], [40.0, 0.05, 0.05, 0.05, 30.0], 60)
    if 80.0 <= c.height <= 170.0:
        c.height_fit, c.fit_cm = c.height, float(np.sqrt(np.mean(res(c) ** 2)))
    return c


def fit_camera(line_px: np.ndarray, cfg: Dict[str, Any], frame_wh: Optional[Tuple[int, int]] = None,
               raw_line_px: Optional[np.ndarray] = None) -> BoardCamera:
    """Camera pose from the white line in the picture.

    Circle and square of 150 cm: distance and all three angles follow from the figure (the tape measure is only a check).
    Any other figure: the pose of the last circle / square is kept as long as the figure stands where it must (lowest point
    60 cm above the floor, centred); otherwise tilt and direction are corrected and the distance comes from the settings.
    """
    ccfg, g = cfg["camera"], cfg.get("geometry", {})
    roi = list(ccfg.get("roi", [0, 0, 0, 0]))
    ox, oy = (float(roi[0]), float(roi[1])) if len(roi) == 4 and roi[2] > 0 and roi[3] > 0 else (0.0, 0.0)
    w, h = float(ccfg.get("width", 1280)), float(ccfg.get("height", 720))
    if frame_wh is not None and (ox, oy) == (0.0, 0.0):
        w, h = float(frame_wh[0]), float(frame_wh[1])
    f = float(g.get("focal_px", 968.0)) * w / 1280.0
    size, low = float(g.get("size_cm", 150.0)), float(g.get("line_low_cm", 60.0))
    center = (0.0, -(low + 0.5 * size))
    base = dict(focal_px=f, cx=0.5 * w - ox, cy=0.5 * h - oy, height=float(g.get("camera_height_cm", 110.0)),
                offset_x=float(g.get("camera_right_cm", 0.0)))
    dist0 = float(g.get("camera_board_cm", 430.0))
    measured = bool(g.get("height_from_line", False))     # lap version P2: the height of the lens is measured, not assumed
    if measured and (g.get("pose") or {}).get("height_fit_cm"):
        base["height"] = float(g["pose"]["height_fit_cm"])   # a circle does not show it: use what the last square has shown
    pts = np.asarray(line_px if raw_line_px is None else raw_line_px, float)
    mid = 0.5 * (pts.min(axis=0) + pts.max(axis=0))

    best: Optional[BoardCamera] = None
    for shape in ("circle", "square"):
        cam = BoardCamera(distance=dist0, **base)
        # First guess: look so that the middle of the figure falls on its place in the picture
        yaw0 = math.atan2(center[0] - cam.offset_x, dist0) - math.atan2(mid[0] - cam.cx, f)
        pitch0 = math.atan2(center[1] + cam.height, dist0) - math.atan2(mid[1] - cam.cy, f)
        size_px = float(np.ptp(pts, axis=0).mean())
        d0 = max(150.0, min(900.0, f * size / max(20.0, size_px)))
        res = lambda c, s=shape: np.clip(np.nan_to_num(shape_error(c.to_plane(pts), s, size, center), nan=99.0), -30.0, 30.0)
        n = 3 if shape == "circle" else 4  # a circle looks the same after any roll of the camera: leave it at zero
        _solve(cam, ["distance", "pitch", "yaw", "roll"][:n], res, [d0, pitch0, yaw0, 0.0][:n], [40.0, 0.05, 0.05, 0.05][:n])
        e = shape_error(cam.to_plane(pts), shape, size, center)
        if shape == "square":  # the extraction rounds corners a little; judge the straight parts
            q = np.abs(cam.to_plane(pts) - np.asarray(center))
            e = e[np.minimum(q[:, 0], q[:, 1]) < 0.5 * size - 12.0]
        cam.shape, cam.fit_cm = shape, float(np.sqrt(np.mean(e**2))) if len(e) else 99.0
        if best is None or cam.fit_cm < best.fit_cm:
            best = cam
    tol = float(g.get("shape_tolerance_cm", 1.1))
    if best.fit_cm <= tol and abs(best.roll) < 0.12:
        if best.shape == "square":
            free = height_from_square(best, pts, size, center)
            best.height_fit = free.height_fit
            if measured and best.height_fit is not None:
                free.notes.append(f"由方形的透視算出鏡頭離地 {free.height:.0f} cm")
                best = free
        else:
            best.height_fit = (g.get("pose") or {}).get("height_fit_cm")
        d = best.distance - dist0
        best.notes.append(f"圖形辨識為{'圓形' if best.shape == 'circle' else '方形'}（與理想 {size:.0f} cm 圖形平均差 {best.fit_cm:.2f} cm）")
        if abs(d) > 12.0:
            best.notes.append(f"由圖形大小算出鏡頭離板 {best.distance:.0f} cm，與設定的 {dist0:.0f} cm 不同；已採用算出的值")
        return best

    # Any other figure
    pose = g.get("pose") or {}
    cam = BoardCamera(distance=float(pose.get("distance_cm", dist0)), pitch=float(pose.get("pitch", 0.0)),
                      yaw=float(pose.get("yaw", 0.0)), roll=float(pose.get("roll", 0.0)), **base)
    p = cam.to_plane(pts)
    off_low, off_x = float(p[:, 1].max()) + low, 0.5 * float(p[:, 0].min() + p[:, 0].max())
    if pose and abs(off_low) <= 6.0 and abs(off_x) <= 8.0:
        cam.notes.append("多邊形：沿用上次圓形／方形校正的相機姿態")
    else:
        roll = cam.roll
        res = lambda c: np.array([c.to_plane(pts)[:, 1].max() + low, 0.5 * np.ptp(c.to_plane(pts)[:, 0]) + c.to_plane(pts)[:, 0].min()])
        yaw0 = math.atan2(-cam.offset_x, cam.distance) - math.atan2(mid[0] - cam.cx, f)
        pitch0 = math.atan2(center[1] + cam.height, cam.distance) - math.atan2(mid[1] - cam.cy, f)
        _solve(cam, ["pitch", "yaw"], res, [pitch0, yaw0], [0.05, 0.05])
        cam.roll = roll
        cam._update()
        cam.notes.append(f"多邊形：以最低點離地 {low:.0f} cm、左右置中、鏡頭離板 {cam.distance:.0f} cm 決定相機姿態")
    cam.shape, cam.fit_cm = "other", math.nan
    p = cam.to_plane(pts)
    cam.notes.append(f"圖形尺寸約 {np.ptp(p[:, 0]):.0f} x {np.ptp(p[:, 1]):.0f} cm")
    return cam


# ----------------------------------------------------------------------------------------------------------------------
# Distance between drone and board
# ----------------------------------------------------------------------------------------------------------------------
class SilhouetteWidth:
    """Size of the drone in the picture with sub-pixel resolution: standard deviation of its dark pixels along x.

    The red channel is bright on white paper and on red tape, so the figure on the board does not disturb it. The bounding
    box jumps by whole pixels (1 px = 8 cm of distance); this measure is ten times finer.
    """

    HALF_W, HALF_H, CORE = 44, 17, 26

    def __init__(self) -> None:
        self.bg: Optional[np.ndarray] = None
        self._acc: List[np.ndarray] = []

    @staticmethod
    def _red(frame: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(frame[:, :, 2], (3, 3), 0.7).astype(np.float32)

    def learn(self, frame: np.ndarray) -> None:
        self._acc = (self._acc + [self._red(frame)])[-9:]
        self.bg = np.median(np.stack(self._acc), axis=0).astype(np.float32)
        self.dark = 0.5 * float(np.median(self.bg))

    def measure(self, frame: np.ndarray, center_px: Optional[Vec2]) -> Optional[float]:
        if self.bg is None or center_px is None or self.bg.shape != frame.shape[:2]:
            return None
        h, w = self.bg.shape
        x, y = int(round(center_px[0])), int(round(center_px[1]))
        r, ry, c = self.HALF_W, self.HALF_H, self.CORE
        if x - r < 0 or x + r + 1 > w or y - ry < 0 or y + ry + 1 > h:
            return None
        s = np.s_[y - ry : y + ry + 1, x - r : x + r + 1]
        b = self.bg[s]
        if float(np.mean(b[:, r - c : r + c + 1] < self.dark)) > 0.01:  # something black behind the drone (the cross in the
            return None                                                 # middle of the board): its outline cannot be told apart
        now = cv2.GaussianBlur(frame[s][:, :, 2], (3, 3), 0.7).astype(np.float32)
        d = np.clip((b - now) / np.maximum(b, 60.0), 0.0, 1.0)
        d[d < 0.12] = 0.0
        col = d.sum(axis=0)[r - c : r + c + 1]
        tot = float(col.sum())
        if tot < 40.0:
            return None
        xs = np.arange(-c, c + 1)
        m = float((col * xs).sum()) / tot
        return math.sqrt(max(0.0, float((col * (xs - m) ** 2).sum()) / tot))


class GapEstimator:
    """Distance drone - board [cm] from two independent sensors.

    1. Size in the picture: smooth, but the view from below or above shifts it by up to 10 cm.
    2. Height: the drone's own range finder gives its true height, the camera the height at which it appears on the board.
       Away from the camera's own height their ratio gives the distance; an error of 1 cm in height means 4 cm of distance.
    A Kalman filter with the states [gap, rate, offset of sensor 1, height error of sensor 2] combines them. The height error
    has the opposite effect above and below the camera, so it becomes visible during the lap.
    """

    def __init__(self, cam: BoardCamera, start_gap: float, size_const: float = 4500.0):
        self.cam, self.g0, self.k0 = cam, float(start_gap), float(size_const)
        self.reset()

    def reset(self) -> None:
        self.x = np.array([self.g0, 0.0, 0.0, 0.0])
        self.P = np.diag([6.0**2, 4.0**2, 5.0**2, 2.0**2])
        self._ref: List[float] = []
        self.size_ref: Optional[float] = None    # silhouette width [px] at the starting distance
        self._tof_off: List[float] = []
        self.gap_size = self.gap_tof = math.nan  # the two single measurements (logged)
        self._bad = 0

    @property
    def gap(self) -> float:
        return float(max(5.0, min(170.0, self.x[0])))

    @property
    def rate(self) -> float:
        return float(self.x[1])

    def _update(self, h: np.ndarray, z: float, r: float, gate: float) -> bool:
        y = z - float(h @ self.x)
        s = float(h @ self.P @ h) + r * r
        if abs(y) > gate * math.sqrt(s):
            return False
        k = self.P @ h / s
        self.x = self.x + k * y
        self.P = self.P - np.outer(k, h @ self.P)
        self.P = 0.5 * (self.P + self.P.T)
        return True

    def collect_reference(self, size_px: Optional[float], p_camera: Vec2, tof_cm: Optional[float]) -> None:
        """While the drone still hovers above its starting mark: its size there, and the offset of the range finder."""
        if size_px is not None:
            self._ref.append(float(size_px))
        if tof_cm is not None and 25.0 < tof_cm < 250.0:
            true_h = self.cam.height + (-p_camera[1] - self.cam.height) * (self.cam.distance - self.g0) / self.cam.distance
            if -8.0 < true_h - tof_cm < 14.0:
                self._tof_off.append(true_h - float(tof_cm))

    def lock_reference(self) -> None:
        """Mean of this flight's reference (assumes the drone stands on its mark) and the drone's known size."""
        known = self.k0 / (self.cam.distance - self.g0)
        now = float(np.median(self._ref)) if len(self._ref) >= 5 else known
        self.size_ref = 0.5 * (max(0.93 * known, min(1.07 * known, now)) + known)

    def update(self, dt: float, size_px: Optional[float], p_camera: Optional[Vec2], tof_cm: Optional[float]) -> float:
        if self.size_ref is None:
            return self.gap
        dt = max(1e-3, min(0.2, dt))
        F = np.eye(4)
        F[0, 1], F[1, 1], F[2, 2] = dt, 1.0 - min(1.0, dt / 2.0), 1.0 - dt / 8.0
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + np.diag([1.0 * dt, 14.0**2 * dt, 3.0**2 * dt, 0.2**2 * dt])
        D = self.cam.distance
        if size_px is not None and size_px > 4.0:
            self.gap_size = D - (D - self.g0) * self.size_ref / size_px
            ok = self._update(np.array([1.0, 0.0, 1.0, 0.0]), self.gap_size, 7.0, 2.5)
            self._bad = 0 if ok else self._bad + 1
            if self._bad > 20:  # it stays different: believe it slowly instead of never
                self.P[0, 0] += 100.0
                self._bad = 0
        if tof_cm is not None and p_camera is not None and 25.0 < tof_cm < 280.0:
            over = -p_camera[1] - self.cam.height       # apparent height above the lens
            if abs(over) > 35.0:
                off = float(np.median(self._tof_off)) if len(self._tof_off) >= 5 else 0.0
                self.gap_tof = D - D * (tof_cm + off - self.cam.height) / over
                if -40.0 < self.gap_tof < 170.0:
                    self._update(np.array([1.0, 0.0, 0.0, -D / over]), self.gap_tof, 3.0 * D / abs(over), 3.0)
        self.x[0] = max(5.0, min(170.0, self.x[0]))
        self.x[2], self.x[3] = max(-25.0, min(25.0, self.x[2])), max(-6.0, min(6.0, self.x[3]))
        return self.gap
