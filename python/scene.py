"""What the controller sees: the figure on the board and the drone in one common coordinate system [cm].

`BoardScene` uses the pinhole model of board_geometry.py (any closed figure, both scoring views, measured distance from the
board). `FlatScene` keeps the old picture coordinates (open course of Theme 2 with Claude's own laser guidance, or
geometry.enabled: false).
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from board_geometry import BoardCamera, GapEstimator, SilhouetteWidth, fit_camera
from depth_loop import GapLoop, SpanWidth, gap_from_span
from track_extractor import SceneReference

Vec2 = Tuple[float, float]
DRONE_W = 17.5  # width of the Tello with propeller guards [cm]
VIEW_NAMES = {"camera": "攝影機畫面（不修正）", "board": "正對板子（投影修正）", "middle": "折衷（修正一半）"}


def white_line(shape: str, size: float = 150.0, low: float = 60.0) -> Optional[np.ndarray]:
    """The white line on the board [cm], corners not rounded. None for figures whose size is not known beforehand."""
    if shape == "circle":
        a = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False)
        return np.column_stack([0.5 * size * np.cos(a), -(low + 0.5 * size) - 0.5 * size * np.sin(a)])
    if shape == "square":
        h, n = 0.5 * size, int(size)
        c = np.array([[h, -low], [h, -low - size], [-h, -low - size], [-h, -low]])
        return np.vstack([a + (b - a) * np.arange(n)[:, None] / n for a, b in zip(c, np.roll(c, -1, axis=0))])
    return None


class FlatScene:
    """Picture coordinates scaled by px2cm, no geometry."""

    geometric = False
    loop = None

    def __init__(self, cfg: Dict[str, Any], ref: SceneReference, frames: List[np.ndarray]):
        self.ref = self.ref_px = ref
        self.px2cm = float(cfg["camera"]["px2cm"])
        self.view = "camera"
        self.launch_px = (float(ref.waypoints_px[0, 0]), float(ref.waypoints_px[0, 1]))
        self.gap_cm: Optional[float] = None
        self.gap_rate = 0.0
        cfg["project"]["view_gain"] = 1.14  # the drone flies about 50 cm in front of the board

    def begin_takeoff(self) -> None: ...
    def lock(self) -> None: ...
    def observe(self, frame: np.ndarray, raw_px: Optional[Vec2], tof: Optional[float], dt: float, airborne: bool) -> None: ...

    def sent(self, rc: Tuple[int, int, int, int]) -> None: ...

    def to_mission(self, px: Optional[Vec2]) -> Optional[Vec2]:
        return px

    def to_picture(self, p: Optional[Vec2]) -> Optional[Vec2]:
        return p

    def record(self, raw_px: Optional[Vec2]) -> Dict[str, float]:
        return {}


class BoardScene:
    geometric = True

    def __init__(self, cfg: Dict[str, Any], ref: SceneReference, frames: List[np.ndarray]):
        g = cfg["geometry"]
        h, w = frames[0].shape[:2]
        self.ref_px, self.px2cm = ref, 1.0
        self.cam: BoardCamera = fit_camera(ref.waypoints_px, cfg, (w, h))
        self.view = str(cfg["project"].get("scoring_view", "board")).lower()
        self.gap_ref = float(g.get("body_board_cm", 65.0))
        self.scale = (self.cam.distance - self.gap_ref) / self.cam.distance  # cm of flight per cm seen on the board
        self.half = (self.cam.distance - 0.5 * self.gap_ref) / self.cam.distance   # "middle": corrected for half of the distance
        cfg["project"]["view_gain"] = 1.0 if self.view == "board" else round((self.half if self.view == "middle" else 1.0) / self.scale, 4)
        cfg["project"]["camera_fit"] = self.cam.to_dict()

        line = self.cam.to_plane(ref.waypoints_px)
        join = float(g.get("join_height_cm", 88.0))
        if self.cam.shape == "circle":
            join = float(g.get("join_height_circle_cm", join))
        k = self._launch_index(line, join)
        self.line = np.roll(line, -k, axis=0)
        self.ref = replace(ref, waypoints_px=self.line, circle_params=None)
        self.white = white_line(self.cam.shape, float(g.get("size_cm", 150.0)), float(g.get("line_low_cm", 60.0)))   # what the score is measured to
        if self.white is None:
            self.white = self.line if ref.sharp_px is None else self.cam.to_plane(ref.sharp_px)
        self.launch = (float(self.line[0, 0]), float(self.line[0, 1]))   # where the lap starts, control coordinates
        fx = self.cam.foot[0]
        k = 1.0 if self.view == "board" else self.scale / self.half if self.view == "middle" else self.scale
        self.launch_x = self.launch[0] if self.view == "board" else fx + (self.launch[0] - fx) * k  # on the floor
        self.place_px = tuple(float(v) for v in self.cam.to_picture([(self.launch_x, -5.0)], self.cam.distance - self.gap_ref)[0])
        self.size, self.span = SilhouetteWidth(), SpanWidth()
        for f in frames:
            self.size.learn(f)
            self.span.learn(f)
        self.gap = GapEstimator(self.cam, self.gap_ref, float(cfg["drone"].get("size_const", 4500.0)))
        # Lap version P2 holds the distance with its own observer and controller (depth_loop.py)
        self.loop = GapLoop(self.cam, self.gap_ref, cfg) if str(cfg["controller"].get("gap_law", "pi")) == "model" else None
        self.gap_cm: Optional[float] = None
        self.gap_rate = 0.0
        # P1 only records the width for the score, P2 stays as it flew, P3 corrects the brightness when the light has changed
        self.span.relight = "auto" if self.loop is None or bool(cfg["controller"]["gap_loop"].get("relight", False)) else ""
        self.size_px: Optional[float] = None
        self.span_px: Optional[float] = None
        self.locked = False
        self._t_air = 0.0

    def launch_on_line(self, view: str) -> float:
        """Where the launch mark on the floor appears on the board in the given view [cm from the centre line]."""
        fx = self.cam.foot[0]
        return self.launch_x if view == "board" else fx + (self.launch_x - fx) / self.scale

    @property
    def launch_px(self) -> Vec2:
        return self.to_picture(self.launch)

    def _launch_index(self, line: np.ndarray, height: float) -> int:
        """Point on the right-hand side where the line climbs through the hovering height (counter-clockwise lap)."""
        if self.view != "board":
            height = self.cam.height + (height - self.cam.height) * (self.half if self.view == "middle" else 1.0) / self.scale
        y, nxt = line[:, 1], np.roll(line, -1, axis=0)
        up = np.where((y >= -height) & (nxt[:, 1] < -height))[0]
        if not len(up):
            return int(np.argmax(y))
        return int(up[np.argmax(line[up, 0])])

    # -- measurements --------------------------------------------------------------------------------------------------
    def begin_takeoff(self) -> None:
        self.gap.reset()
        if self.loop is not None:
            self.loop.reset()
        self.locked, self._t_air = False, 0.0
        self.gap_cm, self.gap_rate = self.gap_ref, 0.0

    def lock(self) -> None:
        """RC control starts now: from here on the distance is measured, before that the drone stands above its mark."""
        if not self.locked:
            self.gap.lock_reference()
            self.locked = True

    def observe(self, frame: np.ndarray, raw_px: Optional[Vec2], tof: Optional[float], dt: float, airborne: bool) -> None:
        """Once per camera frame while the drone flies; `tof` only when a new telemetry packet has arrived."""
        self.fuse(self.size.measure(frame, raw_px), raw_px, tof, dt, airborne, self.span.measure(frame, raw_px))

    def sent(self, rc: Tuple[int, int, int, int]) -> None:
        """The command that was really sent with this frame."""
        if self.loop is not None:
            self.loop.mark_sent(rc[1])

    def fuse(self, size_px: Optional[float], raw_px: Optional[Vec2], tof: Optional[float], dt: float, airborne: bool,
             span_px: Optional[float] = None) -> None:
        self.size_px, self.span_px = size_px, span_px
        if not airborne:
            return
        p = None if raw_px is None else tuple(float(v) for v in self.cam.to_plane([raw_px])[0])
        if not self.locked:
            self._t_air += dt
            if p is not None and self._t_air > 1.2 and abs(p[0] * self.scale - self.launch_x) < 35.0:
                self.gap.collect_reference(self.size_px, p, tof)
                if self.loop is not None:     # the drone may already drift: follow it from the first moment
                    self.loop.collect_reference(p, tof)
                    self.gap_cm = self.loop.update(dt, self.span_px, p, None)
            return
        if self.loop is not None:
            self.gap_cm, self.gap_rate = self.loop.update(dt, self.span_px, p, tof), self.loop.rate
            return
        self.gap_cm = self.gap.update(dt, self.size_px, p, tof)
        self.gap_rate = self.gap.rate

    def to_mission(self, px: Optional[Vec2]) -> Optional[Vec2]:
        if px is None:
            return None
        c = self.cam.to_plane([px])[0]
        if self.view == "camera":
            return float(c[0]), float(c[1])
        gap = self.gap_ref if self.gap_cm is None else self.gap_cm
        return self.cam.project((float(c[0]), float(c[1])), 0.5 * gap if self.view == "middle" else gap)

    def to_picture(self, p: Optional[Vec2]) -> Optional[Vec2]:
        """Where a point of the control coordinates appears in the picture (for the drone at its present distance)."""
        if p is None:
            return None
        q = self.line_in_picture(np.array([p], float))[0]
        return float(q[0]), float(q[1])

    def line_in_picture(self, pts: np.ndarray) -> np.ndarray:
        if self.view == "camera":
            return self.cam.to_picture(pts)
        gap = self.gap_ref if self.gap_cm is None else self.gap_cm
        return self.cam.to_picture(pts, self.cam.distance - (0.5 * gap if self.view == "middle" else gap))

    def record(self, raw_px: Optional[Vec2]) -> Dict[str, float]:
        """Both views of the drone and the distance sensors, for the log."""
        nan = math.nan
        out = dict(x_camera_cm=nan, y_camera_cm=nan, x_board_cm=nan, y_board_cm=nan, gap_cm=nan if self.gap_cm is None else self.gap_cm,
                   gap_size_cm=self.gap.gap_size, gap_tof_cm=(self.loop or self.gap).gap_tof, size_px=nan if self.size_px is None else self.size_px,
                   span_px=nan if self.span_px is None else self.span_px, gap_span_cm=nan)
        if raw_px is not None:
            c = tuple(float(v) for v in self.cam.to_plane([raw_px])[0])
            b = self.cam.project(c, self.gap_ref if self.gap_cm is None else self.gap_cm)
            out.update(x_camera_cm=c[0], y_camera_cm=c[1], x_board_cm=b[0], y_board_cm=b[1])
            if self.span_px is not None:
                out["gap_span_cm"] = gap_from_span(self.cam, self.span_px, c)
        return out


def make_scene(cfg: Dict[str, Any], ref: SceneReference, frames: List[np.ndarray]) -> Any:
    if ref.closed_loop and bool(cfg.get("geometry", {}).get("enabled", False)):
        return BoardScene(cfg, ref, frames)
    return FlatScene(cfg, ref, frames)


# ----------------------------------------------------------------------------------------------------------------------
# Test pictures with the true proportions of the course
# ----------------------------------------------------------------------------------------------------------------------
def figure(name: str) -> np.ndarray:
    """Corner points [cm] (x right, y down, floor = 0) of the test figures; all of them fit into 150 x 150 cm."""
    c = np.array([0.0, -135.0])
    ngon = lambda n, r, a0: np.array([[r * math.cos(a), -r * math.sin(a)] for a in np.radians(a0 + 360.0 / n * np.arange(n))])
    if name == "square":
        p = np.array([[75, 75], [75, -75], [-75, -75], [-75, 75]], float)
    elif name == "rectangle":
        p = np.array([[75, 75], [75, -25], [-75, -25], [-75, 75]], float)
    elif name == "triangle":
        p = np.array([[75, 75], [0, -55], [-75, 75]], float)
    elif name == "diamond":
        p = ngon(4, 75.0, 270.0)
    elif name == "pentagon":
        p = ngon(5, 75.0, 90.0)
        p[:, 1] += 75.0 - p[:, 1].max()
    elif name == "hexagon":
        p = ngon(6, 75.0, 0.0)
        p[:, 1] += 75.0 - p[:, 1].max()
    elif name == "octagon":
        p = ngon(8, 75.0 / math.cos(math.pi / 8), 22.5)
    elif name == "star":
        a, b = ngon(5, 75.0, 90.0), ngon(5, 40.0, 126.0)
        p = np.empty((10, 2))
        p[0::2], p[1::2] = a, b
        p[:, 1] += 75.0 - p[:, 1].max()
    elif name == "lshape":
        p = np.array([[75, 75], [75, 0], [0, 0], [0, -75], [-75, -75], [-75, 75]], float)
    elif name == "ellipse":
        t = np.linspace(0, 2 * math.pi, 120, endpoint=False)
        p = np.column_stack([75 * np.cos(t), -50 * np.sin(t) + 25])
    else:  # circle
        t = np.linspace(0, 2 * math.pi, 180, endpoint=False)
        p = np.column_stack([75 * np.cos(t), -75 * np.sin(t)])
    return p + c


FIGURES = ("circle", "square", "rectangle", "triangle", "diamond", "pentagon", "hexagon", "octagon", "star", "lshape", "ellipse")


def board_picture(name: str, width: int = 1280, height: int = 720, pitch_deg: float = 4.2, yaw_deg: float = 0.0) -> np.ndarray:
    """The board as the real camera sees it from 430 cm: red band of 20 cm with the white line in its middle."""
    cam = BoardCamera(968.0 * width / 1280.0, 0.5 * width, 0.5 * height, pitch=math.radians(pitch_deg), yaw=math.radians(yaw_deg))
    img = np.full((height, width, 3), (196, 200, 203), np.uint8)
    area = lambda q: np.round(cam.to_picture(np.array(q, float))).astype(np.int32)
    cv2.fillPoly(img, [area([(-600, 0), (600, 0), (600, 60), (-600, 60)])], (120, 145, 165))
    cv2.fillPoly(img, [area([(-95, -230), (95, -230), (95, -40), (-95, -40)])], (228, 229, 231))
    pts = cam.to_picture(figure(name))
    k = cam.focal_px / cam.distance
    line = [np.round(pts * 16).astype(np.int32).reshape(-1, 1, 2)]
    cv2.polylines(img, line, True, (38, 30, 178), int(round(20 * k)), cv2.LINE_AA, 4)
    cv2.polylines(img, line, True, (222, 224, 226), max(3, int(round(2.0 * k))), cv2.LINE_AA, 4)
    if name in ("circle", "square"):
        cv2.drawMarker(img, tuple(int(v) for v in cam.to_picture([(0, -135)])[0]), (60, 60, 60), cv2.MARKER_CROSS, 22, 3)
    return cv2.GaussianBlur(img, (3, 3), 0.6)
