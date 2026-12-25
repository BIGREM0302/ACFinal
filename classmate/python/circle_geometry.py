"""Circle-local projection between raw ROI pixels and board-normal centimetres.

Controller coordinates are (right, down) = (x, -height), in cm. The legacy
mission accepts any isotropic plane with its unit scale, so we pass 1 cm/unit.
Only the camera boundary sees perspective. All distances are along the board
normal, independent of the optical axis, the ROI crop and the frame centre.
"""
from dataclasses import dataclass, replace
import math

import cv2
import numpy as np

from track_extractor import extract_red_masks


def _map(matrix, points):
    p = np.asarray(points, dtype=float)
    q = p @ matrix[:, :2].T + matrix[:, 2]
    return q[..., :2] / q[..., 2:]


def _white_ellipse(frame, scene, track):
    """Prefer the unsmoothed white stripe to the slightly shrunken smoothed path."""
    center = np.asarray(scene.circle_params[:2])
    radius = scene.circle_params[2]
    mask, raw = extract_red_masks(frame, track)
    y, x = np.nonzero((raw == 0) & (cv2.erode(mask, np.ones((7, 7), np.uint8)) > 0))
    points = np.column_stack((x, y))
    points = points[abs(np.linalg.norm(points - center, axis=1) - radius) < .09 * radius]
    if len(points) >= radius * 2:
        angles = np.arctan2(*(points - center).T)
        if np.histogram(angles, bins=24, range=(-np.pi, np.pi))[0].min() >= 3:
            return cv2.fitEllipse(points.astype('f')), "stripe"
    return cv2.fitEllipse(scene.waypoints_px.astype('f')), "extracted"


def _cross(frame, center, radius):
    """The black centre mark gives the projected physical centre of the circle."""
    x, y = np.rint(center).astype(int)
    k = round(.22 * radius)
    patch = frame[y-k:y+k+1, x-k:x+k+1]
    if patch.shape[:2] != (2*k+1, 2*k+1):
        return None
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    dark = gray < np.median(gray) * .60
    _, _, stats, centroids = cv2.connectedComponentsWithStats(dark.astype('uint8'))
    for (_, _, w, h, area), c in zip(stats[1:], centroids[1:]):
        if (.10*radius < min(w,h) <= max(w,h) < .38*radius
                and .10 < area/(w*h) < .65 and np.linalg.norm(c-k) < .05*radius):
            return c + (x-k, y-k)
    return None


def board_matrix(ellipse, cross, radius, center_height):
    """Map a metric circle to its conic, fixing the centre with the cross.

    Whitening the ellipse leaves a unit disk. A projective disk transform
    maps zero to the observed mark while preserving every boundary point's
    unit radius. Assume a level camera for the remaining in-plane rotation.
    No cross means an affine ellipse approximation, recorded explicitly.
    """
    center, diameters, angle = ellipse
    a = math.radians(angle)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    axes = rot @ np.diag(np.asarray(diameters) / 2.) @ rot.T
    v = np.zeros(2) if cross is None else np.linalg.solve(axes, np.subtract(cross, center))
    s = math.sqrt(1. - v @ v)
    disk = np.eye(3)
    disk[:2,:2] = s*np.eye(2) + np.outer(v,v)/(1+s)
    disk[2,:2] = disk[:2,2] = v
    to_image = np.eye(3)
    to_image[:2,:2], to_image[:2,2] = axes, center
    unit = np.array([[1., 0., 0.], [0., 1., center_height], [0., 0., radius]])
    return to_image @ disk @ unit


@dataclass
class CircleGeometry:
    board_cm: float
    gap_cm: float
    foot: np.ndarray
    center_height: float
    radius: float
    matrix: np.ndarray
    inverse: np.ndarray
    fit: str
    distance: float
    side_growth: float

    @classmethod
    def calibrate(cls, cfg, scene, frame):
        g = cfg["circle_geometry"]
        board, gap = float(g["camera_board_cm"]), float(g["body_board_cm"])
        radius = float(g["diameter_cm"]) / 2
        height = float(g["bottom_cm"]) + radius
        foot = np.array([g["camera_right_cm"], -g["camera_height_cm"]], dtype=float)
        if not (0 < gap < board and radius > 0 and np.isfinite([board, height, *foot]).all()):
            raise ValueError("Check circle_geometry distances in cm")
        ellipse, source = _white_ellipse(frame, scene, cfg["vision_track"])
        cross = _cross(frame, ellipse[0], np.mean(ellipse[1]) / 2)
        matrix = board_matrix(ellipse, cross, radius, height)
        fit = source + ("+cross" if cross is not None else "+affine")
        return cls(board, gap, foot, height, radius, matrix, np.linalg.inv(matrix),
                   fit, board-gap,
                   float(g.get("side_growth_ratio", 0.)))

    @property
    def nominal(self):
        return self.board_cm - self.gap_cm

    def ray(self, pixels):
        """Intersection of camera rays with the board itself."""
        return _map(self.inverse, pixels)

    def position(self, pixels, distance=None):
        depth = self.distance if distance is None else distance
        return self.foot + (self.ray(pixels) - self.foot) * (depth / self.board_cm)

    def pixels(self, points, distance=None):
        depth = self.distance if distance is None else distance
        rays = self.foot + (np.asarray(points) - self.foot) * (self.board_cm / depth)
        return _map(self.matrix, rays)

    def radial(self, points):
        return np.linalg.norm(np.asarray(points) + [0., self.center_height], axis=-1) - self.radius

    def front_span(self, pixels, span):
        """Reduce oblique silhouette bias using the observed ray, never the SIM state."""
        if pixels is None or span is None:
            return span
        lateral = abs(self.position(pixels, self.nominal)[0] - self.foot[0])
        return float(span / (1. + self.side_growth * min(1., lateral / self.radius)))

    def path(self, count, ccw=True, start_x=0.):
        a = np.arange(count) * (2*np.pi/count) * (1 if ccw else -1)
        if start_x:
            a += math.asin(start_x / self.radius)
        return self.radius * np.column_stack((np.sin(a), np.cos(a))) - [0., self.center_height]

    def control_scene(self, scene, cfg):
        t = cfg["vision_track"]
        count = max(24, round(2*np.pi*self.radius / t["waypoint_spacing_cm"]))
        start_x = cfg["project"].get("launch", {}).get("x_cm", 0.)
        path = self.path(count, t["loop_direction"] == "ccw", start_x)
        return replace(scene, waypoints_px=path, circle_params=(0., -self.center_height, self.radius))

    def image_scene(self, control):
        return replace(control, waypoints_px=self.pixels(control.waypoints_px), circle_params=None)

    def update_depth(self, dt, width, reference, fresh):
        """Width is relative to ascent only. Hold the last plane on missing samples.

        Use the most recent valid filtered measurement. Limit the estimate's
        movement so that a one-frame pose/segmentation change cannot jerk X/Z.
        This does not command pitch or make any landing decision.
        """
        if not fresh or not reference or not width:
            return False
        ratio = width / reference
        if not .80 <= ratio <= 1.20:
            return False
        target = self.nominal / ratio
        delta = min(35., max(-35., target - self.nominal))
        step = min(.10, max(0., dt))
        shift = (self.nominal + delta - self.distance) * (1. - math.exp(-step / .32))
        self.distance += max(-25.*step, min(25.*step, shift))
        return True

    def metadata(self, scene, shape):
        h, w = shape[:2]
        p = self.pixels(scene.waypoints_px)
        floor = self.pixels([scene.waypoints_px[0,0], 0.])
        margin = min(p[:,0].min(), w-1-p[:,0].max(), p[:,1].min(), h-1-p[:,1].max())
        return dict(fit=self.fit, control_axes="right_cm, negative_height_cm",
                    board_to_roi=self.matrix.tolist(), nominal_camera_body_cm=self.nominal,
                    path_margin_px=round(float(margin),1), floor_center_px=floor.tolist(),
                    roi_size=[w,h], floor_margin_px=round(float(h-1-floor[1]),1))
