"""Square camera model. World coordinates are (right, negative height) in cm."""
from dataclasses import replace
import math

import cv2
import numpy as np


def _map(matrix, points):
    p = np.asarray(points, dtype=float)
    q = p @ matrix[:, :2].T + matrix[:, 2]
    return q[..., :2] / q[..., 2:]


class SquareGeometry:
    """Fit board homography from all four white intersections in BR, TR, TL, BL order."""

    def __init__(self, cfg, scene):
        g = cfg["square_geometry"]
        self.board_cm = g["camera_board_cm"]
        self.gap_cm = g["body_board_cm"]
        self.bottom = g["bottom_cm"]
        self.half = g["side_cm"]/2
        self.start_x = self.half
        self.foot = np.array([g["camera_right_cm"], -g["camera_height_cm"]], float)
        self.side_growth = g["side_growth_ratio"]
        if not (0 < self.gap_cm < self.board_cm and self.half > 0
                and np.isfinite([*self.foot, self.bottom, self.half, self.board_cm]).all()):
            raise ValueError("Check square_geometry distances")
        self.distance = self.nominal
        self.center = np.array([0., -self.bottom-self.half])
        self.vertices = self.center + self.half*np.array([[1,1],[1,-1],[-1,-1],[-1,1]])
        self.matrix = cv2.getPerspectiveTransform(self.vertices.astype("float32"),
                                                  scene.corners_px.astype("float32"))
        self.inverse = np.linalg.inv(self.matrix)

    @property
    def floor_target(self):
        return self.pixels([self.start_x,-2.5],self.nominal)

    def handoff_offset(self, point):
        # The SDK's nominal hover height is independent of the track bottom.
        return np.asarray(point)-[self.start_x,-80.]

    def control_scene(self, scene):
        n = len(scene.waypoints_px)//4
        legs = np.roll(self.vertices,-1,axis=0)-self.vertices
        waypoints = self.vertices[:,None] + legs[:,None]*(np.arange(n)/n)[:,None]
        # Same waypoint indexing as the detected track. One control unit is one cm.
        return replace(scene, corners_px=self.vertices,
                       waypoints_px=np.roll(waypoints.reshape(-1,2),n//2,axis=0))

    def image_scene(self, control):
        return replace(control, corners_px=self.pixels(self.vertices),
                       waypoints_px=self.pixels(control.waypoints_px))

    def error(self, points):
        """Signed distance to four finite edges. Positive outside, negative inside."""
        d = np.abs(np.asarray(points)-self.center)-self.half
        return np.linalg.norm(np.maximum(d,0.),axis=-1)+np.minimum(d.max(axis=-1),0.)

    def red_margin(self, mask, *, right=False):
        # Estimate each relevant outer edge separately, away from the corners.
        y,x = np.nonzero(mask)
        u,v = self.ray(np.c_[x,y]).T
        along,offset = (v-self.center[1],u-self.half) if right else (u,v+self.bottom)
        good = (np.abs(along)<self.half*.72) & (offset>0) & (offset<self.half*.30)
        if not good.any():
            raise ValueError("No right red edge" if right else "No lower red edge")
        bounds = np.zeros(2*int(self.half)+3)
        np.maximum.at(bounds, np.rint(along[good]).astype(int)+int(self.half)+1, offset[good])
        return float(np.median(bounds[bounds>0]))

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

    def front_span(self, pixels, span):
        """Reduce oblique silhouette bias using the observed ray, never the SIM state."""
        if pixels is None or span is None:
            return span
        lateral = abs(self.position(pixels, self.nominal)[0] - self.foot[0])
        return float(span / (1. + self.side_growth * min(1., lateral / self.half)))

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
        floor = self.pixels([self.start_x, 0.],self.nominal)
        margin = min(p[:,0].min(), w-1-p[:,0].max(), p[:,1].min(), h-1-p[:,1].max())
        return dict(fit="four_white_corners", control_axes="right_cm, negative_height_cm",
                    board_to_roi=self.matrix.tolist(), nominal_camera_body_cm=self.nominal,
                    path_margin_px=round(float(margin),1), floor_center_px=floor.tolist(),
                    launch_x_cm=self.start_x, placement_px=self.floor_target.tolist(),
                    roi_size=[w,h], floor_margin_px=round(float(h-1-floor[1]),1))
