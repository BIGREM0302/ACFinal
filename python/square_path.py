"""Square perimeter and ordered corner progress in board-normal centimetres."""

import numpy as np


class SquarePath:
    """Sharp scoring geometry. Distance from BL increases along the bottom."""

    def __init__(self, corners):
        self.origin = np.roll(np.asarray(corners, dtype=float), 1, axis=0)
        self.delta = corners - self.origin
        self.length = np.linalg.norm(self.delta, axis=1)
        self.unit = self.delta / self.length[:, None]
        self.ends = np.cumsum(self.length)
        self.total = self.ends[-1]

    def project(self, point):
        along = np.clip(((point-self.origin)*self.unit).sum(axis=1), 0., self.length)
        foot = self.origin + along[:,None]*self.unit
        d2 = ((foot-point)**2).sum(axis=1)
        i = int(d2.argmin())
        return foot[i], np.sqrt(d2[i]), i, along[i], self.ends[i]-self.length[i]+along[i]


class SquareFollower:
    def __init__(self, corners, tuning, limits):
        self.limits = np.array([limits["max_x"],limits["max_z"]])
        self.corners = np.array(corners, dtype=float)
        self.path = SquarePath(self.corners)
        self.tuning = tuning
        self.reset()

    def reset(self):
        self.stamp = self.progress = 0.
        self.count = 0
        self.command = np.zeros(2)
        self.metrics = dict(lap_cm=0., perimeter_cm=self.path.total, corners_passed=0,
                            edge_id=-1, nearest_corner=-1, to_vertex_cm=np.nan,
                            vertex_gap_cm=np.nan, plan_time_s=0., plan_rate=0.,
                            target_speed_cm_s=0., vx_cm_s=np.nan, vz_cm_s=np.nan,
                            trim_x_cm_s=0., trim_z_cm_s=0., ff_x_rc=0., ff_z_rc=0., fb_x_rc=0., fb_z_rc=0.,
                            square_sample=0)

    def _measure(self, edge, along, absolute):
        # Unwrap the absolute projection. Reversing direction subtracts
        # distance. Jitter at a vertex or a stationary frame earns no credit.
        total = self.path.total
        s = absolute-self.start_s
        self.progress = s + total*round((self.progress-s)/total)
        # Require an observation on each outgoing edge in order.
        lap, incoming = divmod(self.start_edge+self.count,4)
        if (self.count < 4 and edge == (incoming+1) % 4 and along >= 8.
                and self.progress >= lap*total+self.path.ends[incoming]-self.start_s):
            self.count += 1

    @property
    def complete(self):
        return self.count == 4 and self.progress >= self.path.total-1e-6
