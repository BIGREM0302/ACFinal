"""R-only SIM scenarios fitted to session 20261223_190119. No hardware code.

A first flight is an observed response pattern, not a battery classifier.
Motion after handoff is always integrated from the simulated controller.
"""
import math
import numpy as np


# Entry X, estimated ToF offset, and pre-control height at 10 Hz starting
# 0.6 s after sending takeoff. Values are rounded from projected centroids.
CLIMBS = {
    "R3-b": (47.1,1.4,[4.6,5,7.5,13.6,21.3,29.5,37.5,45,51.5,56.7,60.8,63.6,
                        65.5,66.6,67.2,67.4,67.5,67.5,67.5,67.7,68.2,68.9,69.7,70.7]),
    "R2-b": (48.4,1.7,[5.5,5.5,7.2,13,20.7,29,37.4,45.2,52.3,58.5,63.4,67.4,
                        70.3,72.4,73.9,75,75.8,76.5,77.1,77.7,78.3,79,79.7,80.4]),
}

# Median of six ordinary runs: measured velocity minus delayed RC response,
# converted to board-plane cm/s and averaged in 0.8 s bins from TRACKING.
# Includes drift. Do not add the previous Z20 residual or drift a second time.
RESIDUAL = np.array([[1.30,.25],[-5.73,-.77],[-7.93,-.81],[-4.18,1.37],
                     [-5.89,1.07],[-6.97,2.90],[-6.16,-.07],[-4.95,-1.30],
                     [-.37,.19],[4.49,-2.59],[1.28,-2.21],[2.,-1.91],
                     [-.69,-3.62],[-4.52,-1.61],[-8.79,-2.15],[-6.85,.27]])


class RightSim:
    def __init__(self, slow=False):
        sample = "R3-b" if slow else "R2-b"
        self.x, self.tof_offset, heights = CLIMBS[sample]
        self.x_hold = .80 if slow else 0.
        self.z_hold = .67 if slow else 0.
        # Coast briefly after the last ascent sample. An indefinite slope
        # here would spuriously delay the normal handoff stability test.
        velocity = (heights[-1]-heights[-3])/.2
        tau = .13 if velocity >= 0 else .4
        self.residual_up = 8. if slow else 0.
        def coast(t):
            return tau*(1.-math.exp(-t/tau))
        self.climb_cm = list(heights)+[heights[-1]+velocity*coast(j/10) for j in range(1,21)]
        self.climb_s = np.arange(6,6+len(self.climb_cm))/10.
        self.started = None

    def start_tracking(self, elapsed):
        if self.started is None:
            self.started = elapsed

    def response(self, elapsed, x, z):
        if self.started is None:
            return x,z,0.,0.
        age = max(0.,elapsed-self.started)
        dx,dz = RESIDUAL[min(int(age/.8),len(RESIDUAL)-1)]
        if self.x_hold and age < 1.6:
            # The two delayed runs still drifted a little during this window.
            dx = 1.
        if self.z_hold and age < self.z_hold+.20:
            dz -= self.residual_up/self.plane_scale
        # Model a transient lack of response only. No backlog and no extra
        # delay on commands after the initial interval.
        return (0. if age < self.x_hold else x, 0. if age < self.z_hold else z, dx,dz)
