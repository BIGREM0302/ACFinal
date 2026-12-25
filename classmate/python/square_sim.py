"""Frozen nominal square SIM. X/Z fits and disturbances from 224051 and 224934."""
import numpy as np


class SquareSim:
    def __init__(self):
        self.rng = np.random.default_rng(220301)
        self.residual = [0., 0.]
        self.label = '224051_224934_nominal'
        self.axes = [[0.4207, 0.5243, 0.9753, 1.9421, 2.028, 1.9487],
             [0.2972, 0.2012, 0.4047, 2.1911, 0.4119, 0.0571]]
        self.rate_sd = [2.533, 1.909]
        self.depth_rate = [11.333, -3.253, 6.976, -0.857, -4.959]
        self.left_rate = [-2.174, 2.119, 0.722]
        self.turn_rate = [2.042, -1.182, -1.569]
        self.reply = 3.996
        self.tof = [10.0, 10.0, 12.0, 10.0, 16.0, 25.0, 34.0, 41.0, 50.0, 56.0, 61.0, 65.0, 69.0, 71.0,
             73.0, 74.0, 75.0, 76.0, 77.0, 77.0, 78.0, 78.0, 78.0]
        self.climb_cm = [4.5, 4.6, 6.5, 12.7, 20.4, 28.9, 37.3, 45.3, 52.5, 58.6, 63.6, 67.5, 70.3, 72.3,
             73.6, 74.6, 75.2, 75.8, 76.2, 76.6, 76.9, 77.1, 77.3]
        self.climb_s = .6 + np.arange(len(self.climb_cm))*.1

    def disturbance(self, leg, leg_time, x):
        # Model acts on velocity only. The new controller chooses when to
        # change legs. No recorded positions or turn times are imposed.
        dx = dz = 0.
        if leg == 2:
            dx = np.interp(leg_time,[0.,.85,1.15,1.85,2.15,3.,3.4],
                           np.repeat(self.left_rate,2).tolist()+[0.])
        if leg == 3:
            if leg_time < .6:
                dx,dz = self.turn_rate[:2]
            elif x >= 57.:
                dx = self.turn_rate[2]
        dy = self.depth_rate[leg]
        return dx,dy,dz

    def axis(self, i, motor, rc, dt):
        # Apply the directional gain BEFORE the delay, also during reversals.
        _,_,pos,power,neg,drift = self.axes[i]
        # The live 0.4 s residual includes vision noise. Assign only a fraction
        # to correlated velocity disturbance, separate from the camera model.
        if self.rate_sd[i]:
            a = np.exp(-dt/.40)
            self.residual[i] = (a*self.residual[i] + np.sqrt(1-a*a) *
                                .75*self.rate_sd[i]*self.rng.standard_normal())
        return motor.step(rc*(neg/pos)**(1/power) if rc<0 else rc,dt)+drift+self.residual[i]
