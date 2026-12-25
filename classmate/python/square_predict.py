"""Position feedback for square turns with separate roll and throttle latency.

The switch at a corner changes the next setpoint only. The actual lap remains
measured by SquareFollower._measure from observed points, never by this planner.
"""
from collections import deque
import math

import numpy as np

from square_path import SquareFollower


class DelayedAxis:
    """Propagate the last sent RC commands to the time the next one takes effect."""

    def __init__(self, model, limit, kp, damping, brake, smooth):
        self.delay, self.tau, self.plus, self.power, self.minus, self.bias = model
        self.limit = float(limit)
        self.kp = kp
        self.damping = damping
        self.brake = brake
        self.smooth = smooth
        self.history = deque()
        self.samples = deque()
        self.velocity = self.speed = self.correction = self.drift = 0.
        self.last = None
        self.position = self.pred_v = self.brake_cm = 0.

    def response(self, rc):
        gain = self.plus if rc >= 0 else self.minus
        return math.copysign(30*gain*(abs(rc)/30)**self.power,rc)

    def remember(self, now, rc):
        self.history.append((now, self.response(round(rc))))

    def observe(self, now, x):
        # The delayed command now acting is the oldest entry remaining.
        cutoff = now-self.delay
        while len(self.history)>1 and self.history[1][0] <= cutoff:
            self.history.popleft()
        u = self.history[0][1] if self.history and self.history[0][0]<=cutoff else 0.
        dt = now-self.last if self.last is not None else 0.
        if dt>.16:
            self.samples.clear()
        self.last = now
        self.speed += (u-self.speed)*(-math.expm1(-dt/self.tau))
        self.samples.append((now,x,self.speed))
        while len(self.samples)>1 and now-self.samples[0][0]>.18:
            self.samples.popleft()
        t0,x0,v0 = self.samples[0]
        if now-t0>.065:
            self.velocity = (x-x0)/(now-t0)
            residual = self.velocity-(v0+self.speed)*.5-self.bias
            self.drift += (min(12.,max(-12.,residual))-self.drift)*(-math.expm1(-dt/.85))
            self.correction += (min(18.,max(-18.,residual))-self.correction)*(-math.expm1(-dt/.13))

        # Exact integral for a first-order response to a piecewise-constant input.
        clock = cutoff
        v = self.speed+self.correction-self.drift
        for ts,cmd in self.history:
            if ts > clock:
                step = ts-clock
                dv = (u-v)*(-math.expm1(-step/self.tau))
                x += u*step-self.tau*dv
                v += dv
                clock = ts
            u = cmd
        step = now-clock
        dv = (u-v)*(-math.expm1(-step/self.tau))
        self.position = x+u*step-self.tau*dv+(self.bias+self.drift)*self.delay
        self.pred_v = v+dv+self.drift+self.bias

    def drive(self, goal, max_speed):
        v = self.pred_v
        bias = self.bias+self.drift
        direction = math.copysign(1.,v)
        # Distance to zero velocity under opposing thrust, after command delay.
        opposite = max(10.,abs(self.response(-direction*self.limit))-direction*bias)
        stop = self.tau*(abs(v)-opposite*math.log1p(abs(v)/opposite))
        self.brake_cm = direction*stop*self.brake
        demand = self.kp*(goal-self.position-self.brake_cm)-self.damping*v
        speed = min(max_speed,max(-max_speed,demand))-bias
        gain = self.plus if speed>=0 else self.minus
        rc = math.copysign(30*(abs(speed)/(30*gain))**(1/self.power),speed)
        # Blend to a linear inverse near zero to suppress small noisy reversals.
        if abs(speed) < self.smooth:
            rc *= (abs(speed)/self.smooth)**(1.-1./self.power)
        return min(self.limit,max(-self.limit,rc))


class PredictiveSquare(SquareFollower):
    def reset(self):
        super().reset()
        cfg = self.tuning["predict"]
        self.axes = [DelayedAxis(model,self.limits[i],cfg["kp"][i],
                                 cfg["damping"][i],cfg["brake"][i],cfg["smooth"][i])
                     for i,model in enumerate(cfg["model"])]
        self.start_edge = 1  # right, upwards. Physical corner IDs stay BR, TR, TL, BL.
        self.options = cfg
        self.leg = 0
        self.goal = None
        self.metrics.update(goal_leg=0, prediction_x_cm=np.nan,prediction_z_cm=np.nan,
                            brake_x_cm=0.,brake_z_cm=0.,turn_trigger_cm=0.,
                            turn_base_cm=0.,turn_remaining_cm=0.,
                            predicted_vx_cm_s=0.)

    def update(self, point, dt, fresh, entry):
        self.stamp += dt
        self.metrics.update(square_sample=0)
        if point is None:
            self.command[:] = 0
        if not fresh or point is None:
            for axis,rc in zip(self.axes,self.command):
                axis.remember(self.stamp,rc)
            if point is None:
                return None
            foot,error,*_ = self.path.project(point)
            return foot,error,entry if self.goal is None else self.goal,self.command
        foot,error,edge,along,absolute = self.path.project(point)
        if self.goal is None:
            # Freeze the actual handoff height. The climb before this sample
            # counts in the red window but earns no corner or lap credit.
            i = self.start_edge
            along0 = float(np.clip((point-self.path.origin[i])@self.path.unit[i],
                                   0., self.path.length[i]*.5))
            self.start_s = self.path.ends[i]-self.path.length[i]+along0
            self.anchor = self.path.origin[i]+along0*self.path.unit[i]
            self.goal = self.corners[i].copy()
            # Finish through the entry line. A low entry still needs an
            # observed point >=8 cm up the right side for the last turn.
            self.exit_goal = self.path.origin[i]+max(10.,along0+4.)*self.path.unit[i]
        self._measure(edge,along,absolute)
        for axis,x in zip(self.axes,point):
            axis.observe(self.stamp,x)

        # Arrival at one vertex releases only the orthogonal axis. Keep driving
        # the incoming coordinate onto the edge while the outgoing axis accelerates.
        trigger = base = remaining = 0.
        if self.leg < 4 and self.count >= self.leg:
            corner_id = (self.start_edge+self.leg)%4
            axis_id = corner_id%2
            axis = self.axes[axis_id]
            direction = self.path.unit[corner_id,axis_id]
            remaining = (self.goal[axis_id]-point[axis_id])*direction
            speed = min(self.tuning["speed_cm_s"][axis_id],max(0.,axis.velocity*direction))
            next_delay = self.axes[1-axis_id].delay
            trigger = max(2.,min(34.,speed*(next_delay+self.tuning["predict"]["lead_s"][corner_id])))
            base = trigger
            if corner_id==3 and self.options.get("bottom_trim"):
                # Delay rightward acceleration when already cutting inside BL.
                x = self.axes[0]
                inward = x.position-self.goal[0]+.08*x.pred_v
                trigger = max(2.,trigger-self.options["bottom_trim"]*
                              min(10.,1.5+1.55*max(0.,inward)))
            if axis_id==0 and self.options.get("release_cm"):
                # Keep steering X to the vertex while Z spools up. A shrinking
                # braking speed alone must not strand a turn at the last 2 cm.
                bound = self.options["release_cm"][corner_id]
                residual = (self.goal[0]-axis.position)*direction
                if residual <= bound and axis.pred_v*direction >= -3.:
                    trigger = max(trigger,bound)
            if remaining <= trigger:
                self.leg += 1
                self.goal = (self.corners[(corner_id+1)%4].copy() if self.leg < 4
                             else self.exit_goal)

        max_speed = self.tuning["speed_cm_s"]
        for i,axis in enumerate(self.axes):
            self.command[i] = axis.drive(self.goal[i],max_speed[i])
            axis.remember(self.stamp,self.command[i])
        corner = edge if along >= self.path.length[edge]/2 else (edge-1)%4
        x,z = self.axes
        self.metrics.update(lap_cm=self.progress,corners_passed=self.count,edge_id=edge,
                            nearest_corner=corner,to_vertex_cm=min(along,self.path.length[edge]-along),
                            vertex_gap_cm=np.linalg.norm(point-self.corners[corner]),
                            plan_time_s=self.stamp,plan_rate=1.,goal_leg=self.leg,
                            target_speed_cm_s=max_speed[(self.start_edge+self.leg)%2],
                            vx_cm_s=x.velocity,vz_cm_s=z.velocity,trim_x_cm_s=x.drift,
                            trim_z_cm_s=z.drift,fb_x_rc=self.command[0],fb_z_rc=self.command[1],
                            prediction_x_cm=x.position,prediction_z_cm=z.position,
                            brake_x_cm=x.brake_cm,brake_z_cm=z.brake_cm,
                            turn_trigger_cm=trigger,turn_base_cm=base,turn_remaining_cm=remaining,
                            square_sample=1,predicted_vx_cm_s=x.pred_v)
        return foot,error,self.goal,self.command
