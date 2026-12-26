"""L66 and L67: where is the platform really? The range finder sees its edges.

The size of the drone in the picture gives its distance with an error of up to 20 cm from flight to flight (one pixel is
about 7 cm). When the ground below jumps between platform (>= 9 cm) and floor (<= 5 cm), the drone is above an edge, and
half a platform further is the centre. Checked with the 14 complete flights of 2026-12-25. +Y points to the board.
"""
from collections import deque
from statistics import median

import numpy as np

from landing_motion import clip, held_load


class PadEdges:
    ON, OFF = 8., 6.          # height of the ground below [cm]
    LAG = .25                 # range finder, telemetry and the median [s]

    def __init__(self, deck_half):
        self.reach = deck_half - 1.
        self.over = None      # True = platform below, False = floor, None = unknown
        self.centre = 0.      # of the platform, in the coordinate of the size estimate (0 = calibrated place)
        self.found = 0
        self.toward = 0.     # where the platform must be when only floor is seen: +1 = nearer to the board
        self.beside_s = 0.   # time at the supposed centre without a platform below
        self.over_s = 0.     # time above the platform
        self.aim = 0.         # target of the distance control, moves smoothly
        self.packet = None
        self.ground = deque(maxlen=3)
        self.way = deque(maxlen=45)

    def update(self, race, t, dt):
        """After the distance estimate of this frame."""
        log, axis = race.pad.log, race.axis
        near = (race.phase in ("GUIDE", "ALIGN") and race.last_valid and race.pos is not None and axis.ready
                and -race.pos[1] < 90. and abs(race.pos[0] - race.D[0]) < 9.)
        if near:
            self.way.append((t, axis.y))
            stamp = log.range_s if log.range_s is not None else t
            if log.pad_surface_cm is not None and (self.packet is None or stamp - self.packet > .05):  # a new packet
                self.packet = stamp
                h = -race.pos[1]
                # The height in the picture depends on the distance: correct it for the present estimate
                self.ground.append(log.pad_surface_cm - (-race.c.foot[1] - h) * axis.y / race.c.board_cm)
                if len(self.ground) == 3:
                    self.see(t, median(self.ground))
        else:
            self.ground.clear()
            self.way.clear()
        self.over_s = self.over_s + min(.1, dt) if near and self.over else 0.
        self.search(race, dt, near)
        # The load that the pitch command holds against pushes the drone 4-9 cm further after LAND
        held = held_load(log.axis_bias or 0., axis.velocity) if race.phase == "ALIGN" else 0.
        wanted = (self.centre if race.phase in ("GUIDE", "ALIGN") else 0.) - clip(.5 * held, 8.)
        step = 30. * min(.1, dt)
        self.aim += clip(wanted - self.aim, step)
        return self.aim

    def search(self, race, dt, near):
        """At the supposed centre but only floor below: go on in the direction in which the platform must be."""
        if not near or race.phase != "ALIGN":
            return
        off = race.axis.y - self.aim
        if self.toward == 0. and abs(off) > 6.:
            self.toward = -1. if off > 0. else 1.      # it came from there, and there was no platform on the way
        lost = self.over is False and abs(off) < 6.
        self.beside_s = self.beside_s + min(.1, dt) if lost else 0.
        if self.beside_s > .25 and self.toward:
            self.centre = clip(self.centre + self.toward * 14. * min(.1, dt), 30.)

    def see(self, t, ground):
        now = True if ground >= self.ON else False if ground <= self.OFF else self.over
        if now is False and self.over is None and self.way and abs(self.way[-1][1] - self.aim) > 6.:
            self.toward = -1. if self.way[-1][1] > self.aim else 1.
        if now != self.over and self.over is not None:
            y = min(self.way, key=lambda q: abs(q[0] - t + self.LAG))[1]
            before = min(self.way, key=lambda q: abs(q[0] - t + .7))
            moved = self.way[-1][1] - before[1]
            if abs(moved) > 1.:
                # Losing it while moving to the board or finding it while coming back: the edge near the board
                edge = 1. if (moved > 0.) != now else -1.
                self.centre = clip(y - edge * self.reach, 30.)
                self.toward = -edge
                self.found += 1
        self.over = now


class PadBelief(PadEdges):
    """L67: a probability for every possible place of the platform instead of single edges.

    39 complete flights of 2026-12-25: above the platform the size estimate reads about 10 cm (drone 1) or 14 cm (drone 2) too
    near to the board, always in this direction. L66 aimed at 0, which is the front edge: it sank beside the platform, came
    back over the edge and landed while still moving. Here the search starts at the known offset. Every range packet
    ("platform below" or "floor below") makes the places that explain it more likely; no direction of travel is needed.
    """
    HALF = 14.5               # the range finder sees the platform up to this distance from its centre [cm]

    def __init__(self, deck_half, offset, slide, sigma=5.):
        super().__init__(deck_half)
        self.slide = slide    # movement to the board between LAND and touchdown
        self.grid = np.arange(-25., 46.) if sigma <= 5. else np.arange(-36., 37.) + offset
        self.p = np.exp(-.5 * ((self.grid - offset) / sigma) ** 2)
        self.p /= self.p.sum()
        self.centre = offset
        self.wanted = 0.
        self.stamp = None

    def update(self, race, t, dt):
        log, axis = race.pad.log, race.axis
        near = (race.phase in ("GUIDE", "ALIGN") and race.last_valid and race.pos is not None and axis.ready
                and -race.pos[1] < 120. and abs(race.pos[0] - race.D[0]) < 11.)
        if near:
            self.way.append((t, axis.y))
            stamp = log.range_s if log.range_s is not None else t
            if log.pad_surface_cm is not None and (self.packet is None or stamp - self.packet > .05):
                self.packet = stamp
                h = -race.pos[1]
                self.ground.append(log.pad_surface_cm - (-race.c.foot[1] - h) * axis.y / race.c.board_cm)
                if len(self.ground) == 3:
                    self.see(t, median(self.ground))
        else:
            self.ground.clear()
            self.way.clear()
            self.over = None
        self.over_s = self.over_s + min(.1, dt) if near and self.over else 0.
        held = held_load(log.axis_bias or 0., axis.velocity) if race.phase == "ALIGN" else 0.
        inside = race.phase in ("GUIDE", "ALIGN")
        self.wanted = (self.centre - self.slide if inside else 0.) - clip(.4 * held, 6.)
        step = 30. * min(.1, dt)
        self.aim += clip(self.wanted - self.aim, step)
        return self.aim

    def see(self, t, ground):
        now = True if ground >= self.ON else False if ground <= self.OFF else self.over
        if now is None:
            return
        self.found += now != self.over and self.over is not None
        self.over = now
        y = min(self.way, key=lambda q: abs(q[0] - t + self.LAG))[1]
        on = 1. / (1. + np.exp((np.abs(y - self.grid) - self.HALF) / 2.5))
        chance = .06 + .88 * (on if now else 1. - on)
        p = self.p * chance ** .35                       # ten packets per second are not independent
        # The offset wanders by a few cm: spread a little with every packet
        p = .06 * np.r_[p[1:], p[-1]] + .88 * p + .06 * np.r_[p[0], p[:-1]]
        self.p = p / p.sum()
        best = self.grid[int(np.argmax(self.p))]
        part = np.abs(self.grid - best) <= 8.
        self.centre = float((self.p * self.grid)[part].sum() / self.p[part].sum())


class FrontEdgeBelief(PadBelief):
    """L70: actively touch the near-camera edge of the platform with ToF, then move +HALF back to centre.

    Immune to camera/depth-scale bias: only the 14.5 cm relative move back from the touched edge matters.
    """
    PROBE_SPEED = 20.0        # target sweep rate; with -1.4*err P-gain and deadzone this yields ~12-14 cm/s actual speed
    PROBE_LEAD = 18.0         # enough error to overcome Tello pitch deadzone cleanly without slamming
    MAX_PROBE_S = 6.5         # hard cap so total ALIGN + LAND stays well inside the 20 s rule
    MIN_Y = -42.0             # covers up to -15 cm bias + 15 cm half-pad + overshoot
    MAX_Y = 26.0              # never push further than 26 cm toward the board while probing

    def __init__(self, deck_half, offset, slide, sigma=5.):
        super().__init__(deck_half, offset, slide, sigma)
        self.probing = True
        self.edge_locked = False
        self.edge_y = None
        self.probe_s = 0.
        self.probe_aim = None
        self.probe_dir = 0    # -1 = pulling back to camera, +1 = creeping forward to find front edge

    def update(self, race, t, dt):
        log, axis = race.pad.log, race.axis
        near = (race.phase in ("GUIDE", "ALIGN") and race.last_valid and race.pos is not None and axis.ready
                and -race.pos[1] < 120. and abs(race.pos[0] - race.D[0]) < 11.)
        prev_over = self.over
        if near:
            self.way.append((t, axis.y))
            stamp = log.range_s if log.range_s is not None else t
            if log.pad_surface_cm is not None and (self.packet is None or stamp - self.packet > .05):
                self.packet = stamp
                h = -race.pos[1]
                self.ground.append(log.pad_surface_cm - (-race.c.foot[1] - h) * axis.y / race.c.board_cm)
                if len(self.ground) == 3:
                    self.see(t, median(self.ground))
        else:
            self.ground.clear()
            self.way.clear()
            self.over = None
        self.over_s = self.over_s + min(.1, dt) if near and self.over else 0.
        held = held_load(log.axis_bias or 0., axis.velocity) if race.phase == "ALIGN" else 0.
        dt_c = min(.1, dt)

        # Active near-camera edge probe inside ALIGN (only while horizontally near the pad)
        if race.phase == "ALIGN" and self.probing:
            if self.over is not None:
                self.probe_s += dt_c
            # Identify front vs back edge using ACTUAL motion over the previous ~0.5 s (never commanded direction alone!)
            crossed = (prev_over is not None and self.over is not None and prev_over != self.over)
            if crossed and self.way:
                y_edge = min(self.way, key=lambda q: abs(q[0] - t + 0.40))[1]
                y_before = min(self.way, key=lambda q: abs(q[0] - t + 0.90))[1]
                moved = self.way[-1][1] - y_before
                if abs(moved) > 1.5:
                    # True -> False while moving -Y (toward camera), OR False -> True while moving +Y (toward board): FRONT edge
                    # True -> False while moving +Y (toward board),  OR False -> True while moving -Y (toward camera): BACK edge
                    moving_to_board = moved > 0.
                    is_back_edge = (moving_to_board == (prev_over is True))
                    offset = -13.0 if is_back_edge else (13.0 if prev_over is True else 12.5)
                    self.edge_y = float(y_edge)
                    self.centre = float(clip(y_edge + offset, 30.))
                    self.p = np.exp(-.5 * ((self.grid - self.centre) / 3.0) ** 2)
                    self.p /= self.p.sum()
                    self.probing = False
                    self.edge_locked = True
                    # Start the return ramp from current position instead of leaping from deep probe_aim
                    self.aim = float(np.clip(self.aim, axis.y - 6., axis.y + 6.))
            if self.probing and self.probe_s >= self.MAX_PROBE_S:
                self.probing = False
            if self.probing:
                if self.probe_aim is None:
                    self.probe_aim = float(min(self.aim, axis.y))
                if near and self.over is not None:
                    if self.over:
                        # Above platform: pull back steadily toward the camera until ToF drops to floor
                        self.probe_dir = -1
                    else:
                        # Over floor: if far on board side, pull back to find pad first; else creep forward to front edge
                        if self.probe_dir == 0:
                            self.probe_dir = -1 if axis.y > 4. else 1
                        elif self.probe_dir < 0 and self.probe_aim <= self.MIN_Y + 1.:
                            self.probe_dir = 1
                    self.probe_aim = float(np.clip(self.probe_aim + self.probe_dir * self.PROBE_SPEED * dt_c,
                                                   self.MIN_Y, self.MAX_Y))
                    # Keep aim within a clean lead of current position so speed stays steady (~12-14 cm/s)
                    self.probe_aim = float(np.clip(self.probe_aim, axis.y - self.PROBE_LEAD, axis.y + self.PROBE_LEAD))
                self.wanted = self.probe_aim
                self.aim += clip(self.wanted - self.aim, 40. * dt_c)
                return self.aim

        inside = race.phase in ("GUIDE", "ALIGN")
        self.wanted = (self.centre - self.slide if inside else 0.) - clip(.4 * held, 6.)
        # Gentle return speed once the edge is locked so the drone does not overshoot +15 cm past centre
        step = (16. if self.edge_locked else 30.) * dt_c
        self.aim += clip(self.wanted - self.aim, step)
        if self.edge_locked:
            self.aim = float(np.clip(self.aim, axis.y - 12., axis.y + 12.))
        return self.aim

    def see(self, t, ground):
        if self.edge_locked:
            # Keep the directly touched front-edge centre anchored; only update on/off state for dwell/safety
            now = True if ground >= self.ON else False if ground <= self.OFF else self.over
            if now is not None:
                self.over = now
            return
        super().see(t, ground)
