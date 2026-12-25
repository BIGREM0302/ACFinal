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
                self.ground.append(log.pad_surface_cm - (110. - h) * axis.y / race.c.board_cm)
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
                self.ground.append(log.pad_surface_cm - (110. - h) * axis.y / race.c.board_cm)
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
