"""L69: take the controls 2.2 s after the take-off command, as the circle and the square do.

The older versions wait until the drone hovers quietly between 70 and 92 cm. In 28 of the 62 flights of 2026-12-25 it did not:
it hung lower, higher, or was still moving. Then nothing was sent until the firmware confirmed the take-off, three times
after 8.7 s, and the drone moved off after 4.6 s (median) instead of 3.1 s.
The laps sent commands after 2.3 s in every flight, whatever the height: 82 flights, all obeyed after 2.8 to 4.6 s.
"""
from early_lap import EarlyLap


class QuickStart(EarlyLap):
    def __init__(self, delay):
        super().__init__("S16")
        self.delay = delay
        self.air = None

    def state(self, stamp, packet):
        with self.lock:
            if self.closed or self.sent_at is None or stamp < self.sent_at:
                return
            self.air = (stamp, packet.get("tof") or 0, packet.get("h") or 0)

    def claim(self, now, captured, offset_cm, width, ref):
        """Called only for frames in which the drone is seen. A drone that stands on the floor is never taken over."""
        with self.lock:
            if self.closed or self.sent_at is None or self.claimed_at is not None:
                return False
            self.reason = "WAIT TIME"
            if now - self.sent_at < self.delay:
                return False
            self.reason = "WAIT AIR"
            if self.air is None or now - self.air[0] > .5:
                return False
            if not (self.air[2] >= 30 or 40 <= self.air[1] <= 400):     # the same test as in the lap program
                return False
            self.reason = "WAIT IMAGE"
            if not 0 <= now - captured <= .15:
                return False
            self.claimed_at = now
            self.reason = "EARLY"
            return True
