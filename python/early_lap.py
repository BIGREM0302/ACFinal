"""One-way, sensor-based handoff to a full lap. No diagnostic pulses."""
from collections import deque
import math
import threading


from field_profile import HANDOFF_DELAY_S, PROFILES

# Earliest eligibility after the UDP takeoff send. Both profiles share this delay.
EARLY_LAPS = dict.fromkeys(PROFILES.values(), HANDOFF_DELAY_S)


class EarlyLap:
    """Only the handoff can be deferred. Once active this class never stops a lap."""

    def __init__(self, code):
        self.delay = EARLY_LAPS[code]
        self.sent_at = self.claimed_at = None
        self.closed = False
        self.reason = "READY"
        self.lock = threading.Lock()
        self.states = deque(maxlen=16)
        self.frames = deque(maxlen=40)

    def begin(self, now):
        with self.lock:
            if self.sent_at is None and not self.closed:
                self.sent_at = now
                self.reason = "WAIT LIFT"

    def finish(self):
        """Serialize the first command response/cancellation against the handoff."""
        with self.lock:
            self.closed = True
            return self.claimed_at is not None

    def state(self, stamp, packet):
        # Count actual packets, not a cached sample once per camera frame.
        with self.lock:
            if self.sent_at is None or stamp < self.sent_at:
                return
            if self.closed:
                return
            tof,h,roll,pitch = (packet.get(k,math.nan) for k in ("tof","h","roll","pitch"))
            if not (70 <= tof <= 92 and h >= 25 and abs(roll) <= 10 and abs(pitch) <= 10):
                self.states.clear()
                return
            self.states.append((stamp,tof))

    def claim(self, now, captured, offset_cm, width, ref):
        """Called only for fresh camera frames in WAIT_START during the takeoff transaction."""
        with self.lock:
            if self.closed or self.sent_at is None or self.claimed_at is not None:
                return False
            self.reason = "WAIT IMAGE"
            if (offset_cm is None or not ref or not width or not .92*ref <= width <= 1.08*ref
                    or not 0 <= now-captured <= .15 or captured < self.sent_at):
                self.frames.clear()
                return False
            x,z = offset_cm
            if not (abs(x) <= 22 and abs(z) <= 22):
                self.frames.clear()
                self.reason = "WAIT ENTRY"
                return False
            if self.frames and captured <= self.frames[-1][0]:
                return False
            self.frames.append((captured,x,z))
            if now-self.sent_at < self.delay:
                self.reason = "WAIT TIME"
                return False
            # Agreement of vision and independent ToF near the lower arc.
            for samples in (self.frames,self.states):
                while samples and now-samples[0][0] > .42:
                    samples.popleft()
            self.reason = "WAIT STATE"
            if (len(self.states)<3 or now-self.states[-1][0] > .20
                    or self.states[-1][0]-self.states[0][0] < .18
                    or any(b[0]-a[0] > .20 for a,b in zip(self.states,list(self.states)[1:]))):
                return False
            self.reason = "WAIT IMAGE"
            if (len(self.frames)<6 or captured-self.frames[0][0] < .24
                    or any(b[0]-a[0] > .14 for a,b in zip(self.frames,list(self.frames)[1:]))):
                return False
            self.reason = "SETTLING"
            for samples,axis,limit in ((self.states,1,3.),(self.frames,1,2.5),(self.frames,2,3.2)):
                values = [s[axis] for s in samples]
                if max(values)-min(values)>limit:
                    return False
            self.claimed_at = now
            self.reason = "EARLY"
            return True
