"""One-way, sensor-based handoff to a full lap. No diagnostic pulses."""
from collections import deque
import math
import threading

from field_profile import HANDOFF_DELAY_S, PROFILES, SQUARE_PROFILES, SQUARE_DELAY_S

# Earliest eligibility after the UDP takeoff send. This does not change the SDK reply path.
EARLY_LAPS = dict.fromkeys(PROFILES.values(), HANDOFF_DELAY_S)
EARLY_LAPS.update(dict.fromkeys(SQUARE_PROFILES.values(), SQUARE_DELAY_S))


class EarlyLap:
    """Only the handoff can be deferred. Once active this class never stops a lap."""

    def __init__(self, code):
        self.delay = EARLY_LAPS[code]
        self.climbing = code in SQUARE_PROFILES.values()
        self.apex = code == "S18"
        self.apex_used = False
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
            if self.closed or self.sent_at is None or stamp < self.sent_at:
                return
            tof,h,roll,pitch = (packet.get(k,math.nan) for k in ("tof","h","roll","pitch"))
            high = 103 if self.apex else 100 if self.climbing else 92
            if not (70 <= tof <= high and h >= 25 and abs(roll) <= 10 and abs(pitch) <= 10):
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
            # Agreement of vision and independent ToF at natural hover.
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
            # An upward handoff is allowed only when both sensors show a
            # consistent climb or a level hover, with the original lateral gate.
            rising = (self.climbing and abs(x)<=3.5 and abs(80.-z-self.states[-1][1])<=7
                      and self.states[-1][1]>=self.states[0][1]-1
                      and self.frames[-1][2]<=self.frames[0][2]+1.)
            # 22:14:36 peaked at ToF 102 and camera height 99.6. The extra
            # 3 cm is eligible only in a steady, centered, non-descending window.
            plateau = (self.apex and abs(x)<=2.5
                       and abs(80.-z-self.states[-1][1])<=4.
                       and 94.<=80.-z<=102.
                       and max(q[1] for q in self.states)>100
                       and self.frames[-1][2]<=self.frames[0][2]+.5
                       and self.states[-1][1]>=self.states[0][1]-1)
            if any(tof>100 for _,tof in self.states) and not plateau:
                return False
            if not rising and not plateau and any(tof>92 for _,tof in self.states):
                return False
            rising = rising and not plateau
            for samples,axis,limit in ((self.states,1,8. if rising else 3.),
                                       (self.frames,1,2.5),(self.frames,2,8. if rising else 3.2)):
                values = [s[axis] for s in samples]
                if max(values)-min(values)>limit:
                    return False
            self.apex_used = plateau
            self.claimed_at = now
            self.reason = "EARLY"
            return True
