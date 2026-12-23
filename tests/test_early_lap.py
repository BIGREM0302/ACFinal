"""No real sockets, camera or aircraft."""
import unittest
from unittest.mock import patch

from early_lap import EARLY_LAPS, EarlyLap
from tello_driver import TelloUDPDriver
from tests.test_command_channel import FakeSocket


def sample(lap, end, *, telemetry=True, x=1., z=2., width=46, ref=46, age=.02, **state):
    granted=[]
    for i in range(13):
        t = end - .4 + i/30
        if telemetry and i%3==0:
            lap.state(t,dict({"h":50,"tof":80,"roll":0,"pitch":0},**state))
        if lap.claim(t,t-age,(x,z),width,ref):
            granted.append(t)
    return granted


class EarlyTests(unittest.TestCase):
    def test_each_window_is_one_way(self):
        for code,delay in EARLY_LAPS.items():
            p=EarlyLap(code)
            self.assertFalse(sample(p,5.))
            p.begin(10.)
            self.assertFalse(sample(p,10.+delay-.04))
            self.assertTrue(sample(p,10.+delay+.45))
            self.assertGreaterEqual(p.claimed_at,10.+delay)
            self.assertFalse(sample(p,10.+delay+1.))
            self.assertTrue(p.finish())

    def test_response_and_cancellation_exclude_late_handoff(self):
        p=EarlyLap("Z20")
        p.begin(0.)
        self.assertFalse(p.finish())
        self.assertFalse(sample(p,4.))
        self.assertIsNone(p.claimed_at)

    def test_no_trigger_on_floor_stale_or_missing_measurements(self):
        for kwargs in (dict(tof=10),dict(tof=114),dict(h=0),dict(pitch=20),dict(roll=15),
                       dict(telemetry=False),dict(age=.3),dict(ref=None),dict(width=None),
                       dict(width=61),dict(x=80.),dict(z=-40.),dict(z=float("nan"))):
            p=EarlyLap("Z20")
            p.begin(0.)
            self.assertFalse(sample(p,4.,**kwargs),kwargs)
            self.assertTrue(sample(p,5.),kwargs)

    def test_motion_or_repeated_images_defer_claim(self):
        for duplicate in (True,False):
            p=EarlyLap("Z20")
            p.begin(0.)
            for i in range(30):
                t=3.+i/30
                if i%3==0:
                    p.state(t,dict(h=40,tof=80,pitch=0,roll=0))
                captured=3. if duplicate else t
                self.assertFalse(p.claim(t,captured,(0.,0. if duplicate else (i%2)*7.),45,45))

    def test_candidate_does_not_restart_lap_or_assume_sdk_success(self):
        for response in (b"ok",b"error"):
            d=TelloUDPDriver({"drone":{}})
            d.early_lap=EarlyLap("Z20")
            d.takeoff_pending=True
            sock=d.cmd_sock=FakeSocket([])
            def receive(size):
                if not sock.timeout:
                    raise BlockingIOError()
                for i in range(13):
                    now=5.+i/30
                    if i%3==0:
                        d.early_lap.state(now,dict(h=50,tof=80,pitch=0,roll=0))
                    with patch("tello_driver.time.perf_counter",return_value=now):
                        if d.try_early_lap(now,(1,1),46,46):
                            d.send_rc(0,0,-9,0)
                return response,(d.ip,d.cmd_port)
            sock.recvfrom=receive
            with patch("tello_driver.time.perf_counter",return_value=0.):
                self.assertFalse(d.takeoff())
            self.assertTrue(d.is_flying)
            self.assertEqual(sock.sent,[b"takeoff",b"rc 0 0 -9 0"])
            self.assertEqual([e[1] for e in d._events],["sent","early_handoff","first_sent","first_nonzero","candidate"])

    def test_existing_ack_and_rejection_paths(self):
        for response in (b"ok",b"error"):
            d=TelloUDPDriver({"drone":{}})
            d.early_lap=EarlyLap("Z22")
            d.cmd_sock=FakeSocket([(response,(d.ip,d.cmd_port))])
            self.assertEqual(d.takeoff(),response==b"ok")
            self.assertEqual(d.is_flying,response==b"ok")
            self.assertTrue(d.early_lap.closed)
            self.assertIsNone(d.early_lap.claimed_at)
            self.assertEqual(d.cmd_sock.sent,[b"takeoff"])
