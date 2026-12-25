"""Offline UDP transaction tests. Never create sockets."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import socket

from tello_driver import TelloUDPDriver


class FakeSocket:
    def __init__(self, replies):
        self.timeout = 1.5
        self.queue = []
        self.sent = []
        self.replies = replies

    def gettimeout(self):
        return self.timeout

    def settimeout(self, seconds):
        self.timeout = seconds

    def sendto(self, data, peer):
        self.sent.append(data)
        self.queue.extend(self.replies)

    def recvfrom(self, size):
        if not self.queue:
            if not self.timeout:
                raise BlockingIOError()
            raise TimeoutError()
        return self.queue.pop(0)


class CommandChannelTests(unittest.TestCase):
    def setUp(self):
        self.driver = TelloUDPDriver({"drone":{}})
        self.peer = (self.driver.ip,self.driver.cmd_port)

    def test_stale_and_numeric_packets_do_not_consume_ack(self):
        sock = self.driver.cmd_sock = FakeSocket([
            (b"ok",("192.168.10.99",8889)),(b"87",self.peer),(b"ok\r\n",self.peer)])
        sock.queue.append((b"error",self.peer))
        self.assertTrue(self.driver.takeoff())
        self.assertTrue(self.driver.is_flying)
        self.assertEqual(sock.sent,[b"takeoff"])
        self.assertEqual(sock.timeout,1.5)
        with tempfile.TemporaryDirectory() as d:
            log = Path(d)/"commands.csv"
            self.driver.save_command_log(log,0)
            with log.open() as f:
                events = list(csv.DictReader(f))
        self.assertEqual([e["event"] for e in events],
                         ["queued_before_send","sent","other_source","unexpected_reply","reply"])
        self.assertEqual(events[-1]["detail"],"ok")

    def test_error_does_not_retry_or_start_tracking(self):
        sock = self.driver.cmd_sock = FakeSocket([(b"error not ok",self.peer)])
        self.assertFalse(self.driver.takeoff())
        self.driver.takeoff_async()
        self.assertFalse(self.driver.is_flying)
        self.assertEqual(sock.sent,[b"takeoff"])
        self.assertEqual(self.driver.takeoff_result,"error not ok")

    def test_cancelled_launch_never_sends_or_sets_flying(self):
        sock = self.driver.cmd_sock = FakeSocket([(b"ok",self.peer)])
        self.driver._generation += 1
        self.assertFalse(self.driver._takeoff(0))
        self.assertFalse(self.driver.is_flying)
        self.assertEqual(sock.sent,[])

    def test_timeout_and_queries(self):
        self.driver.cmd_sock = FakeSocket([])
        self.assertIsNone(self.driver._send_command("takeoff",.002,generation=0))
        self.assertEqual(self.driver._events[-1][1],"timeout")
        self.driver.cmd_sock = FakeSocket([(b"ok",self.peer),(b"87",self.peer)])
        self.assertEqual(self.driver._send_command("battery?"),"87")
        self.driver.cmd_sock = FakeSocket([(b"2.0",self.peer)])
        self.assertEqual(self.driver._send_command("sdk?"),"2.0")

    def test_rc_diagnostics_do_not_wait_for_reply(self):
        sock = self.driver.cmd_sock = FakeSocket([])
        for _ in range(3):
            self.driver.send_rc(0,0,2,0)
        self.assertEqual(self.driver.get_state()["rc_packets_sent"],3)
        self.assertEqual(sock.timeout,1.5)
        self.assertEqual(sock.sent,[b"rc 0 0 2 0"]*3)

    def test_land_retry_only_on_explicit_request(self):
        for manual in (False,True):
            sock=self.driver.cmd_sock=FakeSocket([])
            calls=[]
            def recv(size):
                if not sock.timeout:
                    raise BlockingIOError()
                if not calls:
                    calls.append(1)
                    if manual:
                        self.driver.retry_pending_land()
                    raise socket.timeout()
                return b"ok",self.peer
            sock.recvfrom=recv
            self.assertTrue(self.driver.land())
            self.assertEqual(sock.sent,[b"rc 0 0 0 0"]+[b"land"]*(1+int(manual)))

    def test_emergency_supersedes_pending_land(self):
        sock=self.driver.cmd_sock=FakeSocket([(b"ok",self.peer)])
        with patch("tello_driver.time.sleep", side_effect=lambda _:self.driver.emergency()):
            self.assertFalse(self.driver.land())
        self.assertEqual(sock.sent,[b"rc 0 0 0 0",b"emergency"])

    def test_landing_view_does_not_assume_timeout_is_touchdown(self):
        from main import on_ground
        state=dict(state_age_ms=78,h=30,tof=75)
        self.assertFalse(on_ground(state))
        self.assertFalse(on_ground(dict(state,h=0,tof=10,state_age_ms=900)))
        self.assertFalse(on_ground(dict(state,h=0,tof=0)))
        self.assertTrue(on_ground(dict(state,h=0,tof=10)))
