"""Offline regressions for the daytime R423 camera session."""
import unittest
from unittest.mock import patch
from pathlib import Path

import cv2
import numpy as np
import yaml

from camera_health import FrameRate, capture_details
from config_loader import open_camera_capture
from vision_tracker import calibrated_tracker
from field_profile import field_span, apply_trial


class FakeStream:
    """Small frames with a controllable clock and an independent driver readback."""

    def __init__(self, clock, fmt="MJPG", rate=30, repeat=1, opened=True):
        self.clock = clock
        self.fmt = fmt
        self.rate = rate
        self.repeat = repeat
        self.opened = opened
        self.released = False
        self.reads = 0

    def get(self, key):
        if key == cv2.CAP_PROP_FOURCC:
            return cv2.VideoWriter_fourcc(*self.fmt)
        return 30. if key == cv2.CAP_PROP_FPS else -1.

    def isOpened(self):
        return self.opened and not self.released

    def release(self):
        self.released = True

    def read(self):
        assert self.isOpened()
        if self.rate == 0:
            return False, None
        self.clock.now += 1 / self.rate
        self.reads += 1
        return True, np.full((16,16,3), (self.reads // self.repeat) % 255, np.uint8)


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {"camera": {"fps":30, "backend":"dshow"}, "project":{}}
        timer = patch("camera_health.time")
        self.clock = timer.start()
        self.addCleanup(timer.stop)
        self.clock.now = 0.
        self.clock.perf_counter.side_effect = lambda: self.clock.now

    def open_streams(self, streams, **kwargs):
        self.opened = []
        def open_once(src, cfg, warmup, allow_fail):
            self.assertEqual(src,1)
            self.assertTrue(all(c.released for c in self.opened))
            cap = streams[len(self.opened)]
            self.opened.append(cap)
            return cap
        with patch("config_loader._open_camera_once",side_effect=open_once):
            return open_camera_capture(1,self.cfg,preflight=True,**kwargs)

    def test_normal_once_and_no_checks_after_handoff(self):
        cam = self.open_streams([FakeStream(self.clock)])
        log = self.cfg["project"]["camera_preflight"]
        self.assertEqual(len(log),1)
        self.assertEqual(log[0]["issues"],[])
        cam.rate, cam.fmt = 10, "YUY2"
        for _ in range(50):
            self.assertTrue(cam.read()[0])
        self.assertFalse(cam.released)
        self.assertEqual(len(log),1)
        cam.release()

    def test_reopen_and_validate_the_replacement(self):
        for settings,issue in [
            (dict(fmt="YUY2"),"format"), (dict(rate=10),"low_fps"),
            (dict(repeat=3),"low_fps"), (dict(rate=0),"read_failed"),
            (dict(opened=False),"open_failed"),
        ]:
            with self.subTest(**settings):
                bad, good = FakeStream(self.clock,**settings), FakeStream(self.clock)
                self.assertIs(self.open_streams([bad,good]),good)
                first,second = self.cfg["project"]["camera_preflight"]
                self.assertEqual(first["issues"],[issue])
                self.assertEqual(second["issues"],[])
                self.assertAlmostEqual(second["measured_fps"],30)
                self.assertFalse(good.released)
                good.release()

    def test_persistent_degradation_warns_without_reopening_forever(self):
        streams = [FakeStream(self.clock,fmt="YUY2",rate=10) for _ in range(2)]
        cam = self.open_streams(streams)
        self.assertIs(cam,streams[1])
        self.assertFalse(cam.released)
        last = self.cfg["project"]["camera_preflight"][-1]
        self.assertEqual(last["issues"],["format","low_fps"])
        cam.release()

    def test_missing_camera_preserves_existing_live_and_sim_behavior(self):
        for allow in (False,True):
            streams = [FakeStream(self.clock,opened=False) for _ in range(2)]
            if allow:
                self.assertFalse(self.open_streams(streams,allow_fail=True).isOpened())
            else:
                with self.assertRaises(RuntimeError):
                    self.open_streams(streams)
                self.assertTrue(streams[-1].released)


class CameraHealthTests(unittest.TestCase):
    def test_dshow_format_survives_resolution_change(self):
        class StreamCam:
            def __init__(self):
                self.props = {}

            def isOpened(self):
                return True

            def set(self, key, value):
                if key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT):
                    self.props[cv2.CAP_PROP_FOURCC] = cv2.VideoWriter_fourcc(*"YUY2")
                self.props[key] = value
                return True

            def get(self, key):
                return self.props.get(key, -1)

        cfg = {"camera":dict(backend="dshow",width=1280,height=720,fps=30)}
        with patch.object(cv2,"VideoCapture",return_value=StreamCam()) as open_cv:
            cap = open_camera_capture(1,cfg,warmup_reads=0)
            open_cv.assert_called_once_with(1,cv2.CAP_DSHOW)
        info = capture_details(cap)
        self.assertEqual(info["fourcc"],"MJPG")
        self.assertEqual((info["frame_width"],info["frame_height"],info["fps"]),(1280,720,30))

    def test_duplicates_are_not_camera_updates(self):
        for step in (1, 3):
            meter = FrameRate()
            for i in range(128):
                rate = meter.observe(i/30+.014, (i//step)*step/30)
            self.assertAlmostEqual(rate, 30/step, places=3)

    def test_frozen_camera(self):
        meter = FrameRate()
        self.assertIsNone(meter.observe(0, 0))
        self.assertEqual(meter.observe(1, 0), 0)
        self.assertIsNone(meter.observe(3, 0))

    def test_driver_readback(self):
        class Capture:
            def get(self, key):
                if key == cv2.CAP_PROP_FOURCC:
                    return float(cv2.VideoWriter_fourcc(*"MJPG"))
                if key == cv2.CAP_PROP_FPS:
                    return 30.
                return -1.
        values = capture_details(Capture())
        self.assertEqual(values["fourcc"], "MJPG")
        self.assertEqual(values["fps"], 30.)

    def test_early_seam_and_late_reference(self):
        cfg = yaml.safe_load((Path(__file__).resolve().parents[1]/"config.yaml").read_text("utf8"))
        cfg["vision_drone"].update(method="bg_diff", red_band_assist=True)
        early = np.full((180,320,3),175,np.uint8)
        later = early.copy()
        later[148:151,10:210] = 15
        first = calibrated_tracker(cfg,[early]*3,later,field=False)
        self.assertTrue(first.update(later,1/30).found)
        aligned = calibrated_tracker(cfg,[early]*3,later,field=True)
        self.assertFalse(aligned.update(later,1/30).found)
        airborne = later.copy()
        airborne[85:98,140:187] = 20
        det = aligned.update(airborne,1/30)
        self.assertTrue(det.found)
        np.testing.assert_allclose(det.centroid_px, [163,91],atol=1)
        self.assertEqual(field_span(airborne,later,det.centroid_px,{})[0],47.)

    def test_seam_alone_cannot_acquire_but_nearby_drone_can(self):
        cfg = yaml.safe_load((Path(__file__).resolve().parents[1]/"config.yaml").read_text("utf8"))
        apply_trial(cfg,"Z20")
        bg = np.full((180,320,3),175,np.uint8)
        tracker = calibrated_tracker(cfg,[bg],bg,field=True)
        frame = bg.copy()
        frame[148:153,15:205] = 15
        frame[15:58,22:29] = 15
        self.assertFalse(tracker.update(frame,1/30,launch=True).found)
        self.assertTrue(tracker.seam_skipped)
        frame[125:138,140:187] = 25
        det = tracker.update(frame,1/30,launch=True)
        self.assertTrue(det.found)
        np.testing.assert_allclose(det.centroid_px,[163,131],atol=1)
        crossing = frame.copy()
        crossing[135:151,140:187] = 25
        self.assertTrue(tracker.update(crossing,1/30,launch=True).coasting)
        self.assertTrue(tracker.update(frame,1/30,launch=True).found)
        tracker.update(frame,1/30)
        self.assertFalse(tracker.seam_skipped)


if __name__ == "__main__":
    unittest.main()
