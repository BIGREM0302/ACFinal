"""Regression tests for the offline circle scoring window."""
import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from circle_score import evaluate
from red_lap import controller_finish, lap_events, red_radii


def samples_for(heights):
    # First five columns match projection.csv, followed by X and height.
    return [(i/10, 60.-h, 60.-h, 65., 0, 0., h) for i,h in enumerate(heights)]


class RedLapTest(unittest.TestCase):
    def test_first_crossing_kept_after_bounce(self):
        samples = samples_for([45., 55., 40., 60., 80.])
        r = lap_events(samples, 0., .4, 135., (65.,85.), .3)
        self.assertAlmostEqual(r["red_start_s"], .05)
        self.assertAlmostEqual(r["red_start_height_cm"], 50.)
        self.assertAlmostEqual(r["score_duration_s"], .25)

    def test_only_logged_completion_counts(self):
        times = np.arange(5.)/10
        self.assertIsNone(controller_finish(times, np.array([1,6,2,2,5])))
        self.assertIsNone(controller_finish(times, np.array([1,6,4,4,5])))
        self.assertIsNone(controller_finish(times, np.array([])))
        self.assertAlmostEqual(controller_finish(times, np.array([1,2,2,4,5])), .3)
        for finish in (None, .01, .5):
            r = lap_events(samples_for([45.,55.,60.,55.,50.]), 0., .4, 135., (65.,85.), finish)
            self.assertEqual(r["score_status"], "turn_incomplete")
            self.assertNotIn("under_20s_est", r)

    def test_missing_lift_frames_cannot_fake_start(self):
        rows = samples_for([40.,45.,55.])
        for samples in (rows[::2], rows[-1:], samples_for([55.,60.,60.])):
            r = lap_events(samples, 0., .2, 135., (65.,85.), .2)
            self.assertNotIn("red_start_s", r)
        with self.assertRaises(ValueError):
            red_radii(np.zeros((30,30), np.uint8), None)

    @patch("circle_score.red_radii", return_value=(65.,85.))
    @patch("circle_score.live_samples")
    def test_live_counts_takeoff_after_red_and_excludes_alignment(self, live, _):
        # Ends far from the red crossing. Use the actual state machine event,
        # including any delay between 360 degrees and entry into LAND_ALIGN.
        rows = samples_for([45.,55.,70.,60.,60.,60.,80.,80.,80.])
        rows[6] = (.6, 10., 10., 65., 0, 30., 55.)
        live.return_value = (rows, SimpleNamespace(center_height=135.), None)
        cfg = dict(project=dict(dry_run=False),
                   circle_zones=dict(inner_inclusive_cm=2.5, far_inclusive_cm=5.))
        mat = dict(video_s=[.2,.3,.4,.5,.6,.7], phase_id=[1,6,2,2,4,5],
                   lap_deg=[0.,0.,0.,360.,361.,361.])
        with tempfile.TemporaryDirectory() as tmp:
            r = evaluate(Path(tmp),cfg,[{}],0.,.8,mat,write=True)
            with (Path(tmp)/"zones.csv").open(encoding="utf-8-sig") as file:
                zones = {z["stage"]:z for z in csv.DictReader(file)}
        self.assertEqual(zones["all"]["window"], "first_red_to_controller_lap")
        self.assertEqual(r["red_finish_s"], .6)
        self.assertAlmostEqual(r["score_duration_s"], .55)
        self.assertAlmostEqual(r["zone_airborne_duration_s"], .8)
        self.assertAlmostEqual(r["zone_pre_control_duration_s"], .15)
        self.assertAlmostEqual(r["zone_approach_duration_s"], .35)
        self.assertAlmostEqual(r["zone_track_duration_s"], .2)
        self.assertEqual(r["zone_all_unknown_s"], 0.)
        self.assertGreater(r["zone_approach_far_s"], 0.)
        mat["phase_id"][-2] = 5
        incomplete = evaluate(None,cfg,[{}],0.,.8,mat)
        self.assertEqual(incomplete["zone_window"], "incomplete")
        self.assertNotIn("zone_all_in_pct", incomplete)

    def test_sim_cannot_score_first_red(self):
        cfg = dict(project=dict(dry_run=True),
                   circle_zones=dict(inner_inclusive_cm=2.5, far_inclusive_cm=5.))
        mat = dict(video_s=[.1,.2,.3], phase_id=[1,2,4], sim_signed_err_cm=[1.,2.,3.])
        r = evaluate(None,cfg,[],None,None,mat)
        self.assertEqual(r["score_status"], "sim_no_takeoff")
        self.assertNotIn("score_duration_s", r)
