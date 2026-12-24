"""Calibration and landing regression tests. No camera or drone."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import numpy as np

import fixtures
import pad_survey as survey
from race import Race


class TestPad(unittest.TestCase):
    def setUp(self):
        self.cfg,self.c,self.bg,self.cal=fixtures.scene(True,(2.,-3.))
        self.template=np.zeros((40,80),np.uint8)
        self.c.pad_ref=(dict(guard_px=37.,scale_px=50.,source="fixture"),self.template)
        self.c.pad_background=self.bg
        self.c.pad_status="PAD OK"

    def race(self,code):
        r=Race(self.cfg,self.c,code)
        r.started=True
        r.depth.start_mission()
        r.depth.depth_ref_w_px=r.deck_ref
        r.ascent_width=r.deck_ref
        r.switch(0,"ALIGN")
        return r

    def test_stale_alignment_never_reuses_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'test.npz'
            meta=dict(source="test",alignment=dict(calibration=self.cal),guard_px=37.,
                      uv=self.c.refined_marker.uv,body_uv=[132.,612.],
                      landmarks=np.array([self.c.B,self.c.C]).tolist(),
                      **survey.local_scale(self.cfg,self.c,self.bg,self.cal,self.c.refined_marker))
            survey.write_reference(meta,self.template,p)
            survey.attach(self.cfg,meta['alignment'],self.c,self.bg,p)
            self.assertEqual(self.c.pad_status,"PAD OK")
            survey.write_reference(*self.c.pad_ref,path=Path(tmp)/'used.npz')
            survey.attach(self.cfg,dict(calibration=None),self.c,self.bg,p)
            self.assertIsNone(self.c.pad_ref)
            self.assertFalse(self.race("L63").pad.ready)

    def test_post_land_observations_never_send_rc(self):
        import flight
        r=self.race("L63")
        cam=Mock(read_at=12.)
        cam.read.return_value=(True,self.bg.copy())
        for fail in (False,True):
            driver=Mock()
            driver.get_state.return_value={}
            rec,sensor=Mock(),Mock()
            sensor.read.return_value=(r.marker.uv,50.,True,None,0)
            if fail:
                sensor.read.side_effect=ValueError("observation failed")
            out={"land_request_s":2.}
            with patch.object(flight,"show",return_value=ord("g")),patch.object(flight,"clock",return_value=12.2):
                flight.landing(driver,r,rec,cam,10.,out,sensor)
            driver.land.assert_called_once()
            driver.send_rc.assert_not_called()
            self.assertEqual("post_measurement_error" in out,fail)
            self.assertEqual(rec.write.call_args.args[-1] is None,fail)
            self.assertEqual(r.pad.uses,0)
