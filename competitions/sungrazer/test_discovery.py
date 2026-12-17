import json
from pathlib import Path
import unittest
import numpy as np
from dual import link
from triage import reports, duplicates, timing
from mpc_check import astrometry
from inject import render
from follow import follow


class DiscoveryTests(unittest.TestCase):
    def test_both_configuration_choices(self):
        h = np.arange(5.0)
        b = np.column_stack([h, 502 + h, 530 - h])
        a = np.column_stack([h + 5, 512 + 5 * (h + 5), 512 - 5 * (h + 5)])
        params = np.array([0.2, 520, 489, 502, 530])
        self.assertTrue(link(a, b, params)["compatible"])
        self.assertFalse(link(a, b, params, 0)["compatible"])

    def test_feed_requires_matching_time_and_camera(self):
        sample = 'plain-text-report views-row"><a>report_z_20261217000000</a> Name 2026-12-16 Known Comet C2 01:26 78 949 0136 80 939 published'
        feed = reports(sample)
        d = dict(camera="c2", times=["2026-12-16T01:26:00", "2026-12-16T01:36:00"])
        xy = [[78, 949], [80, 939]]
        self.assertEqual(duplicates(d, xy, feed)[0]["close"], 2)
        self.assertFalse(duplicates(dict(d, camera="c3"), xy, feed))
        self.assertFalse(
            duplicates(dict(d, times=["2026-12-17T01:26:00"]), xy[:1], feed)
        )

    def test_timing(self):
        self.assertEqual(timing(np.ones((12, 12)))["shuffled_ge"], 999)
        self.assertEqual(timing(3 * np.eye(12))["shuffled_ge"], 0)

    def test_observer_and_timing(self):
        line = "CK10B030 3S2010 01 20.88770 20 29 56.0 -22 21 56 ER075249"
        a = astrometry(line, "CK10B030")
        self.assertAlmostEqual(np.linalg.norm(a["2010-01-20T21:18"]), 1)
        self.assertFalse(astrometry(line.replace("249", "C49"), "CK10B030"))

    def test_injection_zero(self):
        x = np.full((2, 30, 30), 90, dtype=np.uint8)
        p = np.array([[[12, 12], [13, 13]]])
        np.testing.assert_array_equal(render(x, p, 0), x)
        self.assertEqual(render(x, p, 8)[1, 13, 13], 98)

    def test_incomplete_future(self):
        result = follow(
            Path("missing"), dict(camera="c3", times=["2026-01-01T12:00:00"]), 0
        )
        self.assertEqual(result["status"], "waiting")

    def test_external_cohort(self):
        rows = [
            r
            for r in map(json.loads, Path("external.jsonl").read_text().splitlines())
            if "target" in r
        ]
        self.assertEqual(len(rows), 12)
        for a, b in zip(rows[::2], rows[1::2]):
            self.assertEqual(a["times"], b["times"])
            self.assertEqual(a["target"], b["target"])
            self.assertEqual({a["method"], b["method"]}, {"curve", "faint"})
