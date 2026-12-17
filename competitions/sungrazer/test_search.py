import json
import unittest
from pathlib import Path

import numpy as np
from search import search
from scan import scan
from audit import compare


class ReplayTests(unittest.TestCase):
    def test_motion_without_reference(self):
        t = np.arange(7) / 5
        xy = np.array([[800 - 6 * i, 900 - 8 * i] for i in range(7)])
        maps = np.zeros((7, 1024, 1024), dtype=np.uint8)
        maps[np.arange(7), xy[:, 1], xy[:, 0]] = 5
        points = [np.array([pos, [200, 200]]) for pos in xy]
        best = search(t, maps, points, "c2")[0]
        np.testing.assert_allclose(best[1], xy)
        self.assertEqual(best[0], 5)

    def test_no_candidates(self):
        empty = [np.empty((0, 2))] * 7
        self.assertEqual(search(np.arange(7), [np.zeros((1, 1))] * 7, empty, "c2"), [])

    def test_no_window(self):
        with self.assertRaises(ValueError):
            scan(Path("missing-window"), None, 0)

    def test_identity_and_time(self):
        row = compare(
            {
                "times": ["2026-12-16T01:26:00", "2026-12-16T01:36:00"],
                "tracks": [[[1, 2], [40, 30]], [[5, 4], [5, 7]]],
            },
            {"2026-12-16T01:36": [5, 7]},
        )
        self.assertEqual((row["compared"], row["rank"]), (1, 2))

    def test_fixed_denominator(self):
        base = {
            r["sha256"]: r
            for r in map(json.loads, Path("results.jsonl").read_text().splitlines())
        }
        new = list(map(json.loads, Path("results_v2.jsonl").read_text().splitlines()))
        self.assertEqual({r["sha256"] for r in new}, set(base))
        self.assertEqual(sum(r["frames"] for r in new), 136)
        for row in new:
            self.assertEqual(row["times"], base[row["sha256"]]["times"])
            self.assertEqual(len(row["top_xy"]), row["frames"])
            self.assertTrue(np.isfinite(row["median_errors_px"]).all())
