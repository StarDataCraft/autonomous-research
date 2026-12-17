import unittest
import numpy as np
from point import curve
from forward import controls, forecast, windows
from pathlib import Path


class TimeSplit(unittest.TestCase):
    def test_constant_and_ties(self):
        track = np.tile([80, 80], (4, 1))
        maps = np.ones((4, 160, 160)) * 4
        self.assertFalse(controls(maps, track)["review"])
        maps[:] = 0
        maps[:3, 80, 80] = 4
        self.assertTrue(controls(maps, track)["review"])
        maps[2] = 0
        self.assertFalse(controls(maps, track)["review"])
        self.assertIsNone(controls(maps, track * 0))

    def test_forecast_does_not_use_future_pixels(self):
        t = np.arange(16, dtype=float)
        linear = np.column_stack([500 + t, 600 - t])
        train = linear[:12]
        np.testing.assert_allclose(forecast(t, train), linear)
        images = np.zeros((12, 1024, 1024), np.uint8)
        np.testing.assert_allclose(curve(t, train, images), linear)
        for k, (u, v) in enumerate(train):
            images[k, int(v), round(u + 3 * k * (11 - k) / 30)] = 5
        pred = curve(t, train, images)
        self.assertLess(pred[-1, 0], linear[-1, 0] - 2)

    def test_no_gap_or_duplication(self):
        paths = [Path(f"20261215_00{i:02}_c2_1024.jpg") for i in range(19)]
        batches = list(windows(paths))
        self.assertEqual(len(batches), 3)
        self.assertEqual(set(sum(batches, [])), set(paths))
        paths[-1] = Path("20261215_0300_c2_1024.jpg")
        self.assertEqual(len(list(windows(paths))), 2)


class EvidenceTests(unittest.TestCase):
    def test_no_hidden_exclusion(self):
        import json

        rows = list(map(json.loads, Path("holdout.jsonl").read_text().splitlines()))
        self.assertEqual(len(rows), 12)
        for version in (True, False):
            run = [r for r in rows if r["refine"] == version]
            self.assertEqual([r["target"] for r in run], list(range(1517, 1523)))
            self.assertTrue(all(len(r["times"]) >= 16 for r in run))
            self.assertEqual(sum(r["future"][0] <= 5 for r in run), 4 if version else 2)

    def test_snapshot_coverage(self):
        import json

        data = json.loads(Path("sweep.json").read_text())
        self.assertEqual(len(data["inputs"]), 445)
        for r in data["runs"]:
            self.assertEqual(
                r["used"], sum("_" + r["camera"] + "_" in n for n in data["inputs"])
            )
            self.assertEqual(r["flagged"], sum(len(w["flags"]) for w in r["windows"]))

    def test_held_pixels_do_not_change_prediction(self):
        from unittest.mock import patch
        from point import track

        paths = [Path(f"20080101_00{i:02}_c3_1024.jpg") for i in range(16)]
        pos = np.column_stack([np.arange(12) + 30, np.arange(12) + 40])

        def scenario(value):
            def image(batch):
                return np.full(
                    (len(batch), 96, 96),
                    value if len(batch) == 4 else 0,
                    dtype=np.uint8,
                )

            with patch("point.read", side_effect=image), patch(
                "point.search", return_value=[(1, pos)]
            ):
                return track(paths, "c3", True)[0][1]

        np.testing.assert_array_equal(scenario(0), scenario(250))
