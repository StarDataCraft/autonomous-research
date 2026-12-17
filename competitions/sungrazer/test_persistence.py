from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
import numpy as np
from persistence import track, report


class Tracking(TestCase):
    def setUp(self):
        self.paths = [Path(f"20100201_00{i:02}_c3_1024.jpg") for i in range(18)]
        self.base = np.tile([100.0, 100.0], (1, 18, 1))

    def run_scene(self, scene):
        with patch(
            "persistence.read",
            side_effect=lambda paths: [scene[int(paths[0].name[11:13]) - 12]],
        ), patch("persistence.contrast", side_effect=lambda a: a):
            return track(self.paths, self.base)

    def test_prediction_locked(self):
        frames = np.zeros((6, 150, 150))
        a = self.run_scene(frames)[0]
        frames[2, 100, 102] = 5
        b = self.run_scene(frames)[0]
        np.testing.assert_equal(a[:, :3], b[:, :3])
        self.assertGreater(b[0, 3, 0], a[0, 3, 0])

    def test_static_artifact(self):
        frames = np.zeros((6, 150, 150))
        frames[:, 100, 100] = 5
        out = self.run_scene(frames)
        with patch("persistence.track", return_value=out):
            r = report(self.paths, self.base)
        self.assertEqual((r["persistent"], r["filtered"]), (1, 0))

    def test_moving_peak(self):
        frames = np.zeros((6, 150, 150))
        for i in range(6):
            frames[i, 100, 100 + i * 4] = 4
            self.base[0, i + 12, 0] += 4 * i
        with patch("persistence.track", return_value=self.run_scene(frames)):
            self.assertEqual(report(self.paths, self.base)["accepted"], [1])
