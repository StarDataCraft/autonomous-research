from unittest import TestCase
from unittest.mock import patch
import numpy as np
from orbit_gate import flags, ceiling
from fast_watch import priority
from tempfile import TemporaryDirectory
from pathlib import Path


class MotionTest(TestCase):
    def test_speed(self):
        self.assertGreater(ceiling(150), ceiling(400))
        t = np.arange(5) / 5
        xy = np.array([800, 500]) + np.outer(t, [-40, 0])
        self.assertTrue(flags(t, xy, [512, 512], [3, 0])["fast"])
        self.assertTrue(flags(t, xy, [512, 512], [-40, 0])["co_moving"])

    def test_gap(self):
        with TemporaryDirectory() as folder:
            self.assertEqual(
                priority(
                    Path(folder),
                    [dict(inputs=["20261220_0100_c3_1024.jpg"])],
                    ["20261220_0312_c3_1024.jpg"],
                ),
                {},
            )

    @patch("fast_watch.cache")
    @patch("fast_watch.read")
    @patch("fast_watch.contrast")
    @patch("fast_watch.follow", return_value=[1])
    def test_once(self, follow, *_):
        with TemporaryDirectory() as folder:
            args = (
                Path(folder),
                [dict(inputs=["20261220_0100_c3_1024.jpg"])],
                ["20261220_0112_c3_1024.jpg"],
            )
            self.assertEqual(priority(*args), priority(*args))
            self.assertEqual(follow.call_count, 1)

    def test_chord(self):
        from orbit_gate import chord

        t = np.arange(8) / 5
        p = [700, 650] + np.outer(t, [5, 6])
        self.assertLess(chord(t, p, [512, 512]), 0)
        p[3, 0] += 10
        self.assertGreater(chord(t, p, [512, 512]), 0)
