import unittest
from pathlib import Path
import numpy as np
from starfield import vote, residual
from check_feed import check


class StarTests(unittest.TestCase):
    def test_common_motion(self):
        rng = np.random.default_rng(2)
        a = rng.integers(100, 900, (240, 2))
        b = np.vstack((a[:150] + [6, -1], rng.integers(100, 900, (100, 2))))
        motion, n = vote(a, b)
        np.testing.assert_equal(motion, [6, -1])
        self.assertGreaterEqual(n, 150)

    def test_sparse(self):
        self.assertIsNone(vote(np.zeros((1, 2)), np.ones((1, 2))))

    def test_horizontal_not_always_stellar(self):
        names = [Path("20261217_0%d00_c3_1024.jpg" % i) for i in range(5)]
        xy = np.array([[9 * i, 0] for i in range(5)])
        self.assertAlmostEqual(residual(names, xy, [3, 0]), 6)

    def test_feed_closed(self):
        with self.assertRaises(ValueError):
            check([], "503")
