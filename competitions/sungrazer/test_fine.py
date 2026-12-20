import unittest
import numpy as np
from fine import clean, refine
from auto_follow import update
from unittest.mock import patch
from datetime import datetime


class FineTests(unittest.TestCase):
    def test_fractional(self):
        y, x = np.indices((32, 32))
        t = np.arange(9) - 4
        z = np.stack(
            [np.exp(-((x - 16 - 0.75 * h) ** 2 + (y - 15) ** 2) / 2) for h in t]
        )
        p = refine(z, t, [[16, 15, 0, 0]])[0]
        self.assertAlmostEqual(p[2], 0.75)

    def test_background(self):
        z = np.ones((12, 20, 20))
        z[0, 5, 5] = 5
        self.assertEqual(clean(z, np.arange(12), [0, 0])[0, 5, 5], 4)

    @patch("auto_follow.listing", return_value=[("frame", 1, "url")])
    def test_resume(self, _):
        result = update("c3", (datetime.now(), None, None), {"frame": {"hit": 1}})
        self.assertEqual(result["hits"], 1)
