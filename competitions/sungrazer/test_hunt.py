import unittest
import numpy as np
from hunt import tracks


class MotionTest(unittest.TestCase):
    def test_faint_start_and_irregular_cadence(self):
        t = np.array([0, .5, 1, 1.4, 2, 2.6, 3.3, 4])
        target = [200, 800] + t[:, None] * np.array([10, -12])
        rng = np.random.default_rng(11)
        points = [rng.uniform(0, 1024, (50, 2)) for _ in t]
        for k in range(2, len(t)):
            points[k] = np.vstack([target[k], points[k]])
        np.testing.assert_allclose(tracks(t, points)[0], target)

    def test_single_static_point(self):
        self.assertEqual(tracks(np.arange(8), [np.array([[400, 800]])]*8), [])


if __name__ == '__main__':
    unittest.main()
