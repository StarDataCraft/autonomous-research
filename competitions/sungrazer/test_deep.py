import unittest
from deep_stack import np, stack, subtract
from curved_check import project


class DeepTests(unittest.TestCase):
    def test_drift(self):
        z = np.zeros((5, 32, 32))
        for i in range(5):
            z[i, 12, 12 + i] = 1
        self.assertLess(abs(subtract(z, np.arange(5), [1, 0])).max(), 1e-6)

    def test_stack(self):
        z = np.zeros((5, 32, 32))
        for i in range(5):
            z[i, 12, 12 + i] = 1
        score, idx = stack(z, np.arange(5), np.array([[0, 0], [1, 0]]), 4)
        self.assertEqual(idx[8, 10], 1)
        self.assertEqual(score.max(), 1)

    def test_radial(self):
        p = np.array([100, 0])
        v = np.array([-5, 0])
        np.testing.assert_equal(project(p, v, -2, 1), [108, 0])
