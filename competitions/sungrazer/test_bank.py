import unittest
import numpy as np
from bank import order_at, recover, gates, evaluate


class BankTests(unittest.TestCase):
    def test_embargo(self):
        p = np.zeros((2, 8, 2))
        h = np.ones((2, 8), bool)
        x = np.zeros((2, 6))
        g = {0: (p, h, x), 6: (p, h, x)}
        before = order_at(g, 5)
        h[0, 5:] = False
        x[1] = 4
        after = order_at(g, 5)
        self.assertEqual(len(before), 2)
        self.assertEqual([r[:2] for r in before], [r[:2] for r in after])
        self.assertEqual(order_at(g, 6)[0][1], (0, 2))
        self.assertEqual(len(order_at(g, 6)), 4)

    def test_loss_and_lock(self):
        self.assertEqual(
            recover([0] * 3 + [1] * 3 + [0] * 3 + [1] * 3),
            [[18, "late_lock"], [24, "reacquired"]],
        )
        self.assertFalse(recover([1] * 3 + [0] * 2 + [1] * 3))

    def test_review_only(self):
        h = np.ones((2, 6), bool)
        h[1, -1] = False
        strict, review = gates(h, np.array([[2, 2, 2, 0, 0, 0]] * 2))
        self.assertFalse(strict.any())
        self.assertEqual(review.tolist(), [True, False])

    def test_pool_is_not_leader(self):
        row = [(1, (0, 1), np.array([8, 0])), (0, (0, 2), np.array([3, 4]))]
        r = evaluate([row] * 6, {"strict": [[0, 1], [0, 2]]}, np.zeros((6, 2)))
        self.assertEqual(sum(r["hits"]["bank"]), 0)
        self.assertEqual(sum(r["hits"]["pool"]), 6)
        self.assertEqual(r["matched"]["strict"], [[0, 2]])
