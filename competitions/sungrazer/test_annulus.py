import unittest
from unittest.mock import patch
from annulus import combine, np, Path
from annulus_score import rank_of
from early_warning import freeze


class AnnulusTest(unittest.TestCase):
    def test_budget_and_duplicates(self):
        tracks = [(20 - i, np.full((12, 2), 10 * i)) for i in range(16)]
        selected = combine(tracks[:8], tracks[4:])
        self.assertEqual(len(selected), 10)
        self.assertEqual(len({x[0] for x in selected}), 10)
        self.assertEqual(len(combine([], tracks[:3])), 3)

    def test_distance(self):
        truth = np.zeros((12, 2))
        self.assertEqual(rank_of([truth + 10, truth + [3, 4]], truth), 2)
        self.assertIsNone(rank_of([], truth))

    @patch("early_warning.predict_pair")
    def test_future_not_passed(self, predict):
        paths = [Path(f"20261220_{i:02}00_c3_1024.jpg") for i in range(12)]
        predict.return_value = {"old": [[[i, 0] for i in range(8)]]}
        result = freeze(paths)
        predict.assert_called_once_with(paths[:8])
        self.assertEqual(result["old"]["forecast"][0][-1], [11, 0])
