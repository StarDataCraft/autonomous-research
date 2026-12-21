import unittest
from collections import Counter
from unittest.mock import patch

from notify_private import eligible
from sentinel import record_review
from stellar import classify


class StellarGate(unittest.TestCase):
    def test_preserve_strict_alert(self):
        row = {'status':'ok','age_min':10,'12':{'windows':3,'flags':2}}
        self.assertTrue(eligible(row))
        self.assertTrue(eligible(dict(row,stellar_review={"strict":{"stellar":2}})))


    @patch('stellar.compare')
    def test_strong_preference_required(self, compare):
        compare.return_value = dict(displacement_error=5.95,star=dict(hits=12,mean_px=.22),
                                    forecast=dict(hits=12,mean_px=.63))
        self.assertEqual(classify([],[]),'stellar')
        compare.return_value['displacement_error'] = 28
        self.assertEqual(classify([],[]),'overlap')
        compare.return_value['forecast']['mean_px'] = .35
        self.assertEqual(classify([],[]),'ambiguous')
        compare.side_effect = ValueError()
        self.assertEqual(classify([],[]),'unknown')

    @patch('sentinel.classify',side_effect=RuntimeError())
    def test_failure_preserves_candidate(self, _):
        reviews = {'strict':Counter()}
        record_review(reviews,'strict',[],[])
        self.assertEqual(reviews['strict']['unknown'],1)
