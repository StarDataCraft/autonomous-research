import unittest
from datetime import datetime, timezone, timedelta
from unittest.mock import patch

import sentinel
from notify_private import eligible


class Priority(unittest.TestCase):
    def run_scan(self, counts):
        now = datetime.now(timezone.utc)
        files = [(now-timedelta(minutes=12*i)).strftime('%Y%m%d_%H%M_c3_1024.jpg')
                 for i in reversed(range(14))]
        with patch.object(sentinel,'latest',return_value=files), \
             patch.object(sentinel,'cache',return_value=files), \
             patch.object(sentinel,'screen',side_effect=counts) as scan, \
             patch.object(sentinel,'candidates',return_value=[]):
            row = sentinel.poll(priority=True)
            return row,[len(call.args[0]) for call in scan.call_args_list]

    def test_ready(self):
        row, sizes = self.run_scan([1,0,0])
        self.assertTrue(eligible(row))
        self.assertEqual(sizes,[12]*3)

    def test_incomplete(self):
        row,_ = self.run_scan([1,None,0,0,0,0])
        self.assertFalse(eligible(row))

    def test_quiet(self):
        row,sizes = self.run_scan([0,0,0,1,1,0])
        self.assertFalse(eligible(row))
        self.assertEqual(sizes,[12]*3+[8]*3)
        self.assertEqual(row['longer_flags'],0)
