import unittest
from datetime import datetime, timedelta
from unittest.mock import patch
import numpy as np
import backfill
import hv_backup
from reacquire import locate


class Recovery(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026,12,21,6)
        self.files = [(self.now-timedelta(minutes=12*i)).strftime('%Y%m%d_%H%M_c3_1024.jpg')
                      for i in reversed(range(14))]

    def test_replacement_changes_coverage(self):
        a = dict(backfill.windows(self.files,self.now))
        b = dict(backfill.windows(self.files[:8]+self.files[9:],self.now))
        self.assertEqual(len(a),3)
        self.assertFalse(set(a)&set(b))

    def test_gap_isolated(self):
        before = [(self.now-timedelta(minutes=240+12*i)).strftime('%Y%m%d_%H%M_c3_1024.jpg')
                  for i in reversed(range(5))]
        groups = list(backfill.windows(before+self.files[-6:],self.now))
        self.assertEqual([len(row) for key,row in groups],[11])

    def test_excessive_gap(self):
        old = [(self.now-timedelta(hours=10,minutes=12*i)).strftime('%Y%m%d_%H%M_c3_1024.jpg')
               for i in reversed(range(5))]
        self.assertFalse(list(backfill.windows(old+self.files[-6:],self.now)))

    def test_shift_uses_both_frames(self):
        maps = np.zeros((2,100,100))
        xy = np.array([[42,42],[46,46]])
        maps[0,41,45] = 4
        self.assertIsNone(locate(maps,xy))
        maps[1,45,49] = 4
        np.testing.assert_equal(locate(maps,xy),[3,-1])

    @patch('hv_backup.fetch',return_value=b'<DETECTOR>C2</DETECTOR>')
    def test_wrong_camera(self, _):
        with self.assertRaises(ValueError):
            hv_backup.image(self.now)

    @patch('hv_backup.closest')
    def test_duplicate_observations(self, closest):
        closest.return_value = self.now
        self.assertEqual(hv_backup.review(self.now)['status'],'gap')
