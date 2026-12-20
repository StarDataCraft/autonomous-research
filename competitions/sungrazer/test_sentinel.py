import unittest
from unittest.mock import patch
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import sentinel as s


class Rolling(unittest.TestCase):
    def test_bridge(self):
        with patch.object(s, 'names', side_effect=[['a'], list(range(20))]):
            self.assertEqual(s.latest(datetime.now(timezone.utc)), list(range(7,20))+['a'])

    def test_short(self):
        with patch.object(s, 'latest', return_value=[]):
            self.assertEqual(s.poll()['status'], 'insufficient')

    def test_stale(self):
        with patch.object(s, 'latest', return_value=['20200101_0000_c3_1024.jpg']*14):
            self.assertEqual(s.poll()['status'], 'stale')

    def test_gap(self):
        paths = [Path(f'20261220_{h:02}00_c3_1024.jpg') for h in range(9) if h != 4]
        self.assertIsNone(s.screen(paths))

    def test_locked(self):
        paths = [Path(f'20261220_{h:02}00_c3_1024.jpg') for h in range(12)]
        row = dict(xy=[[h, h+1] for h in range(5)], support=[1]*3, future=[[0,0]]*3)
        with patch.object(s,'preview'), patch.object(s,'extend',return_value=[row]), \
             patch.object(s,'read',return_value=np.zeros((12,2,2))), \
             patch.object(s,'verify_maps'), patch.object(s,'controls',side_effect=[
                 {'review':True},{'review':False},{'review':True},{'review':True}]) as c:
            self.assertEqual(s.screen(paths),0)
            np.testing.assert_allclose(c.call_args.args[1], [[h,h+1] for h in range(8,12)])
            self.assertEqual(s.screen(paths),1)
