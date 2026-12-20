import unittest
from datetime import datetime, timezone
from first_seen import ingest, batches
from five import preview


class WatchTest(unittest.TestCase):
    def test_backfill(self):
        state = {}
        now = datetime.now(timezone.utc)
        files = [f"20261220_{i:02}00_c3_1024.jpg" for i in range(8)]
        ingest(state, files[:3] + files[4:], now)
        new = ingest(state, files, now)
        self.assertTrue(state[files[3]]["backfill"])
        self.assertEqual(new, [files[3]])
        self.assertEqual(ingest(state, files, now), [])
        self.assertEqual(len(list(batches(files, new))), 4)

    def test_missing(self):
        with self.assertRaises(ValueError):
            ingest({}, [], None)
        with self.assertRaises(ValueError):
            preview([])
