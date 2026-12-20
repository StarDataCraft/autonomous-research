import unittest
from rapid import windows


class RapidTest(unittest.TestCase):
    def test_midnight(self):
        w = windows(list(range(20)), [20, 21])
        self.assertEqual(w, [list(range(10, 22))])

    def test_newest_first(self):
        w = windows(list(range(20)), list(range(20, 40)))
        self.assertEqual([a[-1] for a in w], [39, 35, 31, 27, 23])
        self.assertTrue(all(len(a) == 12 for a in w))

    def test_short(self):
        self.assertEqual(windows([], [1, 2]), [])

    def test_gap(self):
        from rapid import segments

        files = [f"20261220_{s}_c3_1024.jpg" for s in ("0006", "0018", "0430")]
        self.assertEqual(segments(files), [files[:2], files[2:]])
