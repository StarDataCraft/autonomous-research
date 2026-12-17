import unittest
from trust import select, alerts
from bank import recover


def trajectory(rank=1):
    return dict(
        start=0,
        zone=104,
        rank=rank,
        seed=2,
        good=[1] * 12,
        xy=[[100 + k, 200 - k] for k in range(12)],
        excess=[2] * 6,
    )


class TrustTests(unittest.TestCase):
    def test_no_future(self):
        a, b = trajectory(), trajectory(2)
        data = dict(files=list(range(24)), tracks=[a, b])
        expected = select(data)
        a["good"][5:] = [0] * 7
        a["excess"] = [-2] * 6
        self.assertEqual(expected[:6], select(data)[:6])
        self.assertEqual(select(data)[-1]["id"][-1], 2)

    def test_pending(self):
        a = trajectory()
        data = dict(tracks=[a])
        self.assertEqual(alerts(data)[0]["decision"], 22)
        a["good"] = a["good"][:9]
        self.assertIsNone(alerts(data)[0]["decision"])
        self.assertEqual(alerts(data)[0]["status"], "pending")

    def test_drift_and_loss(self):
        a = trajectory()
        data = dict(tracks=[a])
        a["xy"] = [[k, 3] for k in range(12)]
        self.assertEqual(alerts(data)[0]["status"], "drift")
        a["good"][6:10] = [0] * 4
        self.assertEqual(alerts(data)[0]["status"], "rejected")

    def test_reacquisition(self):
        a, b = trajectory(), trajectory(2)
        a["good"][3:] = [0] * 9
        b.update(start=6, seed=2.5, xy=a["xy"][6:])
        data = dict(files=list(range(24)), tracks=[a, b])
        a["xy"][3:] = [[900, 900]] * 9
        rows = select(data)
        self.assertEqual(
            recover([int(r["xy"][0] < 200) for r in rows]), [[21, "reacquired"]]
        )

    def test_absent(self):
        self.assertEqual(select(dict(files=range(14), tracks=[])), [None, None])

    def test_real_replay(self):
        import json, gzip
        from pathlib import Path

        root = Path(__file__).parent
        results = json.loads((root / "trust_results.json").read_text())
        with gzip.open(root / "trust_known.jsonl.gz", "rt") as f:
            records = dict(json.loads(line) for line in f)
        self.assertEqual(len(records), 26)
        for key, data in records.items():
            self.assertEqual(
                json.loads(json.dumps(select(data))), results[key]["predictions"]
            )
            self.assertEqual(data["files"], results[key]["files"])
