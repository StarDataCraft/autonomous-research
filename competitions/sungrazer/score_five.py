"""Measure five-frame retrieval separately from held-frame support."""

from annulus import Path, np, json, sys
from audit import reference
from datetime import datetime


def score(record, ref, pred):
    times = record["stamps"][:8]
    truth = np.array([ref[s] for s in times])
    delta = (
        datetime.fromisoformat(times[7]) - datetime.fromisoformat(times[4])
    ).total_seconds() / 60
    out = dict(
        minutes=int(delta), rank=None, verified=False, alerts=0, correct_alerts=0
    )
    for i, row in enumerate(pred, 1):
        match = np.median(np.linalg.norm(row["xy"] - truth[:5], axis=1)) <= 5
        accurate = np.all(np.linalg.norm(row["future"] - truth[5:], axis=1) <= 5)
        passed = sum(row["support"]) == 3
        out["alerts"] += int(passed)
        if match and not out["rank"]:
            out["rank"] = i
        if match and accurate:
            out["verified"] = True
            out["correct_alerts"] += int(passed)
    return out


if __name__ == "__main__":
    archive, folder = map(Path, sys.argv[1:])
    results = {}
    for k, r in json.loads(Path("annulus_results.json").read_text()).items():
        f = folder / (k + ".json")
        if not f.exists():
            continue
        results[k] = score(r, reference(archive / k, "C3"), json.loads(f.read_text()))
        print(k, *results[k].values())
    Path("five_results.json").write_text(json.dumps(results, indent=2) + "\n")
