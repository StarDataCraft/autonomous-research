"""Evaluate predictions only after selection. Reuse bank.py's recovery definition."""

import json, sys
from math import dist
from pathlib import Path
from trust import select, alerts, transitions
from audit import reference
from bank import recover
from math import log
from seeds import time
from summary_bank import load


def baseline(data):
    """Prior bank ordering, on exactly the same dual-zone rolling track pool."""
    output = []
    for k in range(len(data["files"]) - 12):
        options = []
        for r in data["tracks"]:
            age = k - r["start"]
            if not 0 <= age < len(r["xy"]):
                continue
            history = r["good"][max(0, age - 6) : age]
            value = (sum(history) + 1) / (len(history) + 2) - 0.045 * log(r["rank"])
            if age >= 6:
                value += 0.09 * max(-1, min(2, sum(r["excess"]) / 6))
            options.append((value, r["xy"][age]))
        output.append(max(options, key=lambda x: x[0])[1] if options else None)
    return output


def evaluate(data, catalog=None):
    rows = select(data)
    events = alerts(data)
    result = dict(files=data["files"], events=events, support=transitions(data, rows))
    if catalog is None:
        return result
    ref = reference(catalog, "C3")
    truth = [ref[time(Path(n)).isoformat()[:16]] for n in list(data["files"])[12:]]
    hits = [
        int(bool(r) and dist(r["xy"], t) <= 5) for r, t in zip(rows, truth, strict=True)
    ]
    result["baseline"] = [
        int(p is not None and dist(p, t) <= 5)
        for p, t in zip(baseline(data), truth, strict=True)
    ]
    result.update(predictions=rows, hits=hits, recovery=recover(hits))
    if len(rows) >= 9:
        # Reset at frame 18. Retain raw images but discard the whole first batch.
        restarted = select(
            dict(
                files=data["files"],
                tracks=[r for r in data["tracks"] if r["start"] >= 6],
            )
        )
        result["reset_hits"] = [
            int(bool(r) and dist(r["xy"], t) <= 5)
            for r, t in zip(restarted[6:], truth[6:], strict=True)
        ]
    for event in events:
        start, zone, rank = event["id"]
        track = next(
            r
            for r in data["tracks"]
            if (r["start"], r["zone"], r["rank"]) == event["id"]
        )
        ok = [dist(p, t) <= 5 for p, t in zip(track["xy"], truth[start:])]
        event["match"] = sum(ok[:6]) >= 4
        event["retained"] = (
            event["match"] and event["status"] == "confirmed" and sum(ok[6:10]) >= 3
        )
    return result


def summarize(rows):
    old = {**load("development"), **load("inner")}
    for key, r in sorted(rows.items()):
        events = r["events"]
        stats = [
            sum(e["status"] == s for e in events)
            for s in ["confirmed", "rejected", "drift", "pending"]
        ]
        if "hits" not in r:
            print(key, len(r["files"]), stats)
            continue
        if key in old:
            assert r["files"] == old[key]["hashes"]
        print(
            key,
            len(r["hits"]),
            sum(old[key]["hits"]["bank"]) if key in old else "-",
            sum(r["hits"]),
            r["recovery"],
            stats,
            int(any(e["match"] for e in events)),
            int(any(e["retained"] for e in events)),
        )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        rows = json.loads(Path("trust_results.json").read_text())
    else:
        cache, archive, fresh = map(Path, sys.argv[1:])
        rows = {}
        for f in sorted(cache.glob("*.json")):
            key = f.stem
            cat = (archive if key < "1800" else fresh) / key if len(key) == 4 else None
            rows[key] = evaluate(json.loads(f.read_text()), cat)
        Path("trust_results.json").write_text(json.dumps(rows, indent=1) + "\n")
    summarize(rows)
