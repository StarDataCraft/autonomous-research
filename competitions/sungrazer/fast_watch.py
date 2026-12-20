"""Priority follow-up, local alerts only. Run once or poll for a bounded time."""

import argparse, time as clock
from datetime import datetime, timezone, timedelta
from pathlib import Path
import json
import numpy as np
from rapid import names, cache, time
from first_seen import save, ingest, check
from forward import read, controls, verify_maps
from point import contrast
from persistence import measure


def follow(items, frame, features):
    hits = []
    for row in items:
        start = time(Path(row["inputs"][0]))
        times = np.array(
            [(time(Path(n)) - start).total_seconds() / 3600 for n in row["inputs"][:5]]
        )
        v, p = np.polyfit(times, row["track"]["xy"], 1)
        xy = p + v * ((time(frame) - start).total_seconds() / 3600)
        d, z = measure(features, xy)
        hits.append(int(z >= 2.5 and np.linalg.norm(d) <= 2.5))
    return hits


def priority(root, items, files):
    # All items in a batch share one final verification exposure.
    last = {r["inputs"][-1] for r in items}
    if len(last) != 1:
        raise ValueError("Use one cutoff per batch")
    cutoff = time(Path(last.pop()))
    seen = root / ("priority-" + items[0]["inputs"][-1][:13] + ".json")
    key = json.dumps(items, sort_keys=True)
    data = json.loads(seen.read_text()) if seen.exists() else {}
    if data.get("key") != key:
        data = dict(key=key, frames={})
    previous = cutoff
    for n in sorted(set(files)):
        dt = time(Path(n))
        if dt <= cutoff:
            continue
        if dt - cutoff > timedelta(hours=6) or dt - previous > timedelta(hours=1):
            break
        previous = dt
        if n in data["frames"]:
            continue
        start = clock.perf_counter()
        frame = cache(root, [n])[0]
        hits = follow(items, frame, contrast(read([frame])[0]))
        data["frames"][n] = dict(
            hits=hits, checked=datetime.now(timezone.utc).isoformat()
        )
        save(seen, data)
        print(
            "private update",
            n,
            hits,
            round(clock.perf_counter() - start, 3),
            flush=True,
        )
    return data["frames"]


def run(root, items):
    now = datetime.now(timezone.utc)
    files = []
    for date in sorted({now.date(), time(Path(items[0]["inputs"][-1])).date()}):
        files += names(date.strftime("%Y%m%d"), "c3")
    priority(root, items, files)
    # Re-evaluate the locked batch before any fresh full-frame search.
    from orbit_gate import assess

    outcome = assess(root, items, [])
    from gravity_check import current

    for r, excess in zip(outcome, current(root, items), strict=True):
        r["chord_excess"] = excess
        r["manual_review"] = bool(
            r["control"]
            and r["control"]["review"]
            and not r["motion"]["fast"]
            and not r["motion"]["co_moving"]
            and excess <= 0
        )
    save(root / ("follow-review-" + items[0]["inputs"][-1][:13] + ".json"), outcome)
    print(
        "review",
        [
            (len(r["hits"]), sum(r["hits"]), r["control"] and r["control"]["review"])
            for r in outcome
        ],
        flush=True,
    )
    check(root, now.date())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--checks", type=int, default=1, choices=range(1, 73))
    args = parser.parse_args()
    args.root.mkdir(exist_ok=True, parents=True)
    for i in range(args.checks):
        if i:
            clock.sleep(300)
        try:
            run(args.root, json.loads(args.batch.read_text()))
        except OSError as e:
            print("unavailable", e, flush=True)
