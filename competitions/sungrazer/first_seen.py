"""Private visibility ledger. Observation time and first check are different."""

from datetime import datetime, timezone, timedelta
from rapid import Path, sys, json, names, cache, segments, time
from five import preview, extend


def ingest(state, files, now):
    if not files:
        raise ValueError("empty index")
    latest = max(state, default="")
    added = []
    for name in sorted(set(files)):
        if name not in state:
            state[name] = dict(seen=now.isoformat(), backfill=name < latest)
            added.append(name)
    return added


def batches(files, added):
    for group in reversed(segments(files)):
        for end in range(len(group), 4, -1):
            batch = group[end - 5 : min(end + 3, len(group))]
            if set(batch).intersection(added):
                yield batch


def save(dest, obj):
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(dest)


def check(root, day):
    root.mkdir(parents=True, exist_ok=True)
    dest = root / "visibility.json"
    state = json.loads(dest.read_text()) if dest.exists() else {}
    files = []
    for d in [day - timedelta(days=1), day]:
        try:
            files += names(d.strftime("%Y%m%d"), "c3")
        except OSError as e:
            print(d, "unavailable", e)
    now = datetime.now(timezone.utc)
    added = ingest(state, files, now)
    save(dest, state)
    print("added", len(added), "backfill", sum(state[n]["backfill"] for n in added))
    # Recent six hours only. Revisit incomplete windows after a missed download.
    cutoff = now.replace(tzinfo=None) - timedelta(hours=6)
    recent = sorted(n for n in state if time(Path(n)) >= cutoff)
    for batch in batches(recent, recent):
        file = root / (batch[4] + ".json")
        prior = json.loads(file.read_text()) if file.exists() else {}
        if prior.get("inputs") == batch:
            continue
        paths = cache(root, batch)
        tracks = (
            prior["tracks"]
            if prior.get("inputs", [])[:5] == batch[:5]
            else preview(paths[:5])
        )
        verified = extend(paths, tracks) if len(batch) == 8 else []
        save(
            file,
            dict(
                inputs=batch,
                tracks=tracks,
                verified=verified,
                checked=datetime.now(timezone.utc).isoformat(),
            ),
        )
        print(
            batch[4],
            len(batch),
            sum(sum(v["support"]) == 3 for v in verified),
            flush=True,
        )


if __name__ == "__main__":
    check(Path(sys.argv[1]), datetime.now(timezone.utc).date())
