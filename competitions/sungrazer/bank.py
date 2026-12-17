"""Causal C3 hypothesis bank. Coordinates are only used by evaluate()."""

import json
import sys
from pathlib import Path
import numpy as np
from persistence import track
from replay_bank import time, reference, freeze


def gates(good, excess):
    sustained = (good[:, :4].sum(1) >= 3) & good[:, 4:6].all(1)
    strict = sustained & ((excess > 1).sum(1) >= 4) & (excess.mean(1) >= 1.2)
    rescue = good[:, :6].all(1) & ((excess > 1).sum(1) >= 3) & (excess.mean(1) >= 0.8)
    return strict, strict | rescue


def order_at(groups, k):
    # Never use the current frame. Six-frame temporal contrast is embargoed
    # until the entire comparison block has been observed.
    rows = []
    for start, (xy, good, excess) in groups.items():
        age = k - start
        if age < 0:
            continue
        for i, p in enumerate(xy[:, age]):
            hits = good[i, max(0, age - 6) : age]
            score = (hits.sum() + 1) / (len(hits) + 2) - 0.045 * np.log1p(i)
            if age >= 6:
                score += 0.09 * np.clip(excess[i].mean(), -1, 2)
            rows.append((float(score), (start, i + 1), p))
    return sorted(rows, key=lambda r: -r[0])


def predict_bank(paths, starts):
    groups = {
        int(s): track(paths[int(s) :], np.asarray(x))
        for s, x in starts.items()
        if len(x)
    }
    if 0 not in groups:
        raise ValueError("No initial tracks")
    flags = {"baseline": [], "strict": [], "review": []}
    for start, (_, good, excess) in groups.items():
        if good.shape[1] < 6:
            continue
        strict, review = gates(good, excess)
        for name, mask in (("strict", strict), ("review", review)):
            flags[name].extend([[start, int(i + 1)] for i in np.flatnonzero(mask)])
    flags["baseline"] = [pair for pair in flags["strict"] if pair[0] == 0]
    return flags, [order_at(groups, k) for k in range(len(paths) - 12)]


def recover(hits):
    lost = False
    seen = False
    events = []
    for j in range(2, len(hits)):
        block = hits[j - 2 : j + 1]
        if not any(block):
            lost = True
        if all(block):
            if lost:
                events.append([j + 13, "reacquired" if seen else "late_lock"])
            seen, lost = True, False
    return events


def evaluate(rows, flags, truth):
    hits = {name: [] for name in ("first", "rerank", "bank", "initial_pool", "pool")}
    matched = []
    for candidates, target in zip(rows, truth, strict=True):
        valid = {key for _, key, p in candidates if np.linalg.norm(p - target) <= 5}
        initial = [key for _, key, p in candidates if key[0] == 0]
        for name, ok in zip(
            hits,
            [
                (0, 1) in valid,
                initial[0] in valid,
                candidates[0][1] in valid,
                bool(valid.intersection(initial)),
                bool(valid),
            ],
        ):
            hits[name].append(int(ok))
        matched.append(valid)
    accepted = {
        name: [
            pair
            for pair in pairs
            if sum(tuple(pair) in v for v in matched[pair[0] : pair[0] + 6]) >= 4
        ]
        for name, pairs in flags.items()
    }
    return dict(hits=hits, matched=accepted, events=recover(hits["bank"]))


def run(paths, data, catalog=None):
    flags, rows = predict_bank(paths, data["starts"])
    result = dict(
        key=data["key"],
        hashes=data["hashes"],
        flags=flags,
        choices=[r[0][1] for r in rows],
        predictions=[r[0][2].round(3).tolist() for r in rows],
    )
    if catalog:
        ref = reference(catalog, "C3")
        truth = [ref[time(p).isoformat()[:16]] for p in paths[12:]]
        result.update(evaluate(rows, flags, truth))
    return result


if __name__ == "__main__":
    archive, controls, cache, out = map(Path, sys.argv[1:])
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(cache.glob("*.json")):
        key = f.stem
        dest = out / f.name
        if dest.exists():
            continue
        root = archive / "c3" if len(key) == 4 else controls / key
        paths = [root / name for name in json.loads(f.read_text())["hashes"]]
        data = freeze(key, paths, cache)
        record = run(paths, data, archive / key if len(key) == 4 else None)
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(record) + "\n")
        tmp.replace(dest)
        print(key, flush=True)
