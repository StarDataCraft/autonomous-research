"""Locked forecasts: avoid fitting to the verification frames."""

import json, sys
from pathlib import Path
from deep_stack import np, read, time, contrast
from persistence import measure


def evidence(paths, xy):
    good = []
    for f, p in zip(paths, xy, strict=True):
        shift, z = measure(contrast(read([f])[0]), p)
        good.append(int(z >= 2.5 and np.linalg.norm(shift) <= 2.5))
    return good


def verify(root, earlier, later, candidate):
    paths = sorted((root / "c3").glob("*.jpg"))[-24:]
    t = np.array([(time(p) - time(paths[0])).total_seconds() / 3600 for p in paths])
    dt = t[12:].mean() - t[:12].mean()
    near = 0
    sustained = 0
    long = 0
    maps = [contrast(m) for m in read(paths[12:])]
    for r in earlier:
        v = np.array(r["velocity"])
        end = r["xy"] + v * dt
        near += int(
            any(
                np.linalg.norm(end - b["xy"]) <= 5
                and np.linalg.norm(v - b["velocity"]) <= 4
                for b in later
            )
        )
        hits = []
        for m, point in zip(maps, r["xy"] + np.outer(t[12:] - t[:12].mean(), v)):
            d, z = measure(m, point)
            hits.append(z >= 2.5 and np.linalg.norm(d) <= 2.5)
        long += int(sum(hits[:4]) >= 3 and sum(hits[4:]) >= 6)
        sustained += int(sum(hits[:4]) >= 3)
    last = time(Path(candidate["files"][-1]))
    future = [f for f in sorted((root / "c2").glob("*.jpg")) if time(f) > last][:10]
    past = [(time(Path(p)) - last).total_seconds() / 3600 for p in candidate["files"]]
    v, p = np.polyfit(past[-8:], candidate["xy"][-8:], 1)
    hours = [(time(f) - last).total_seconds() / 3600 for f in future]
    return dict(
        compared=len(earlier),
        linked=near,
        three_of_four=sustained,
        continued=long,
        future_files=[f.name for f in future],
        future_hits=evidence(future, p + np.outer(hours, v)),
    )


if __name__ == "__main__":
    root, b, a, c = map(Path, sys.argv[1:])
    load = lambda path: json.loads(path.read_text())
    print(
        json.dumps(
            verify(root, load(b), load(a), next(x for x in load(c) if x["hits"] >= 3))
        )
    )
