"""Private five-frame preview. No claims or network submission."""

from annulus import (
    predict_pair,
    load,
    Path,
    sys,
    json,
    np,
    time,
    ThreadPoolExecutor,
    hashlib,
)
from stack_follow import read, contrast, measure


def preview(paths):
    if len(paths) != 5:
        raise ValueError("Five frames required")
    dt = np.diff([time(p).timestamp() for p in paths])
    if np.any(dt <= 0) or np.any(dt > 3600):
        raise ValueError("cadence")
    return predict_pair(paths)["dual"]


def extend(paths, seeds):
    t = np.array([(time(p) - time(paths[0])).total_seconds() / 3600 for p in paths])
    maps = [contrast(m) for m in read(paths[5:8])]
    rows = []
    for xy in seeds:
        v, p = np.polyfit(t[:5], xy, 1)
        q = p + np.outer(t[5:8], v)
        hits = []
        for m, pos in zip(maps, q, strict=True):
            delta, z = measure(m, pos)
            hits.append(int(z >= 2.5 and np.linalg.norm(delta) <= 2.5))
        rows.append(dict(xy=xy, future=q.tolist(), support=hits))
    return rows


def replay(key):
    dest = out / (key + ".json")
    if dest.exists():
        return
    r = records[key]
    with ThreadPoolExecutor(3) as pool:
        paths = list(pool.map(load, r["stamps"][:8]))
    assert [hashlib.sha256(f.read_bytes()).hexdigest() for f in paths] == r["hashes"][
        :8
    ]
    seeds = preview(paths[:5])
    rows = extend(paths, seeds)
    dest.write_text(json.dumps(rows))
    print(key, len(rows), flush=True)


if __name__ == "__main__":
    records = json.loads(Path("annulus_results.json").read_text())
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(replay, records))
