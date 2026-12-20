"""Exploratory, post-blind-test seed replacement."""

from blind import *
from fine import refine, clean, contrast, read
from faint import rank


def recover(paths):
    t = np.array([(time(p) - time(paths[0])).total_seconds() / 3600 for p in paths])
    z = np.stack([contrast(m) for m in read(paths)])
    seeds = rank(t, z)
    if not seeds:
        return [], []
    tracks = []
    for _, xy in seeds:
        v, p = np.polyfit(t - t.mean(), xy, 1)
        tracks.append([*p, *v])
    result = refine(clean(z, t, [2.778, 0]).clip(-2, 4), t, tracks)
    return [xy.tolist() for _, xy in seeds], [
        (p[:2] + np.outer(t - t.mean(), p[2:])).tolist() for p in result
    ]


if __name__ == "__main__":
    root, cache, out = map(Path, sys.argv[1:])
    out.mkdir(exist_ok=True)
    for f in sorted(cache.glob("*.json")):
        dest = out / f.name
        if dest.exists():
            continue
        try:
            r = json.loads(f.read_text())
            with ThreadPoolExecutor(4) as pool:
                paths = list(pool.map(load, r["stamps"]))
            assert r["hashes"] == [
                hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
            ]
            groups = recover(paths)
            ref = reference(root / f.stem, "C3")
            truth = np.array([ref[s] for s in r["stamps"]])
            ranks = [
                next(
                    (
                        i + 1
                        for i, x in enumerate(g)
                        if np.median(np.linalg.norm(x - truth, axis=1)) <= 5
                    ),
                    None,
                )
                for g in groups
            ]
            dest.write_text(json.dumps(ranks))
            print(f.stem, ranks, flush=True)
        except OSError as exc:
            print(f.stem, exc, flush=True)
