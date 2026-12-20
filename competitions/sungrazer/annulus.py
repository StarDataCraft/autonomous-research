"""Ten-slot, two-annulus C3 search. No catalog coordinates at prediction time."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, sys
from blind import get, NRL, load
from dim import np, time, contrast, read, subtract, rank

NEW = [1932, 1934, 1936, 1938, 1948, 1954, 1960]


def combine(inner, outer):
    kept = []
    for score, xy in (
        inner[:5] + outer[:5] + sorted(inner[5:] + outer[5:], key=lambda x: -x[0])
    ):
        if all(np.median(np.linalg.norm(xy - b, axis=1)) > 5 for _, b in kept):
            kept.append((score, xy))
        if len(kept) == 10:
            break
    return sorted(kept, key=lambda x: -x[0])


def predict_pair(paths):
    t = np.array([(time(p) - time(paths[0])).total_seconds() / 3600 for p in paths])
    z = subtract(np.stack([contrast(m) for m in read(paths)]), t, [2.778, 0])
    inner = rank(t, z, (110, 325), wide=True)
    outer = rank(t, z, (305, 505), wide=False)
    return {
        name: [xy.round(4).tolist() for _, xy in tracks]
        for name, tracks in [("old", inner[:10]), ("dual", combine(inner, outer))]
    }


def one(root, key):
    dest = root / (key + ".json")
    if dest.exists():
        return
    cat = root / key
    try:
        get(f"{NRL}comet_txts/soho{key}_xy.txt", cat)
        stamps = sorted(
            {
                s.split()[0] + "T" + s.split()[1][:5]
                for s in cat.read_text().splitlines()
                if " C3 " in s
            }
        )[:12]
        if len(stamps) < 12:
            print(key, "short", len(stamps), flush=True)
            return
        with ThreadPoolExecutor(3) as pool:
            files = list(pool.map(load, stamps))
        row = dict(
            stamps=stamps,
            hashes=[hashlib.sha256(f.read_bytes()).hexdigest() for f in files],
            **predict_pair(files),
        )
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(row))
        tmp.replace(dest)
        print(key, "saved", flush=True)
    except OSError as exc:
        print(key, exc, flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        list(
            pool.map(
                lambda k: one(root, k),
                list(map(str, NEW))
                + list(json.loads(Path("dim_results.json").read_text())["holdout"]),
            )
        )
