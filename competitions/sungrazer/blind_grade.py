"""Score only saved prediction files. Fail on NASA byte changes."""

from blind import (
    grade,
    Path,
    load,
    ThreadPoolExecutor,
    reference,
    np,
    json,
    hashlib,
    sys,
)
from fine import contrast, read


def score(root, n):
    record = grade(root, n)
    ref = reference(root / str(n), "C3")

    def measure(item):
        s, digest = item
        f = load(s)
        if hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            raise ValueError(s)
        x, y = np.rint(ref[s]).astype(int)
        m = contrast(read([f])[0])
        return float(m[y - 1 : y + 2, x - 1 : x + 2].max())

    with ThreadPoolExecutor(4) as pool:
        peaks = list(pool.map(measure, zip(record["stamps"], record["hashes"])))
    record["contrast"] = float(np.median(peaks))
    return record


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:])
    out.mkdir(exist_ok=True)
    for f in sorted(root.glob("*.json")):
        dest = out / f.name
        if dest.exists():
            continue
        try:
            row = score(root, f.stem)
            dest.write_text(json.dumps(row))
            print(f.stem, "scored", flush=True)
        except OSError as e:
            print(f.stem, e, flush=True)
