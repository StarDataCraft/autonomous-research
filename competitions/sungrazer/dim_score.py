"""Grade saved tracks only, then label contrast using the original image hashes."""

from blind import reference, load, ThreadPoolExecutor, hashlib, Path, json, sys, np
from fine import contrast, read


def grade(root, n):
    r = json.loads((root / (n + ".json")).read_text())
    ref = reference(root / n, "C3")
    truth = np.array([ref[s] for s in r["stamps"]])
    err = [float(np.median(np.linalg.norm(xy - truth, axis=1))) for xy in r["tracks"]]
    r["rank"] = next((i + 1 for i, d in enumerate(err) if d <= 5), None)
    r["errors"] = err

    def peak(i):
        f = load(r["stamps"][i])
        if hashlib.sha256(f.read_bytes()).hexdigest() != r["hashes"][i]:
            raise ValueError(n)
        x, y = np.rint(truth[i]).astype(int)
        return contrast(read([f])[0])[y - 1 : y + 2, x - 1 : x + 2].max()

    with ThreadPoolExecutor(4) as pool:
        r["contrast"] = float(np.median(list(pool.map(peak, range(12)))))
    return r


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:])
    out.mkdir(exist_ok=True)
    for f in sorted(root.glob("*.json")):
        dest = out / f.name
        if not dest.exists():
            try:
                dest.write_text(json.dumps(grade(root, f.stem)))
                print(f.stem, "graded", flush=True)
            except OSError as e:
                print(f.stem, e)
