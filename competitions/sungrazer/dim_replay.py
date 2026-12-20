"""Replay frozen images and score after search. Resume per object."""

from blind import load, ThreadPoolExecutor, hashlib
from dim import Path, sys, json, datetime, search, reference, np


def run(key, row, cat):
    def fetch(i):
        n = datetime.fromisoformat(row["stamps"][i]).strftime("%Y%m%d_%H%M_c3_1024.jpg")
        path = Path("/tmp") / n
        f = path if path.exists() else load(row["stamps"][i])
        if hashlib.sha256(f.read_bytes()).hexdigest() != row["hashes"][i]:
            raise ValueError(n)
        return f

    with ThreadPoolExecutor(4) as pool:
        paths = list(pool.map(fetch, range(12)))
    found = search(paths)
    ref = reference(cat / key, "C3")
    truth = np.array([ref[s] for s in row["stamps"]])
    errors = [
        round(float(np.median(np.linalg.norm(xy - truth, axis=1))), 3)
        for _, xy in found
    ]
    return dict(
        rank=next((i + 1 for i, e in enumerate(errors) if e <= 5), None), errors=errors
    )


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor

    cat, out = map(Path, sys.argv[1:])
    out.mkdir(exist_ok=True)

    def one(item):
        key, row = item
        dest = out / (key + ".json")
        if dest.exists():
            return
        result = run(key, row, cat)
        dest.write_text(json.dumps(result))
        print(key, result["rank"], flush=True)

    with ThreadPoolExecutor(2) as workers:
        list(
            workers.map(one, json.loads(Path("fine_results.json").read_text()).items())
        )
