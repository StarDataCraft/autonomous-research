"""Follow the two March alerts on ten later exposures from the same day."""

from quiet import NASA, get, ThreadPoolExecutor, urlopen, re
from pathlib import Path
from seeds import time
from persistence import track
from follow import follow
import sys, json, numpy as np


def run(root, cache):
    for row in map(json.loads, cache.read_text().splitlines()):
        key = row["key"]
        if key not in ["20100301", "20100303"]:
            continue
        base = f"{NASA}2010/c3/{key}/"
        names = sorted(
            set(
                re.findall(
                    key + r"_\d{4}_c3_1024.jpg",
                    urlopen(base, timeout=30).read().decode(),
                )
            )
        )[18:28]
        folder = root / "follow" / key

        def load(n):
            get(base + n, folder / "c3" / n)

        with ThreadPoolExecutor(3) as pool:
            list(pool.map(load, names))
        paths = [root / key / n for n in row["files"]]
        seed = np.array(row["tracks"])
        pred, _, _ = track(paths, seed)
        d = dict(
            camera="c3",
            times=[time(p).isoformat() for p in paths],
            tracks=[np.vstack([seed[0, :12], pred[0]]).tolist()],
        )
        print(json.dumps(dict(day=key, **follow(folder, d, 0))), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
