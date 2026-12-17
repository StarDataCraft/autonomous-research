"""C3 challenge on archived image times selected by catalog, no position inputs."""

import time as clock
from urllib.error import HTTPError
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from fetch import NRL, NASA, get
from audit import reference
from point import track
import numpy as np
import json, sys


def trial(root, num, refine=False):
    ref = root / str(num)
    get(f"{NRL}comet_txts/soho{num}_xy.txt", ref)
    labels = reference(ref, "C3")
    stamps = sorted(labels)[:28]

    def load(stamp):
        d, t = stamp.split("T")
        date = d.replace("-", "")
        name = date + "_" + t.replace(":", "") + "_c3_1024.jpg"
        path = root / "c3" / name
        for attempt in range(4):
            try:
                get(f"{NASA}{date[:4]}/c3/{date}/{name}", path)
                break
            except HTTPError as exc:
                if exc.code != 503 or attempt == 3:
                    raise
                clock.sleep(2**attempt)
        return path

    with ThreadPoolExecutor(3) as pool:
        paths = list(pool.map(load, stamps))
    if refine == "faint":
        from faint import detect

        result = detect(paths)
    else:
        result = track(paths, "c3", refine)
    truth = np.array([labels[t] for t in stamps])
    errors = np.array([np.linalg.norm(truth - xy, axis=1) for _, xy, _ in result])
    return dict(
        target=num,
        times=stamps,
        train=np.median(errors[:, :-4], axis=1).round(3).tolist(),
        future=np.median(errors[:, -4:], axis=1).round(3).tolist(),
        review=[bool(c and c["review"]) for _, _, c in result],
    )


if __name__ == "__main__":
    for num in [1513, 1509, 1514, 1512]:
        print(
            json.dumps(trial(Path(sys.argv[1]), num, "--refine" in sys.argv)),
            flush=True,
        )
