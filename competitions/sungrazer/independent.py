"""Acquire new C3 observations, without filtering on measured performance."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from fetch import get, NRL, NASA
from audit import reference


def acquire(root, key):
    get(f"{NRL}comet_txts/soho{key}_xy.txt", root / key)
    stamps = sorted(reference(root / key, "C3"))[:28]
    if len(stamps) < 18:
        return []
    paths = []
    for stamp in stamps:
        day, hm = stamp.split("T")
        d = day.replace("-", "")
        p = root / "c3" / (d + "_" + hm.replace(":", "") + "_c3_1024.jpg")
        get(f"{NASA}{d[:4]}/c3/{d}/{p.name}", p)
        paths.append(p)
    return paths


if __name__ == "__main__":

    def load(key):
        try:
            print(key, len(acquire(Path(sys.argv[1]), key)), flush=True)
        except (OSError, ValueError) as exc:
            print(key, str(exc), flush=True)

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(load, map(str, range(1800, 1901))))
