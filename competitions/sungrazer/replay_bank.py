"""Freeze C3 restarts and evaluate without passing coordinates to the tracker."""

import hashlib
import json
from pathlib import Path
import sys
from seeds import predict, cases, time
from independent import acquire, reference

APRIL = [1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14, 15, 16, 17, 18, 21, 22, 23, 24, 25]


def windows(root, controls):
    for n in range(1800, 1901):
        try:
            paths = acquire(root, str(n))
        except (ValueError, OSError) as e:
            print(n, e, file=sys.stderr)
            continue
        if paths:
            yield str(n), paths
    for day in APRIL:
        key = str(20100400 + day)
        paths = sorted((controls / key).glob("*.jpg"))
        if len(paths) == 18:
            yield key, paths


def freeze(key, paths, cache):
    dest = cache / (key + ".json")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    if dest.exists():
        data = json.loads(dest.read_text())
        if data["hashes"] == hashes:
            return data
    starts = {str(i): predict(paths[i:]) for i in range(0, len(paths) - 12, 6)}
    data = dict(key=key, hashes=hashes, starts=starts)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(dest)
    return data


if __name__ == "__main__":
    root, controls, cache = map(Path, sys.argv[1:4])
    cache.mkdir(exist_ok=True, parents=True)
    source = cases if "dev" in sys.argv else windows
    for key, paths in source(root, controls):
        if len(paths) < 18:
            continue
        data = freeze(key, paths, cache)
        print(key, len(paths), flush=True)
