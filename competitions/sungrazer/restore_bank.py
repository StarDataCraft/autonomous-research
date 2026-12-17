"""Restore the frozen benchmark, failing closed on changed NASA JPEG bytes."""
import hashlib
from pathlib import Path
import sys
from fetch import NASA, NRL, get
from summary_bank import load
from replay_bank import freeze

if __name__ == "__main__":
    root = Path(sys.argv[1])
    cache = root / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    for key, record in load("inner").items():
        if len(key) == 4:
            get(f"{NRL}comet_txts/soho{key}_xy.txt", root / key)
        paths = []
        for name, digest in record["hashes"].items():
            path = root / ("c3" if len(key) == 4 else key) / name
            get(f"{NASA}{name[:4]}/c3/{name[:8]}/{name}", path)
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Changed image: {name}")
            paths.append(path)
        freeze(key, paths, cache)
        print(key, flush=True)
