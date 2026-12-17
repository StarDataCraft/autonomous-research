"""Additional C3 channel. Keep inner-field predictions intact."""

import json
import sys
from pathlib import Path
import numpy as np
from faint import rank, contrast, read, time
from bank import run


def outer(paths):
    t = np.array([(time(p) - time(paths[0])).total_seconds() / 3600 for p in paths])
    z = np.stack([contrast(f) for f in read(paths[:12])])
    return [xy.round(4).tolist() for _, xy in rank(t, z, (295, 510))]


if __name__ == "__main__":
    archive, controls, cache, out = map(Path, sys.argv[1:])
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(cache.glob("*.json")):
        key = f.stem
        dest = out / f.name
        if dest.exists():
            continue
        root = archive / "c3" if len(key) == 4 else controls / key
        data = json.loads(f.read_text())
        paths = [root / name for name in data["hashes"]]
        data["starts"] = {"0": outer(paths)}
        record = run(paths, data, archive / key if len(key) == 4 else None)
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(record) + "\n")
        tmp.replace(dest)
        print(key, flush=True)
