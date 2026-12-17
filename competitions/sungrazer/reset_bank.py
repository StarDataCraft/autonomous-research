"""Discard the first 18-frame tracker state; only use the second seed batch."""

import json
from pathlib import Path
import sys
from bank import run

if __name__ == "__main__":
    root, cache = map(Path, sys.argv[1:])
    for f in sorted(cache.glob("1*.json")):
        data = json.loads(f.read_text())
        if "6" not in data["starts"]:
            continue
        data["starts"] = {"0": data["starts"]["6"]}
        data["hashes"] = dict(list(data["hashes"].items())[6:])
        paths = [root / "c3" / p for p in data["hashes"]]
        print(json.dumps(run(paths, data, root / f.stem)), flush=True)
