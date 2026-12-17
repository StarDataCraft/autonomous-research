"""Freeze rankings before reading any follow-up pixels."""

from datetime import datetime
import json, sys
from pathlib import Path
import numpy as np
from faint import rank, contrast, read, time
from quiet import DAYS, EXTRA


def cases(archive, empty):
    for row in map(json.loads, Path("external.jsonl").read_text().splitlines()):
        if row.get("method") == "faint":
            yield str(row["target"]), [
                archive
                / "c3"
                / datetime.fromisoformat(s).strftime("%Y%m%d_%H%M_c3_1024.jpg")
                for s in row["times"]
            ]
    for day in DAYS + EXTRA:
        key = str(day) if day > 100 else f"201002{day:02}"
        yield key, sorted((empty / key).glob("*.jpg"))


def predict(paths):
    t = np.array([(time(p) - time(paths[0])).total_seconds() / 3600 for p in paths])
    z = np.stack([contrast(f) for f in read(paths[:12])])
    return [xy.round(4).tolist() for _, xy in rank(t, z)]


if __name__ == "__main__":
    for key, paths in cases(*map(Path, sys.argv[1:])):
        if len(paths) >= 16:
            print(
                json.dumps(
                    dict(key=key, files=[p.name for p in paths], tracks=predict(paths))
                ),
                flush=True,
            )
