"""Evaluate a screened window without requiring all ten later frames."""

from stack_follow import evidence
from starfield import estimate
from forward import time, controls, verify_maps, read
from pathlib import Path
from datetime import datetime
import json, sys
import numpy as np
from triage import duplicates, reports


def evaluate(root, record, feed):
    cam = record["camera"]
    ts = list(map(datetime.fromisoformat, record["times"]))
    paths = sorted((root / cam).glob("*jpg"))
    future = [p for p in paths if 0 < (time(p) - ts[-1]).total_seconds() <= 21600][:10]
    continuous = []
    for f in future:
        previous = time(continuous[-1]) if continuous else ts[-1]
        if (time(f) - previous).total_seconds() > 3600:
            break
        continuous.append(f)
    future = continuous
    field = estimate(paths) if cam == "c3" else None
    out = []
    for xy, c in zip(record["tracks"], record["checks"]):
        if not c or not c["review"]:
            continue
        v, p = np.polyfit(
            [(d - ts[-1]).total_seconds() / 3600 for d in ts[-8:]], xy[-8:], 1
        )
        q = p + np.outer([(time(f) - ts[-1]).total_seconds() / 3600 for f in future], v)
        hits = evidence(future, q)
        background = np.median(
            read([root / cam / f for f in list(record["inputs"])[:8]]), axis=0
        ).astype("f")
        repeat = (
            controls(verify_maps(read(future), background), q)
            if len(future) >= 4
            else None
        )
        out.append(
            dict(
                repeat=repeat,
                frames=len(hits),
                hits=sum(hits),
                field_delta=(
                    round(float(np.linalg.norm(v - field["velocity"])), 2)
                    if field
                    else None
                ),
                report_matches=len(duplicates(record, xy, feed)) if feed else None,
            )
        )
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
    feed = reports(Path(sys.argv[2]).read_text())
    print(len(feed))
    for f in sorted(root.glob("*.json")):
        print(f.name, evaluate(root, json.loads(f.read_text()), feed))
