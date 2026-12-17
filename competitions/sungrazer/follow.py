"""Test frozen predictions on the next ten exposures, without refitting on them."""

import json, sys
from pathlib import Path
from datetime import datetime
import numpy as np
from forward import time
from triage import timing, response


def follow(root, d, k):
    cam = d["camera"]
    if cam not in ["c2", "c3"]:
        raise ValueError("Bad camera")
    end = datetime.fromisoformat(d["times"][-1])
    times = np.array(
        [(datetime.fromisoformat(s) - end).total_seconds() / 3600 for s in d["times"]]
    )
    paths = [
        p for p in sorted((root / cam).glob(f"*_{cam}_1024.jpg")) if time(p) > end
    ][:10]
    if len(paths) < 10:
        return dict(status="waiting", available=len(paths))
    future = np.array([(time(p) - end).total_seconds() / 3600 for p in paths])
    if np.max(np.diff(np.r_[0, future])) > 1:
        return dict(status="gap")
    # Linear extrapolation of the most recent eight model positions.
    pos = np.c_[future, np.ones(len(future))] @ np.polyfit(
        times[-8:], np.array(d["tracks"][k])[-8:], 1
    )
    record = dict(inputs=[p.name for p in paths], camera=cam)
    s = response(root, record, pos)
    if s is None:
        return dict(status="outside")
    stat = timing(s)
    return dict(
        status="tested", frames=len(paths), end=time(paths[-1]).isoformat(), **stat
    )


if __name__ == "__main__":
    _, root, file, k = sys.argv
    print(
        json.dumps(
            follow(Path(root), json.loads(Path(file).read_text()), int(k) - 1), indent=2
        )
    )
