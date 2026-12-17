"""Scan C2 independently with four unseen exposures per window."""

from pathlib import Path
import sys, json
from forward import time, read
from evaluate import detect
from persistence import track
import numpy as np


def scan(paths):
    out = []
    for i in range(len(paths) - 16, -1, -8):
        window = paths[i : i + 16]
        t = np.array(
            [(time(p) - time(window[0])).total_seconds() / 3600 for p in window]
        )
        if np.diff(t).max() > 1:
            continue
        d = detect(read(window[:12]), list(map(time, window[:12])), "c2", None, 0)
        if not d["tracks"]:
            continue
        base = []
        for xy in d["tracks"]:
            v, b = np.polyfit(t[:12], xy, 1)
            base.append(t[:, None] * v + b)
        pred, g, _ = track(window, np.array(base))
        for j, xy in enumerate(d["tracks"]):
            out.append(
                dict(
                    files=[p.name for p in window],
                    xy=xy + pred[j].tolist(),
                    hits=int(g[j].sum()),
                )
            )
    return out


if __name__ == "__main__":
    print(json.dumps(scan(sorted(Path(sys.argv[1]).glob("*_c2_1024.jpg")))))
