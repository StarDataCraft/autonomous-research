"""Search faint inward tracks with multiple independent peak pairings."""

import json, sys
from pathlib import Path
from datetime import datetime
import numpy as np
from faint import rank, contrast, read, time
from deep_stack import subtract
from audit import reference


def search(paths):
    t = np.array([(time(p) - time(paths[0])).total_seconds() / 3600 for p in paths])
    z = np.stack([contrast(m) for m in read(paths)])
    residual = subtract(z, t, [2.778, 0])
    return rank(t, residual, bounds=(110, 325), wide=True)


def run(folder, catalog, n):
    d = json.loads(Path("fine_results.json").read_text())[n]
    paths = [
        folder / datetime.fromisoformat(s).strftime("%Y%m%d_%H%M_c3_1024.jpg")
        for s in d["stamps"]
    ]
    out = search(paths)
    ref = reference(catalog / n, "C3")
    truth = np.array([ref[s] for s in d["stamps"]])
    err = [float(np.median(np.linalg.norm(xy - truth, axis=1))) for _, xy in out]
    return dict(
        rank=next((i + 1 for i, e in enumerate(err) if e <= 5), None),
        best=round(min(err), 2),
    )


if __name__ == "__main__":
    for n in sys.argv[3:]:
        print(n, run(Path(sys.argv[1]), Path(sys.argv[2]), n), flush=True)
