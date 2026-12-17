"""Reproduce the NRL replay. Camera inferred from legacy GIF palette only."""

import hashlib
import io
import json
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from season import templates
from search import features, search


def detect(frames, times, camera, folder, controls=0):
    t = np.array([(d - times[0]).total_seconds() / 3600 for d in times])
    bank = (
        templates(folder)
        if camera == "c2" and times[0].month == 11 and times[0].day <= 15
        else None
    )
    m, p = features(frames)
    out = search(t, m, p, camera, bank)
    null = []
    for seed in range(1, controls + 1):
        ix = np.random.default_rng(seed).permutation(len(t))
        shuffled = search(t, m[ix], [p[i] for i in ix], camera, bank)
        null.append(round(float(shuffled[0][0]), 4) if shuffled else None)
    return dict(
        camera=camera,
        seasonal=bank is not None,
        null=null,
        scores=[round(float(s), 4) for s, _ in out],
        tracks=[xy.round(3).tolist() for _, xy in out],
    )


def replay(path, folder):
    z = zipfile.ZipFile(path)
    files = sorted(n for n in z.namelist() if n.endswith(".gif"))
    dates = [datetime.strptime(n[-15:-4], "%y%m%d_%H%M") for n in files]
    frames = np.stack(
        [np.asarray(Image.open(io.BytesIO(z.read(n))).convert("L")) for n in files]
    )
    c2 = frames.mean((1, 2)) < 50
    batches = []
    for camera, mask in [("c2", c2), ("c3", ~c2)]:
        if mask.any():
            idx = np.flatnonzero(mask)
            batch = detect(frames[mask], [dates[i] for i in idx], camera, folder)
            batches.append((idx, batch))
    # No reference position file is opened before both rankings are fixed.
    labels = {}
    for line in (
        z.read(next(n for n in z.namelist() if n.endswith("positions.txt")))
        .decode("latin1")
        .splitlines()
    ):
        if line.startswith("20"):
            date, clock, x, y, *extra = line.split()
            labels[datetime.strptime(date + clock[:5], "%Y/%m/%d%H:%M")] = (
                [int(x), int(y)],
                "[c2]" in line.lower(),
            )
    assert all(labels[d][1] == flag for d, flag in zip(dates, c2))
    truth = np.array([labels[d][0] for d in dates])
    errors = np.full((10, len(files)), np.inf)
    xy = np.zeros_like(truth, dtype=float)
    for idx, b in batches:
        for k, track in enumerate(b["tracks"]):
            errors[k, idx] = np.linalg.norm(np.array(track) - truth[idx], axis=1)
        xy[idx] = b["tracks"][0]
    med = np.median(errors, axis=1)
    return dict(
        source=path.name,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        frames=len(files),
        matched=len(files),
        first_within_5px=next((i + 1 for i, e in enumerate(med) if e <= 5), None),
        median_errors_px=med.round(3).tolist(),
        times=[d.isoformat() for d in dates],
        top_xy=xy.tolist(),
        cameras=[b["camera"] for _, b in batches],
        scores=[b["scores"] for _, b in batches],
    )


if __name__ == "__main__":
    for name in sys.argv[2:]:
        print(json.dumps(replay(Path(name), sys.argv[1]), allow_nan=False), flush=True)
