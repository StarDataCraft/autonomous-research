"""Predict four future positions with no refitting. Output is private by default."""

from datetime import datetime
from pathlib import Path
import hashlib, json, sys
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter
from search import search, features


def time(path):
    return datetime.strptime(path.name[:13], "%Y%m%d_%H%M")


def read(paths):
    return np.stack([np.array(Image.open(p).convert("L")) for p in paths])


def forecast(t, xy):
    # Only the endpoints of the already ranked straight line are needed.
    v = (xy[-1] - xy[0]) / (t[len(xy) - 1] - t[0])
    return xy[0] + (t - t[0])[:, None] * v


def verify_maps(held, background):
    maps = []
    for f in held:
        d = f - background
        s = gaussian_filter(d, 1.05) - gaussian_filter(d, 3.2)
        z = s / (0.24 + uniform_filter(np.minimum(abs(s), 6), 39))
        z[963:, :432] = 0
        m = maximum_filter(np.clip(z - 1, 0, 6), 5)
        maps.append(m - uniform_filter(m, 25))
    return np.array(maps)


def controls(maps, xy):
    # Translate the entire predicted path by a fixed offset, preserving speed.
    a, b = np.mgrid[-32:33:3, -32:33:3]
    keep = (a * a + b * b >= 64) & (a * a + b * b <= 1024)
    offsets = np.vstack(([0, 0], np.column_stack([a[keep], b[keep]])))
    loc = np.rint(xy).astype(int)[:, None, :] + offsets
    ok = ((loc >= 3) & (loc < np.array(maps.shape[:0:-1]) - 3)).all(axis=(0, 2))
    if not ok[0] or ok.sum() < 100:
        return None
    x, y = loc[:, ok].transpose(2, 0, 1)
    vals = maps[np.arange(len(maps))[:, None], y, x]
    strength = np.minimum(vals, 4).mean(axis=0)
    rank = int(1 + (strength[1:] >= strength[0]).sum())
    hits = int((vals[:, 0] >= 2).sum())
    return dict(
        held=vals[:, 0].astype(float).round(3).tolist(),
        hits=hits,
        rank=rank,
        count=len(strength),
        review=bool(hits >= 3 and rank / len(strength) <= 0.01),
    )


def predict(paths, cam):
    if len(paths) != 12:
        raise ValueError("8 search + 4 holdout frames required")
    t = np.array([(time(p) - time(paths[0])).total_seconds() / 3600 for p in paths])
    if np.any(np.diff(t) <= 0) or np.any(np.diff(t) > 1):
        raise ValueError("Invalid cadence")
    train = read(paths[:8])
    out = search(t[:8], *features(train), cam)
    tracks = [forecast(t, xy) for _, xy in out]
    m = verify_maps(read(paths[8:]), np.median(train, axis=0).astype("f"))
    return dict(
        camera=cam,
        times=[time(p).isoformat() for p in paths],
        scores=[round(float(s), 4) for s, _ in out],
        tracks=[xy.round(3).tolist() for xy in tracks],
        checks=[controls(m, xy[8:]) for xy in tracks],
        inputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        null=[],
    )


def windows(paths, step=6):
    for end in sorted(
        set(range(len(paths), 11, -step)) | ({12} if len(paths) >= 12 else set()),
        reverse=True,
    ):
        batch = paths[end - 12 : end]
        if all(
            (time(b) - time(a)).total_seconds() <= 3600
            for a, b in zip(batch, batch[1:])
        ):
            yield batch


if __name__ == "__main__":
    root = Path(sys.argv[1])
    dest = Path(sys.argv[2])
    dest.mkdir(exist_ok=True, parents=True)
    for cam in sys.argv[3:] or ["c2", "c3"]:
        paths = sorted((root / cam).glob(f"????????_????_{cam}_1024.jpg"))
        for batch in windows(paths):
            target = dest / (batch[-1].stem + ".json")
            if target.exists():
                old = json.loads(target.read_text())
                if old["inputs"] == {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in batch
                }:
                    continue
            r = predict(batch, cam)
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(r, allow_nan=False))
            tmp.replace(target)
            print(
                target.name,
                [i + 1 for i, c in enumerate(r["checks"]) if c and c["review"]],
                flush=True,
            )
