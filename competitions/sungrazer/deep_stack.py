"""Shift-and-stack with a star-aligned temporal template."""

import json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import shift, maximum_filter
from point import contrast, read, time


def subtract(z, t, velocity):
    offsets = np.outer(t - t.mean(), velocity)[:, ::-1]

    def move(m, d):
        return shift(m, d, order=1, mode="nearest")

    template = np.median([move(m, -d) for m, d in zip(z, offsets)], axis=0)
    return np.stack([m - move(template, d) for m, d in zip(z, offsets)])


def stack(z, t, velocities, margin):
    h, w = z.shape[1:]
    total = np.full((h - 2 * margin, w - 2 * margin), -np.inf)
    index = np.zeros(total.shape, int)
    for j, v in enumerate(velocities):
        offsets = np.rint(np.outer(t - t.mean(), v)).astype(int)
        if np.abs(offsets).max() > margin:
            raise ValueError("increase margin")
        score = sum(
            m[margin + y : h - margin + y, margin + x : w - margin + x]
            for m, (x, y) in zip(z, offsets)
        ) / len(z)
        index[score > total] = j
        np.maximum(total, score, out=total)
    return total, index


def trial(root, end=None):
    paths = sorted((root / "c3").glob("*.jpg"))[:end][-12:]
    t = np.array([(time(p) - time(paths[0])).total_seconds() / 3600 for p in paths])
    raw = read(paths).astype("f")
    drift = json.loads(Path("field_audit.json").read_text())["stellar"]["velocity"]
    grid = np.array(
        [
            (x, y)
            for x in range(-12, 13, 3)
            for y in range(-12, 13, 3)
            if 4 <= np.hypot(x, y) <= 14
        ]
    )
    rng = np.random.default_rng(701)
    result = {}
    for amp in [0, 2, 4, 6]:
        rng = np.random.default_rng(701)
        counts = [0, 0, 0, 0]
        for x, y in [
            (i, j)
            for i in range(0, 960, 120)
            for j in range(0, 960, 120)
            if 200 < np.hypot(i + 60 - 512, j + 60 - 512) < 450
        ]:
            cube = raw[:, y : y + 120, x : x + 120].copy()
            pos = rng.uniform(43, 77, 2)
            v = grid[rng.integers(len(grid))] + rng.uniform(-1, 1, 2)
            yy, xx = np.indices((120, 120))
            for m, (a, b) in zip(cube, pos + np.outer(t - t.mean(), v)):
                m += amp * np.exp(-((xx - a) ** 2 + (yy - b) ** 2) / 2)
            z = np.stack([contrast(m) for m in cube])
            clean = subtract(z, t, drift)
            for j, data in enumerate([z, clean, clean.clip(-1, 1.5)]):
                scores, _ = stack(data.clip(-2, 4), t, grid, 22)
                peak = (
                    np.array(np.unravel_index(scores.argmax(), scores.shape))[::-1] + 22
                )
                counts[j] += int(np.linalg.norm(peak - pos) <= 3)
            counts[3] += 1
        result[amp] = counts
        print(amp, counts, flush=True)
    Path(sys.argv[2] + ".stats").write_text(json.dumps(result, indent=2) + "\n")
    z = subtract(np.stack([contrast(m) for m in raw]), t, drift)
    scores, idx = stack(z.clip(-2, 4), t, grid, 22)
    y, x = np.indices(scores.shape)
    radius = np.hypot(x + 22 - 512, y + 22 - 512)
    peaks = (maximum_filter(scores, 15) == scores) & (radius > 150) & (radius < 450)
    y, x = np.where(peaks)
    order = np.argsort(-scores[y, x])[:20]
    return [
        dict(
            score=float(scores[b, a]),
            xy=[int(a + 22), int(b + 22)],
            velocity=grid[idx[b, a]].tolist(),
        )
        for b, a in zip(y[order], x[order])
    ]


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(
        json.dumps(
            trial(Path(sys.argv[1]), int(sys.argv[3]) if len(sys.argv) > 3 else None)
        )
    )
