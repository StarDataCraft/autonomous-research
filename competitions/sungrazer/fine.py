"""C3 blind full-field search. No input catalog coordinates."""

import numpy as np
from scipy.ndimage import map_coordinates, maximum_filter, shift
from deep_stack import stack, subtract, contrast, read, time
from starfield import vote, peaks


def clean(z, t, v):
    offsets = np.outer(t - t.mean(), v)[:, ::-1]
    aligned = np.stack(
        [shift(m, -d, order=1, mode="nearest") for m, d in zip(z, offsets)]
    )
    # Cross-fit alternating exposures so an image cannot subtract itself.
    templates = [np.median(aligned[i::2], axis=0) for i in (0, 1)]
    return np.stack(
        [
            m - shift(templates[1 - i % 2], d, order=1, mode="nearest")
            for i, (m, d) in enumerate(zip(z, offsets))
        ]
    )


def refine(z, t, tracks):
    delta = np.indices((3, 3, 5, 5)).reshape(4, -1).T * [0.5, 0.5, 0.75, 0.75] - [
        0.5,
        0.5,
        1.5,
        1.5,
    ]
    grid = np.asarray(tracks)[:, None, :] + delta
    scores = np.zeros(grid.shape[:2])
    for m, h in zip(z, t - t.mean()):
        p = grid[:, :, :2] + h * grid[:, :, 2:]
        scores += map_coordinates(m, [p[:, :, 1], p[:, :, 0]], order=1, cval=-2)
    ix = np.argmax(scores, axis=1)
    order = np.argsort(-scores.max(axis=1))
    return grid[np.arange(len(ix)), ix][order].tolist()


def detect(paths):
    t = np.array([(time(p) - time(paths[0])).total_seconds() / 3600 for p in paths])
    votes = []
    for i in range(3):
        pair = vote(peaks(paths[i]), peaks(paths[i + 9]))
        if pair is not None:
            votes.append(pair[0] / (t[i + 9] - t[i]))
    v = np.median(votes, axis=0) if votes else np.array([2.778, 0])
    z = np.stack([contrast(m) for m in read(paths)])
    grid = np.array(
        [
            (x, y)
            for x in range(-12, 13, 3)
            for y in range(-12, 13, 3)
            if 4 <= np.hypot(x, y) <= 14
        ]
    )
    margin = int(np.ceil(abs(t - t.mean()).max() * 12)) + 2
    out = {}
    for key, f in [("median", subtract), ("split", clean)]:
        residual = f(z, t, v).clip(-2, 4)
        score, index = stack(residual, t, grid, margin)
        y, x = np.indices(score.shape)
        radius = np.hypot(x + margin - 512, y + margin - 512)
        b, a = np.where(
            (score == maximum_filter(score, 11)) & (radius > 105) & (radius < 490)
        )
        k = np.argsort(-score[b, a])[:100]
        seeds = np.column_stack([a[k] + margin, b[k] + margin, grid[index[b[k], a[k]]]])
        out[key] = seeds[:20].tolist()
        out[key + "_fine"] = refine(residual, t, seeds)[:20]
    return out
