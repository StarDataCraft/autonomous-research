"""Exploratory radial acceleration hypotheses for archived C3 sequences."""

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree


def propose(t, train):
    n = len(train)
    tau = t / t[n - 1]
    yy, xx = np.ogrid[:1024, :1024]
    radius = np.hypot(xx - 506, yy - 529)
    valid = (radius > 107) & (radius < 495)
    pts = []
    for s in train:
        y, x = np.where(valid & (s == maximum_filter(s, 5)) & (s > 2))
        k = np.argsort(-s[y, x])[:2200]
        pts.append(np.column_stack((x[k], y[k])))
    strength = np.stack(
        [maximum_filter(np.clip(s - 1.5, 0, 8), 3) * valid for s in train]
    )
    candidates = []
    for i, j in [(n // 3, n - 1), (n // 2, n - 2), (n // 4, 3 * n // 4), (1, n - 1)]:
        a, b = pts[i], pts[j][:700]
        delta = t[j] - t[i]
        pairs = cKDTree(a).sparse_distance_matrix(
            cKDTree(b), delta * 18, output_type="ndarray"
        )
        pairs = pairs[pairs["v"] > 4 * delta]
        start = a[pairs["i"]]
        move = b[pairs["j"]] - start
        center = np.array([506, 529]) - start
        keep = (
            (center * move).sum(1) > 0.7 * np.linalg.norm(center, axis=1) * pairs["v"]
        ) & (abs(move[:, 1]) > delta * 2)
        start, move = start[keep], move[keep]
        for q in (0, 0.12, 0.24):
            law = tau + q * tau * (tau - 1)
            frac = (law - law[i]) / (law[j] - law[i])
            sums = np.zeros(len(start))
            for m, h in zip(strength, frac):
                x, y = np.rint(start + h * move).astype(int).T
                ok = (x >= 0) & (x < 1024) & (y >= 0) & (y < 1024)
                sums[ok] += m[y[ok], x[ok]]
            for k in np.argsort(-sums)[:25]:
                candidates.append((sums[k] / n, start[k] + frac[:, None] * move[k]))
    out = []
    for s, xy in sorted(candidates, key=lambda v: -v[0]):
        if all(
            np.median(np.linalg.norm(xy[:n] - other[:n], axis=1)) > 5
            for _, other in out
        ):
            out.append((s, xy))
        if len(out) == 10:
            break
    return out


if __name__ == "__main__":
    import json, sys
    from historical import trial
    from pathlib import Path

    for n in [1521, 1522, 1517, 1518, 1519, 1520, 1512, 1514, 1509, 1513]:
        print(json.dumps(trial(Path(sys.argv[1]), n, "accel")), flush=True)
