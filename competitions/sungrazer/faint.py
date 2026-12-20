"""C3 inner-field search using capped multi-frame point-source support."""

from pathlib import Path
import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter
from scipy.spatial import cKDTree
from point import contrast, read, time, controls, maps


def rank(t, z, bounds=(104, 370), wide=False):
    n = len(z)
    y, x = np.ogrid[:1024, :1024]
    radius = np.hypot(x - 512, y - 512)
    roi = (radius > bounds[0]) & (radius < bounds[1])
    pts = []
    strength = []
    for m in z:
        iy, ix = np.where(roi & (maximum_filter(m, 5) == m) & (m > 1.8))
        k = np.argsort(-m[iy, ix])[:4600]
        pts.append(np.column_stack([ix[k], iy[k]]))
        s = maximum_filter(np.clip(m - 0.8, 0, 3), 3)
        strength.append((s - uniform_filter(s, 17)) * roi)
    candidates = []
    tau = t / t[n - 1]
    pairs0 = [(1, n - 2), (n // 4, n - 1), (n // 3, 3 * n // 4)]
    if n == 5:
        pairs0 = [(0, 4), (0, 3), (1, 4), (1, 3)]
    elif wide:
        pairs0 += [(0, n - 1), (0, n - 4), (2, n - 3), (1, n - 5), (4, n - 2)]
    for i, j in pairs0:
        h = t[j] - t[i]
        pairs = cKDTree(pts[i]).sparse_distance_matrix(
            cKDTree(pts[j]), 17 * h, output_type="ndarray"
        )
        pairs = pairs[pairs["v"] > 4 * h]
        a = pts[i][pairs["i"]]
        d = pts[j][pairs["j"]] - a
        radial = 512 - a
        keep = (
            (d * radial).sum(1) > 0.65 * np.linalg.norm(radial, axis=1) * pairs["v"]
        ) & (abs(d[:, 1]) > 2 * h)
        a, d = a[keep], d[keep]
        for q in (0, 0.15, 0.28):
            u = tau + q * tau * (tau - 1)
            f = (u - u[i]) / (u[j] - u[i])
            idx = np.arange(len(a))
            score = np.zeros(len(a))
            hits = np.zeros(len(a), int)
            order = list(
                dict.fromkeys([n // 2, 0, n - 3, 2, n // 2 + 1, n - 1] + list(range(n)))
            )
            for count, k in enumerate(order, 1):
                if count == 6:
                    idx = np.where(hits >= 2)[0]
                x, y = np.rint(a[idx] + f[k] * d[idx]).astype(int).T
                good = (x >= 0) & (x < 1024) & (y >= 0) & (y < 1024)
                v = strength[k][y[good], x[good]]
                score[idx[good]] += v
                hits[idx[good]] += v > 1
            for m in idx[np.argsort(-score[idx])[:30]]:
                candidates.append((score[m] / n, a[m] + f[:, None] * d[m]))
    out = []
    for s, xy in sorted(candidates, key=lambda v: -v[0]):
        if all(
            np.median(np.linalg.norm(xy[:n] - other[:n], axis=1)) > 5
            for _, other in out
        ):
            out.append((s, xy))
        if len(out) >= (30 if wide else 10):
            break
    return out


def detect(paths):
    t = np.array([(time(p) - time(paths[0])).total_seconds() / 3600 for p in paths])
    train = np.array([contrast(f) for f in read(paths[:-4])])
    out = rank(t, train)
    held = maps([contrast(f) for f in read(paths[-4:])])
    return [(s, xy, controls(held, xy[-4:])) for s, xy in out]


if __name__ == "__main__":
    import json, sys
    from point import sweep

    dest = Path(sys.argv[2])
    dest.mkdir(exist_ok=True, parents=True)
    for batch in sweep(sorted((Path(sys.argv[1]) / "c3").glob("*_c3_1024.jpg"))):
        out = detect(batch)
        record = dict(
            camera="c3",
            times=[time(p).isoformat() for p in batch],
            inputs=[p.name for p in batch],
            scores=[round(float(s), 4) for s, _, _ in out],
            tracks=[xy.round(3).tolist() for _, xy, _ in out],
            checks=[c for _, _, c in out],
            null=[],
        )
        (dest / (batch[-1].stem + ".json")).write_text(json.dumps(record))
        print(
            batch[0].name,
            [i + 1 for i, c in enumerate(record["checks"]) if c and c["review"]],
            flush=True,
        )
