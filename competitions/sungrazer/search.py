"""Motion hypotheses from local contrast peaks, scored on all frames."""

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter
from scipy.spatial import cKDTree


def features(frames):
    bg = np.median(frames, axis=0).astype("f")
    maps, peaks = [], []
    for frame in frames:
        d = frame - bg
        s = gaussian_filter(d, 1.05) - gaussian_filter(d, 3.2)
        noise = uniform_filter(np.minimum(abs(s), 6), 39)
        z = s / (0.24 + noise)
        z[963:, :432] = 0
        z[:3] = z[-3:] = z[:, :3] = z[:, -3:] = 0
        y, x = np.where((z == maximum_filter(z, 5)) & (z > 2))
        k = np.argsort(-z[y, x])[:1550]
        peaks.append(np.column_stack([x[k], y[k]]))
        maps.append(maximum_filter(np.clip(z - 1, 0, 6), 3))
    maps = np.array(maps)
    maps[:, (maps > 3).mean(0) > 0.55] = 0
    for m in maps:
        m -= uniform_filter(m, 19)
    return maps, peaks


def search(t, maps, peaks, camera, bank=None, speeds=None):
    n = len(t)
    t = t - t[0]
    candidates = []
    low, high = speeds or ((30, 99) if camera == "c2" else (6, 21))
    for i, j in [
        (0, n - 1),
        (1, n - 2),
        (n // 4, n - 1),
        (0, 2 * n // 3),
        (n // 4, 3 * n // 4),
        (0, n // 2),
        (0, max(2, n // 3)),
    ]:
        dt = t[j] - t[i]
        limit = 400 if n > 30 else 1550
        pairs = cKDTree(peaks[i][:limit]).sparse_distance_matrix(
            cKDTree(peaks[j][:limit]), high * dt, output_type="ndarray"
        )
        pairs = pairs[pairs["v"] > low * dt]
        a, b = peaks[i][pairs["i"]], peaks[j][pairs["j"]]
        r = 512 - a
        delta = b - a
        ok = ((delta * r).sum(1) > 0.45 * np.linalg.norm(r, axis=1) * pairs["v"]) & (
            abs(delta[:, 1]) > low * 0.48 * dt
        )
        v = delta[ok] / dt
        a = a[ok] - t[i] * v
        score = np.zeros(len(a))
        for h, m in zip(t, maps):
            x, y = np.rint(a + h * v).astype(int).T
            valid = (x >= 0) & (x < 1024) & (y >= 0) & (y < 1024)
            values = m[y[valid], x[valid]]
            score[valid] += values if bank is None else np.minimum(values, 2.5)
        if bank is not None:
            from season import prior

            score *= prior(a, v, bank)
        for k in np.argsort(-score)[:40]:
            candidates.append((score[k] / n, a[k] + t[:, None] * v[k]))
    out = []
    for score, xy in sorted(candidates, key=lambda c: -c[0]):
        if all(np.mean(np.linalg.norm(xy - other, axis=1)) > 6 for _, other in out):
            out.append((score, xy))
        if len(out) == 10:
            break
    return out
