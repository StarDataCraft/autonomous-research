"""Estimate C3 common motion from independent point-source displacement votes."""

from pathlib import Path
import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter
from scipy.spatial import cKDTree
from point import contrast, read, time


def peaks(path):
    m = contrast(read([path])[0])
    y, x = np.where((maximum_filter(m, 7) == m) & (m > 4))
    keep = (np.hypot(x - 512, y - 512) > 175) & (y < 930)
    y, x = y[keep], x[keep]
    k = np.argsort(-m[y, x])[:450]
    return np.column_stack((x[k], y[k]))


def vote(a, b):
    pairs = cKDTree(a).sparse_distance_matrix(cKDTree(b), 32, output_type="ndarray")
    d = b[pairs["j"]] - a[pairs["i"]]
    hist = np.histogram2d(*d.T, bins=np.arange(-32.5, 33))[0]
    sm = uniform_filter(hist, 3)
    mode = np.array(np.unravel_index(sm.argmax(), sm.shape)) - 32
    match = d[np.linalg.norm(d - mode, axis=1) <= 2]
    if len(match) < 12 or np.linalg.norm(mode) < 3:
        return None
    return np.median(match, axis=0), len(match)


def estimate(paths):
    samples = []
    for k in range(0, len(paths) - 9, 4):
        p, q = paths[k], paths[k + 9]
        dt = (time(q) - time(p)).total_seconds() / 3600
        if not 1 <= dt <= 5:
            continue
        result = vote(peaks(p), peaks(q))
        if result is not None:
            xy, n = result
            samples.append(
                dict(
                    pair=[p.name, q.name], votes=n, velocity=(xy / dt).round(3).tolist()
                )
            )
    if len(samples) < 3:
        raise ValueError("Insufficient coherent motion")
    v = np.array([s["velocity"] for s in samples])
    center = np.median(v, axis=0)
    return dict(
        velocity=center.tolist(),
        scatter=float(np.median(np.linalg.norm(v - center, axis=1))),
        samples=samples,
    )


def residual(paths, xy, velocity):
    t = np.array([(time(p) - time(paths[0])).total_seconds() / 3600 for p in paths])
    v = np.polyfit(t, xy, 1)[0]
    return float(np.linalg.norm(v - velocity))
