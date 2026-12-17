"""Online residual tracking. A prediction is locked before measuring each frame."""

import json, sys
from pathlib import Path
import numpy as np
from audit import reference
from seeds import cases, contrast, read, time


def measure(m, p):
    x, y = np.rint(p).astype(int)
    if min(x, y) < 6 or max(x, y) > 1017:
        return np.zeros(2), 0.0
    a = m[y - 4 : y + 5, x - 4 : x + 5]
    j, i = np.indices(a.shape)
    loss = (i + x - 4 - p[0]) ** 2 + (j + y - 4 - p[1]) ** 2
    v, u = np.unravel_index(np.argmax(np.clip(a, 0, 6) - 0.19 * loss), a.shape)
    return np.array([u + x - 4, v + y - 4]) - p, float(a[v, u])


def track(paths, base):
    n = len(base)
    offset = np.zeros((n, 2))
    velocity = offset.copy()
    predictions = []
    scores = []
    history = []
    last = time(paths[11])
    for k, path in enumerate(paths[12:], 12):
        dt = (time(path) - last).total_seconds() / 3600
        last = time(path)
        offset += velocity * dt
        pred = base[:, k] + offset
        predictions.append(pred.copy())
        m = contrast(read([path])[0])
        if len(history) < 6:
            history.append(m)
        support = []
        for i, p in enumerate(pred):
            shift, z = measure(m, p)
            support.append(z >= 2.5 and np.linalg.norm(shift) <= 2.5)
            if z >= 2:
                offset[i] += 0.65 * shift
                velocity[i] = np.clip(
                    0.9 * velocity[i] + 0.22 * shift / max(dt, 0.3), -4, 4
                )
            else:
                velocity[i] *= 0.7
        scores.append(support)
    predictions = np.stack(predictions, axis=1)
    from scipy.ndimage import maximum_filter

    samples = np.stack([maximum_filter(np.clip(m, -2, 5), 3) for m in history])
    x, y = predictions[:, : len(history)].round().astype(int).transpose(2, 0, 1)
    matrix = samples[:, y.clip(0, 1023), x.clip(0, 1023)]
    excess = np.diagonal(matrix - np.median(matrix, axis=0), axis1=0, axis2=2)
    return predictions, np.array(scores).T, excess


def report(paths, base, ref=None):
    pred, good, excess = track(paths, base)
    flags = good[:, :4].sum(1) >= 3
    sustained = flags & (good[:, 4:6].sum(1) == 2) if good.shape[1] >= 6 else None
    r = dict(
        frames=len(paths),
        initial=int(flags.sum()),
        persistent=int(sustained.sum()) if sustained is not None else None,
    )
    if sustained is not None:
        passed = (
            sustained & ((excess > 1).sum(axis=1) >= 4) & (excess.mean(axis=1) >= 1.2)
        )
        r.update(
            filtered=int(passed.sum()),
            accepted=(np.where(passed)[0] + 1).tolist(),
            excess=excess.mean(axis=1).astype(float).round(2).tolist(),
        )
    if ref:
        truth = np.array([ref[time(p).isoformat()[:16]] for p in paths[12:]])
        for name, xy in [("static", base[:, 12:]), ("online", pred)]:
            err = np.linalg.norm(xy - truth, axis=2)
            r[name] = dict(
                first=err[0].round(2).tolist(),
                median=np.median(err, axis=1).round(2).tolist(),
            )
        r["support"] = good[0].tolist()
    return r


if __name__ == "__main__":
    archive, quiet, cache = map(Path, sys.argv[1:])
    saved = {r["key"]: r for r in map(json.loads, cache.read_text().splitlines())}
    for key, paths in cases(archive, quiet):
        if key not in saved:
            continue
        row = saved[key]
        assert row["files"] == [p.name for p in paths]
        print(
            json.dumps(
                dict(
                    key=key,
                    **report(
                        paths,
                        np.array(row["tracks"]),
                        reference(archive / key, "C3") if len(key) == 4 else None,
                    )
                )
            ),
            flush=True,
        )
