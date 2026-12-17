"""Independent PSF-like contrast for suppressing broad edges and star ghosts."""

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter
from search import search
from forward import read, time, forecast, controls


def curve(t, xy, train):
    """Fit a weakly regularized quadratic only on observed peak centers."""
    n = len(train)
    x = (t - t[0]) / (t[n - 1] - t[0])
    base = forecast(t, xy)
    if n < 12:
        return base
    design = np.column_stack([1 - x, x, 4 * x * (1 - x)])
    pred = base.copy()
    for radius in (4, 3, 2):
        centers = []
        indices = []
        for k, (u, v) in enumerate(pred[:n]):
            a, b = round(u), round(v)
            if min(a, b) < 6 or max(a, b) > 1017:
                continue
            patch = train[k, b - radius : b + radius + 1, a - radius : a + radius + 1]
            j, i = np.unravel_index(np.argmax(patch), patch.shape)
            if patch[j, i] >= 2:
                centers.append([a + i - radius, b + j - radius])
                indices.append(k)
        if len(indices) < 0.65 * n or max(indices) - min(indices) < 0.8 * (n - 1):
            return base
        A = design[indices]
        residual = np.array(centers) - base[indices]
        shift = design @ np.linalg.solve(
            A.T @ A + np.diag([0.18, 0.18, 0.35]), A.T @ residual
        )
        if np.linalg.norm(shift[-1]) > 12:
            return base
        pred = base + shift
    return pred


def contrast(frame):
    f = frame.astype(np.float32)
    s = gaussian_filter(f, 0.9) - gaussian_filter(f, 2.2)
    z = s / (0.22 + uniform_filter(np.minimum(abs(s), 4), 31))
    z[964:, :432] = 0
    z[:4] = z[-4:] = z[:, :4] = z[:, -4:] = 0
    return z


def maps(z):
    return np.stack([maximum_filter(np.clip(s - 1, 0, 4), 3) for s in z])


def track(paths, cam, refine=False):
    t = np.array([(time(p) - time(paths[0])).total_seconds() / 3600 for p in paths])
    train = np.stack([contrast(f) for f in read(paths[:-4])])
    if cam == "c3":
        # Approximate sidereal drift at 56 arcsec per pixel.
        shifts = np.rint(t[:-4] * 2.64).astype(int)
        field = np.median(
            np.stack([np.roll(f, -k, axis=1) for f, k in zip(train, shifts)]), axis=0
        )
        stars = maximum_filter(field.clip(min=0), 3)
        for f, k in zip(train, shifts):
            f -= np.roll(stars, k, axis=1)
    bg = np.median(train, axis=0).clip(min=0)
    pts = []
    train -= bg
    for s in train:
        y, x = np.where((s == maximum_filter(s, 5)) & (s > 2))
        order = np.argsort(-s[y, x])[:1550]
        pts.append(np.column_stack([x[order], y[order]]))
    if refine == "accel":
        from accelerated import propose

        out = propose(t, train)
    else:
        out = search(t[:-4], maps(train), pts, cam, speeds=(4, 21) if refine else None)
    locked = []
    for s, xy in out:
        full = (
            xy
            if refine == "accel"
            else curve(t, xy, train) if refine else forecast(t, xy)
        )
        locked.append((s, full))
    test = maps(
        [
            contrast(f)
            - bg
            - (np.roll(stars, round(h * 2.64), axis=1) if cam == "c3" else 0)
            for f, h in zip(read(paths[-4:]), t[-4:])
        ]
    )
    result = []
    for s, full in locked:
        c = controls(test, full[-4:])
        result.append((float(s), full, c))
    return result


def sweep(paths, step=12):
    for end in sorted(
        set(range(len(paths), 27, -step)) | ({28} if len(paths) >= 28 else set()),
        reverse=True,
    ):
        batch = paths[end - 28 : end]
        if all(
            (time(b) - time(a)).total_seconds() <= 3600
            for a, b in zip(batch, batch[1:])
        ):
            yield batch


if __name__ == "__main__":
    import sys, json
    from pathlib import Path

    dest = Path(sys.argv[2])
    dest.mkdir(parents=True, exist_ok=True)
    for batch in sweep(sorted((Path(sys.argv[1]) / "c3").glob("*_c3_1024.jpg"))):
        out = track(
            batch, "c3", "accel" if "--accel" in sys.argv else "--refine" in sys.argv
        )
        r = dict(
            camera="c3",
            times=[time(p).isoformat() for p in batch],
            inputs=[p.name for p in batch],
            scores=[round(s, 4) for s, _, _ in out],
            tracks=[xy.round(3).tolist() for _, xy, _ in out],
            checks=[c for _, _, c in out],
            null=[],
        )
        (dest / (batch[-1].stem + ".json")).write_text(json.dumps(r))
        print(
            batch[0].name,
            [i + 1 for i, c in enumerate(r["checks"]) if c and c["review"]],
            flush=True,
        )
