"""Rolling two-zone C3 track extraction, independent of catalog positions."""

import hashlib, json, sys
from pathlib import Path
import numpy as np
from faint import rank, contrast, read, time
from persistence import measure


def batch(t, maps, start, bounds):
    t = t - t[0]
    seeds = rank(t, np.stack(maps[:12]), bounds)
    if not seeds:
        return []
    strength, base = zip(*seeds)
    base = np.stack(base)
    offset = np.zeros((len(base), 2))
    velocity = offset.copy()
    points, support, peaks = [], [], []
    for k, m in enumerate(maps[12:], 12):
        dt = t[k] - t[k - 1]
        offset += velocity * dt
        pred = base[:, k] + offset
        points.append(pred.copy())
        good, values = [], []
        for i, p in enumerate(pred):
            shift, z = measure(m, p)
            good.append(z >= 2.5 and np.linalg.norm(shift) <= 2.5)
            values.append(round(z, 3))
            if z >= 2:
                offset[i] += 0.65 * shift
                velocity[i] = np.clip(
                    0.9 * velocity[i] + 0.22 * shift / max(dt, 0.3), -4, 4
                )
            else:
                velocity[i] *= 0.7
        support.append(good)
        peaks.append(values)
    xy = np.stack(points, axis=1)
    n = min(6, len(points))
    x, y = xy[:, :n].round().astype(int).transpose(2, 0, 1)
    samples = np.stack(
        [
            np.maximum.reduce(
                [
                    m[(y + dy).clip(0, 1023), (x + dx).clip(0, 1023)]
                    for dx in (-1, 0, 1)
                    for dy in (-1, 0, 1)
                ]
            )
            for m in maps[12 : 12 + n]
        ]
    ).clip(-2, 5)
    excess = np.diagonal(samples - np.median(samples, axis=0), axis1=0, axis2=2)
    return [
        dict(
            start=start,
            zone=bounds[0],
            rank=i + 1,
            seed=round(float(s), 4),
            xy=xy[i].round(3).tolist(),
            good=np.array(support, dtype=int)[:, i].tolist(),
            peak=np.array(peaks)[:, i].tolist(),
            excess=excess[i].round(4).tolist(),
        )
        for i, s in enumerate(strength)
    ]


def extract(paths):
    t = np.array([(time(p) - time(paths[0])).total_seconds() / 3600 for p in paths])
    if len(t) < 13 or np.any(np.diff(t) <= 0):
        raise ValueError("Need at least 13 increasing timestamps")
    tracks = []
    maps = []
    for start in range(0, len(t) - 12, 6):
        end = min(start + 28, len(t))
        maps.extend(contrast(read([p])[0]) for p in paths[start + len(maps) : end])
        for bounds in [(104, 370), (295, 510)]:
            tracks.extend(batch(t[start:end], maps, start, bounds))
        maps = maps[6:]
    return dict(
        files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        tracks=tracks,
    )


def save(paths, dest):
    if dest.exists():
        raise FileExistsError(dest)
    data = extract(paths)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":")))
    tmp.replace(dest)
    print(dest, flush=True)


if __name__ == "__main__":
    save(sorted(Path(sys.argv[1]).glob("*_c3_1024.jpg")), Path(sys.argv[2]))
