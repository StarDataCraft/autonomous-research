"""Back-project fixed C2 fit, with the same acceleration trials at every control angle."""

from identity import table, center, Path, np, json, sys
from deep_stack import subtract, read, contrast
from scipy.ndimage import maximum_filter


def project(p, v, h, acc):
    # Radial inward acceleration, referenced to the C2 fit midpoint.
    return p + h * v - 0.5 * acc * h * h * p / np.linalg.norm(p)


def check(root, r):
    s = json.loads(Path("dual.json").read_text())["params"][0]
    c2, c3 = [center(sorted((root / c).glob("*.jpg")), c) for c in ("c2", "c3")]
    a = table(r["files"], r["xy"])[:12]
    mid = a[:, 0].mean()
    v, p = np.polyfit(a[:, 0] - mid, (a[:, 1:] - c2) * s, 1)
    angles = np.arange(72) * np.pi / 36
    grid = [0, 0.15, 0.30, 0.45, 0.60]
    frames = []
    for f in sorted((root / "c3").glob("*.jpg")):
        h = table([f], [[0, 0]])[0, 0] - mid
        if not -9 <= h <= -1.1:
            continue
        xy = np.array([project(p, v, h, q) for q in grid])
        if np.min(np.linalg.norm(xy, axis=1)) < 105:
            continue
        x, y = xy.T[:, :, None]
        u = np.rint(c3[0] + x * np.cos(angles) - y * np.sin(angles)).astype(int)
        w = np.rint(c3[1] + x * np.sin(angles) + y * np.cos(angles)).astype(int)
        frames.append((f, h, w, u))
    if len(frames) < 4:
        raise ValueError("insufficient shared coverage")
    z = np.stack([contrast(m) for m in read([f[0] for f in frames])])
    drift = json.loads(Path("field_audit.json").read_text())["stellar"]["velocity"]
    result = dict(frames=len(frames), accelerations=grid)
    for key, data in [
        ("raw", z),
        ("subtracted", subtract(z, np.array([f[1] for f in frames]), drift)),
    ]:
        scores = np.mean(
            [
                maximum_filter(m, 7)[w, u].clip(0, 5)
                for m, (_, _, w, u) in zip(data, frames)
            ],
            axis=0,
        )
        best = scores.max(axis=0)
        result[key] = dict(
            means=scores[:, 0].round(3).tolist(),
            ranks=[int(1 + sum(row[1:] >= row[0])) for row in scores],
            adjusted_rank=int(1 + sum(best[1:] >= best[0])),
        )
    return result


if __name__ == "__main__":
    r = next(r for r in json.loads(Path(sys.argv[2]).read_text()) if r["hits"] >= 3)
    print(json.dumps(check(Path(sys.argv[1]), r), indent=2))
