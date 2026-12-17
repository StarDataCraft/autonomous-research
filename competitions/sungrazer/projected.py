"""Forced C3 contrast against rotated paths at matched solar radius."""

from identity import table, center, time, Path, np, json, sys
from point import read, contrast
from scipy.ndimage import maximum_filter


def forced(root, r):
    s = json.loads(Path("dual.json").read_text())["params"][0]
    c2, c3 = [center(sorted((root / c).glob("*.jpg")), c) for c in ("c2", "c3")]
    a = table(r["files"], r["xy"])[:12]
    v, p = np.polyfit(a[:, 0] - a[0, 0], (a[:, 1:] - c2) * s, 1)
    angles = np.arange(72) * np.pi / 36
    values = []
    for f in sorted((root / "c3").glob("*.jpg")):
        h = table([f], [[0, 0]])[0, 0] - a[0, 0]
        if not -5 <= h <= 0:
            continue
        x, y = v * h + p
        if not 105 <= np.hypot(x, y) <= 380:
            continue
        u = np.rint(c3[0] + x * np.cos(angles) - y * np.sin(angles)).astype(int)
        w = np.rint(c3[1] + x * np.sin(angles) + y * np.cos(angles)).astype(int)
        m = maximum_filter(contrast(read([f])[0]), 7)
        values.append(np.clip(m[w, u], 0, 5))
    if len(values) < 4:
        return dict(frames=len(values))
    z = np.array(values).mean(axis=0)
    return dict(
        frames=len(values),
        mean=round(float(z[0]), 3),
        control_median=round(float(np.median(z[1:])), 3),
        rank=int(1 + sum(z[1:] >= z[0])),
        paths=len(z),
    )


if __name__ == "__main__":
    print(
        json.dumps(
            [
                forced(Path(sys.argv[1]), r)
                for r in json.loads(Path(sys.argv[2]).read_text())
                if r["hits"] >= 3
            ]
        )
    )
