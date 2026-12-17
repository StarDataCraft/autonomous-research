"""Map LASCO C2 to C3 with historical tracks and split validation by year."""

from pathlib import Path
import sys, json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import numpy as np
from scipy.optimize import least_squares
from fetch import get, NRL


def download(root):
    ids = Path(__file__).with_name("dual_ids.txt").read_text().split()

    def one(n):
        from urllib.error import HTTPError

        try:
            get(f"{NRL}comet_txts/soho{n}_xy.txt", root / n)
        except HTTPError as e:
            if e.code != 404:
                raise

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(one, ids))
    return ids


def parse(file):
    data = {k: [] for k in ["C2", "C3"]}
    for line in file.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        row = line.split()
        if len(row) < 5 or row[2] not in data:
            continue
        date, t, c, x, y = row[:5]
        h = (
            datetime.fromisoformat(date + "T" + t) - datetime(2000, 1, 1)
        ).total_seconds() / 3600
        data[c].append([h, float(x), 1024 - float(y)])
    return tuple(np.array(sorted(rows)).reshape(-1, 3) for rows in data.values())


def model(rows):
    # Each object contributes at most one near-simultaneous observation.
    pairs = []
    for a, b in rows.values():
        if not len(a) or len(b) < 3:
            continue
        dist = abs(a[:, None, 0] - b[:, 0])
        i, j = np.unravel_index(dist.argmin(), dist.shape)
        if dist[i, j] > 0.51:
            continue
        z = b[max(0, j - 1) : j + 2]
        v = np.polyfit(z[:, 0] - b[j, 0], z[:, 1:], 1)[0]
        pairs.append((a[i, 1:] - 512, b[j, 1:] + v * (a[i, 0] - b[j, 0])))
    x, y = np.array(pairs).transpose(1, 0, 2)
    orientation = (y[:, 1] - 0.213 * x[:, 1] > 512).astype(int)

    def error(p):
        return (x * p[0] + p[1:].reshape(2, 2)[orientation] - y).ravel()

    fit = least_squares(error, [0.213, 520, 489, 506, 534], loss="soft_l1")
    return fit.x, len(x)


def link(a, b, params, choice=None):
    """C2 start vs C3 end. Rows contain hours, x and y in top-left origin."""
    left = a[: min(len(a), 5)]
    right = b[-min(len(b), 8) :]
    dt = left[0, 0] - right[-1, 0]
    scale = params[0]
    offsets = np.array(params[1:]).reshape(2, 2)
    v2, p2 = np.polyfit(left[:, 0] - left[0, 0], (left[:, 1:] - 512) * scale, 1)
    v3, p3 = np.polyfit(right[:, 0] - left[0, 0], right[:, 1:], 1)
    pos = np.linalg.norm(p2 + offsets - p3, axis=1)
    which = int(pos.argmin()) if choice is None else choice
    return dict(
        gap_hours=round(float(dt), 3),
        position_px=round(float(pos[which]), 3),
        velocity_px_h=round(float(np.linalg.norm(v2 - v3)), 3),
        configuration=which,
        compatible=bool(pos[which] <= 8 and np.linalg.norm(v2 - v3) <= 4),
    )


def audit(root):
    ids = download(root)
    data = {int(n): parse(root / n) for n in ids if (root / n).exists()}
    fit, count = model({n: d for n, d in data.items() if n <= 1597})
    cases = {
        n: (a, b)
        for n, (a, b) in data.items()
        if n > 1597 and len(a) >= 3 and len(b) >= 5 and abs(a[0, 0] - b[-1, 0]) <= 3
    }
    yes = {n: link(a, b, fit) for n, (a, b) in cases.items()}
    no = []
    for n, (a, b) in cases.items():
        for other, (c, _) in cases.items():
            if other == n:
                continue
            shifted = c.copy()
            shifted[:, 0] += a[0, 0] - c[0, 0]
            no.append(link(shifted, b, fit)["compatible"])
    return dict(
        requested=len(ids),
        unavailable=[n for n in ids if int(n) not in data],
        training_pairs=count,
        params=fit.round(6).tolist(),
        held=yes,
        positive_matches=sum(r["compatible"] for r in yes.values()),
        decoy_matches=sum(no),
        decoys=len(no),
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
