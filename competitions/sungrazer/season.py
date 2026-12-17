"""Early-November LASCO C2 velocity templates from other years."""

from datetime import datetime
from pathlib import Path
import numpy as np

IDS = [1723, 1731, 1941, 1942, 1943, 1945, 1946, 1947, 1948, 1949, 1950, 1951]


def templates(folder):
    rows = []
    for number in IDS:
        data = []
        for line in (Path(folder) / str(number)).read_text().splitlines():
            if " C2 " in line:
                date, clock, _, x, y = line.split()[:5]
                data.append(
                    (
                        datetime.fromisoformat(date + "T" + clock),
                        float(x),
                        1024 - float(y),
                    )
                )
        start, x, y = data[0]
        end, u, w = data[-1]
        hours = (end - start).total_seconds() / 3600
        rows.append([x, y, (u - x) / hours, (w - y) / hours])
    return np.array(rows)


def prior(a, v, bank):
    best = np.full(len(a), np.inf)
    for x, y, vx, vy in bank:
        dy = a[:, 1] - y
        dist = ((a[:, 0] - x - dy * vx / vy) / 65) ** 2 + (dy / 140) ** 2
        dist += ((v[:, 0] - vx) / 4) ** 2 + ((v[:, 1] - vy) / 4) ** 2
        best = np.minimum(best, dist)
    return np.exp(-best / 6)
