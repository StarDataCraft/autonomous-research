"""Private cross-camera consistency check, using the solar overlays for orientation."""

import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from datetime import datetime
from forward import time, read, controls
from point import contrast, maps
from dual import link


def center(paths, cam):
    image = np.median(read(paths[::16]), axis=0)
    y, x = np.where(image > 220)
    ok = np.hypot(x - 512, y - 512) < (110 if cam == "c2" else 53)
    x, y = x[ok], y[ok]
    if len(x) < 100:
        raise ValueError("Solar overlay unavailable")
    p = least_squares(
        lambda p: np.hypot(x - p[0], y - p[1]) - p[2], [512, 512, 40], loss="soft_l1"
    ).x
    if abs(p[2] - (83 if cam == "c2" else 18)) > 3:
        raise ValueError("Unexpected overlay radius")
    return p[:2]


def rows(d, k, start):
    t = [(datetime.fromisoformat(s) - start).total_seconds() / 3600 for s in d["times"]]
    return np.column_stack((t, d["tracks"][k]))


def bridge(root, c2, k2, c3, k3):
    fit = np.array(
        json.loads(Path(__file__).with_name("dual.json").read_text())["params"]
    )
    start = datetime.fromisoformat(c2["times"][0])
    day = start.strftime("%Y%m%d")
    files = {cam: sorted((root / cam).glob(day + "*.jpg")) for cam in ("c2", "c3")}
    offset = center(files["c3"], "c3") - fit[0] * (center(files["c2"], "c2") - 512)
    choice = int(np.linalg.norm(fit[1:].reshape(2, 2) - offset, axis=1).argmin())
    a, b = rows(c2, k2, start), rows(c3, k3, start)
    if not 0 < a[0, 0] - b[-1, 0] <= 3:
        raise ValueError("Expected positive gap up to 3 hours")
    hist = link(a, b, fit, choice)
    fit[1 + 2 * choice : 3 + 2 * choice] = offset
    current = link(a, b, fit, choice)
    gap = [
        p
        for p in sorted((root / "c3").glob("*_c3_1024.jpg"))
        if b[-1, 0] < (time(p) - start).total_seconds() / 3600 < 0
    ]
    if not gap:
        raise ValueError("No intermediate images")
    h = np.array([(time(p) - start).total_seconds() / 3600 for p in gap])
    full = b[-1, 1:] + (1 - h[:, None] / b[-1, 0]) * (
        (a[0, 1:] - 512) * fit[0] + offset - b[-1, 1:]
    )
    check = controls(maps([contrast(im) for im in read(gap)]), full)
    if check:
        check.pop("review")
    return dict(
        historical=hist,
        overlay=current,
        overlay_offset=offset.round(3).tolist(),
        gap_frames=len(gap),
        interpolation=check,
    )


if __name__ == "__main__":
    _, folder, p2, k2, p3, k3 = sys.argv
    print(
        json.dumps(
            bridge(
                Path(folder),
                json.loads(Path(p2).read_text()),
                int(k2) - 1,
                json.loads(Path(p3).read_text()),
                int(k3) - 1,
            ),
            indent=2,
        )
    )
