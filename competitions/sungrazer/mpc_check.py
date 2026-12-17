"""Test the bright companion hypothesis against MPC SOHO astrometry."""

from datetime import datetime, timedelta
import json, sys
from pathlib import Path
import numpy as np
from audit import reference
from fetch import get
from point import track


def astrometry(text, designation):
    result = {}
    for line in text.splitlines():
        cols = line.split()
        if (
            len(cols) < 11
            or cols[:2] != [designation, "3S2010"]
            or not cols[-1].endswith("249")
        ):
            continue
        day, h, m, s, d, dm, ds = map(float, cols[3:10])
        dt = datetime(2010, int(cols[2]), 1) + timedelta(days=day - 1)
        key = (dt + timedelta(seconds=30)).strftime("%Y-%m-%dT%H:%M")
        ra, dec = np.radians(
            [15 * (h + m / 60 + s / 3600), np.sign(d) * (abs(d) + dm / 60 + ds / 3600)]
        )
        result[key] = np.array(
            [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
        )
    return result


def compare(root, dates, bright):
    records = []
    for issue, designation in [("R75", "CK10B030"), ("R77", "CK10B060")]:
        path = root / issue
        get(f"https://www.minorplanetcenter.net/mpec/K10/K10{issue}.html", path)
        records.append(astrometry(path.read_text(errors="replace"), designation))
    labels = reference(root / "1793", "C3")
    rows = []
    for date, pos in zip(dates, bright, strict=True):
        if any(date not in r for r in records):
            continue
        a, b = [r[date] for r in records]
        sep = 3600 * np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b))
        px = np.linalg.norm(np.asarray(pos) - labels[date])
        rows.append(
            dict(
                utc=date,
                mpc_arcsec=round(float(sep), 2),
                image_px=round(float(px), 3),
                abs_difference_px=round(float(abs(sep / 56 - px)), 3),
            )
        )
    if not rows:
        raise ValueError("No common observation times")
    return dict(
        shared=len(rows),
        scale_arcsec_px=56,
        median_abs_difference_px=float(
            np.median([r["abs_difference_px"] for r in rows])
        ),
        rows=rows,
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    dates = sorted(reference(root / "1793", "C3"))
    paths = [
        root / "c3" / datetime.fromisoformat(d).strftime("%Y%m%d_%H%M_c3_1024.jpg")
        for d in dates
    ]
    print(json.dumps(compare(root, dates, track(paths, "c3", True)[0][1]), indent=2))
