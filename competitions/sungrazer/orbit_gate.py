"""Conservative C3 motion flags for private review, not orbital elements."""

from pathlib import Path
import json, sys
import numpy as np
from forward import time, read, verify_maps, controls
from stack_follow import evidence
from triage import duplicates, reports
from starfield import estimate

MU = 1.3271244e11
KM = 40500.0


def ceiling(radius):
    # Parabolic speed at projected distance. Allow 15% scale/projection uncertainty
    # plus 32 km/s observer motion. Valid only for near-Sun C3 objects.
    return (1.15 * np.sqrt(2 * MU / (max(radius, 1) * KM)) + 32) * 3600 / KM


def flags(t, xy, center, drift):
    v, p = np.polyfit(t, xy, 1)
    radius = np.linalg.norm(xy - center, axis=1).min()
    speed = float(np.linalg.norm(v))
    limit = float(ceiling(radius))
    err = np.max(np.linalg.norm(xy - (p + np.outer(t, v)), axis=1))
    delta = float(np.linalg.norm(v - drift))
    return dict(
        speed=round(speed, 2),
        limit=round(limit, 2),
        fast=bool(speed > limit),
        co_moving=delta < 1,
        curved=bool(err > 3),
        drift_difference=round(delta, 2),
    )


def assess(root, items, feed):
    from bridge import center

    paths = sorted((root / "c3").glob("*jpg"))
    origin = center(paths, "c3")
    drift = estimate(paths)["velocity"]
    result = []
    for item in items:
        seed = [root / "c3" / n for n in item["inputs"]]
        xy = np.array(item["track"]["xy"])
        hours = lambda paths: np.array(
            [(time(f) - time(seed[0])).total_seconds() / 3600 for f in paths]
        )
        t = hours(seed[:5])
        v, p = np.polyfit(t, xy, 1)
        future = [
            f for f in paths if 0 < (time(f) - time(seed[-1])).total_seconds() <= 21600
        ][:4]
        if any(
            (time(b) - time(a)).total_seconds() > 3600
            for a, b in zip([seed[-1]] + future, future)
        ):
            future = []
        pred = p + np.outer(hours(future), v)
        hits = evidence(future, pred)
        test = None
        if len(future) == 4:
            bg = np.median(read(seed[:5]), axis=0).astype("f")
            test = controls(verify_maps(read(future), bg), pred)
        ref = dict(camera="c3", times=[time(f).isoformat() for f in seed + future])
        matched = (
            duplicates(ref, np.vstack((xy, item["track"]["future"], pred)), feed)
            if feed
            else None
        )
        result.append(
            dict(
                initial_rank=item["rank"],
                motion=flags(t, xy, origin, drift),
                hits=hits,
                control=test,
                report_matches=len(matched) if matched is not None else None,
            )
        )
    return result


if __name__ == "__main__":
    root, items, page = map(Path, sys.argv[1:])
    feed = reports(page.read_text())
    print(
        json.dumps(
            dict(
                feed_size=len(feed),
                candidates=assess(root, json.loads(items.read_text()), feed),
            ),
            indent=2,
        )
    )


def chord(t, xy, origin, tolerance=2.0):
    """Upper bound for chord error under projected solar gravity, in pixels."""
    t = np.asarray(t) - t[0]
    xy = np.asarray(xy)
    if len(t) < 3 or np.any(np.diff(t) <= 0):
        raise ValueError("need ordered times")
    u = t[:, None] / t[-1]
    error = np.linalg.norm(xy - ((1 - u) * xy[0] + u * xy[-1]), axis=1)
    # Conservative minimum radius: allow extra travel between samples.
    radius = max(50, np.min(np.linalg.norm(xy - origin, axis=1)) - 25)
    accel = 1.5 * MU * 3600**2 / (radius**2 * KM**3)
    allowance = 2 * tolerance + accel * t * (t[-1] - t) / 2
    return round(float(np.max(error - allowance)), 3)
