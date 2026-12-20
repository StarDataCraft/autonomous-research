"""Private triage. No spatial information in the printed summary."""

from pathlib import Path
import sys, json, numpy as np
from forward import read, controls, verify_maps
from triage import reports, duplicates
from forward import time


def check(root, feed):
    windows = 0
    output = []
    for f in sorted(root.glob("*.jpg.json")):
        d = json.loads(f.read_text())
        if not d["verified"]:
            continue
        windows += 1
        rows = [r for r in d["verified"] if sum(r["support"]) == 3]
        if not rows:
            continue
        paths = [root / "c3" / p for p in d["inputs"]]
        frames = read(paths)
        maps = verify_maps(frames[5:], np.median(frames[:5], axis=0).astype("f"))
        for row in rows:
            c = controls(maps, np.asarray(row["future"]))
            ref = dict(camera="c3", times=[time(p).isoformat() for p in paths])
            matches = duplicates(ref, row["xy"] + row["future"], feed) if feed else None
            later = sorted(
                p for p in (root / "c3").glob("*jpg") if time(p) > time(paths[-1])
            )[:4]
            continuation = None
            if c and c["review"] and len(later) == 4:
                dt = lambda p: (time(p) - time(paths[0])).total_seconds() / 3600
                v, b = np.polyfit(list(map(dt, paths[:5])), row["xy"], 1)
                future = b + np.outer(list(map(dt, later)), v)
                extra = controls(
                    verify_maps(read(later), np.median(frames[:5], axis=0).astype("f")),
                    future,
                )
                continuation = bool(extra and extra["review"])
            output.append(
                dict(
                    continuation=continuation,
                    rank=c["rank"] if c else None,
                    passed=bool(c and c["review"]),
                    matches=len(matches) if matches is not None else None,
                )
            )
    return dict(windows=windows, checks=output)


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1]), reports(Path(sys.argv[2]).read_text()))))
