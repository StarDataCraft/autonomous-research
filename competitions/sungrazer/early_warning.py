"""Separate eight-frame search and four-frame forward validation."""

import json, sys, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from annulus import predict_pair, load, time, np


def freeze(files):
    t = np.array([(time(f) - time(files[0])).total_seconds() / 3600 for f in files])
    if len(t) != 12 or np.any(np.diff(t) <= 0):
        raise ValueError("Need twelve sequential frames")
    result = predict_pair(files[:8])
    for name, tracks in result.items():
        projected = []
        for track in tracks:
            v, p = np.polyfit(t[:8], track, 1)
            projected.append((p + np.outer(t[8:], v)).round(4).tolist())
        result[name] = dict(tracks=tracks, forecast=projected)
    result["lead_minutes"] = round((t[-1] - t[7]) * 60)
    return result


def run(f, out):
    dest = out / f.name
    if dest.exists():
        return
    r = json.loads(f.read_text())
    with ThreadPoolExecutor(3) as pool:
        files = list(pool.map(load, r["stamps"]))
    if [hashlib.sha256(p.read_bytes()).hexdigest() for p in files] != r["hashes"]:
        raise ValueError(f)
    result = freeze(files)
    dest.write_text(json.dumps(result))
    print(f.stem, "ready", flush=True)


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:])
    out.mkdir(exist_ok=True)
    for f in sorted(root.glob("*.json")):
        try:
            run(f, out)
        except OSError as e:
            print(f.stem, e)
