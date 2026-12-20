"""Freeze passing eight-frame paths locally for the next four exposures."""

from first_seen import save, Path, json
from forward import controls, verify_maps, read, time
import sys, numpy as np


def freeze(root, out):
    out.mkdir(parents=True, exist_ok=True)
    all_files = sorted((root / "c3").glob("*jpg"))
    for f in sorted(root.glob("*.jpg.json")):
        d = json.loads(f.read_text())
        rows = [r for r in d["verified"] if sum(r["support"]) == 3]
        if not rows:
            continue
        paths = [root / "c3" / n for n in d["inputs"]]
        dest = out / (paths[-1].stem + ".json")
        if dest.exists() or sum(time(p) > time(paths[-1]) for p in all_files) >= 4:
            continue
        frames = read(paths)
        maps = verify_maps(frames[5:], np.median(frames[:5], axis=0).astype("f"))
        kept = []
        for row in rows:
            c = controls(maps, np.asarray(row["future"]))
            if c and c["review"]:
                kept.append(dict(inputs=d["inputs"], track=row, rank=c["rank"]))
        if kept:
            save(dest, kept)
    return sorted(out.glob("*.json"))


if __name__ == "__main__":
    print(len(freeze(*map(Path, sys.argv[1:]))))
