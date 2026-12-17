"""Aggregate frozen run windows without publishing private sky coordinates."""

import sys, json, hashlib
from pathlib import Path
from forward import windows
from point import sweep
from inspect_tracks import stack


def summary(root, dest, cam, long=False):
    paths = sorted((root / cam).glob(f"*_{cam}_1024.jpg"))
    batches = list(sweep(paths) if long else windows(paths))
    checks = []
    used = set()
    for batch in batches:
        record = json.loads((dest / (batch[-1].stem + ".json")).read_text())
        if list(record["inputs"]) != [p.name for p in batch]:
            raise ValueError("stale window")
        used.update(batch)
        flags = []
        for i, c in enumerate(record["checks"]):
            if c and c["review"]:
                s = stack(root, record, record["tracks"][i])
                flags.append({"rank": i + 1, "hits": c["hits"], "stack": s})
        checks.append(
            dict(end=record["times"][-1], tracks=len(record["tracks"]), flags=flags)
        )
    return dict(
        camera=cam,
        window=28 if long else 12,
        used=len(used),
        hypotheses=sum(c["tracks"] for c in checks),
        flagged=sum(len(c["flags"]) for c in checks),
        windows=checks,
    )


def aggregate(root, short, long, refined):
    paths = sorted(root.glob("c?/*1024.jpg"))
    return dict(
        inputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        methods=["C2 8+4", "C3 8+4", "C3 24+4", "C3 24+4 refined"],
        runs=[
            summary(root, short, "c2"),
            summary(root, short, "c3"),
            summary(root, long, "c3", True),
            summary(root, refined, "c3", True),
        ],
    )


if __name__ == "__main__":
    print(json.dumps(aggregate(*map(Path, sys.argv[1:])), indent=2))
