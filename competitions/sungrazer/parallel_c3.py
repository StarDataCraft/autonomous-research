"""Offline two-channel C3 replay, no catalog required. Output for private review."""

import json
from pathlib import Path
import sys
from bank import predict_bank
from outer import outer
from seeds import predict, time


def search(paths):
    if not 18 <= len(paths) <= 28:
        raise ValueError("Supply 18–28 C3 frames")
    stamps = [time(p) for p in paths]
    if any(a >= b for a, b in zip(stamps, stamps[1:])):
        raise ValueError("Times must increase strictly")
    batches = {i: predict(paths[i:]) for i in range(0, len(paths) - 12, 6)}
    result = {"frames": [p.name for p in paths]}
    for name, starts in (("inner", batches), ("outer", {0: outer(paths)})):
        if not starts[0]:
            result[name] = {"status": "no initial candidates"}
            continue
        flags, rows = predict_bank(paths, starts)
        result[name] = dict(
            flags=flags,
            frames=[
                {
                    "file": p.name,
                    "tracks": [
                        dict(
                            batch=s,
                            rank=i,
                            score=round(score, 4),
                            xy=xy.round(3).tolist(),
                        )
                        for score, (s, i), xy in row
                    ],
                }
                for p, row in zip(paths[12:], rows, strict=True)
            ],
        )
    return result


if __name__ == "__main__":
    print(json.dumps(search(sorted(Path(sys.argv[1]).glob("*_c3_1024.jpg")))))
