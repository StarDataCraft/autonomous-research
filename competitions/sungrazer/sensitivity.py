"""Diagnostic only. Check photometric support after ranking is frozen."""

import json, sys
from pathlib import Path
from datetime import datetime
from faint import detect
from point import track
from triage import response, timing


def run(root):
    for row in map(
        json.loads, Path(__file__).with_name("external.jsonl").read_text().splitlines()
    ):
        if "excluded" in row:
            continue
        names = [
            datetime.fromisoformat(t).strftime("%Y%m%d_%H%M_c3_1024.jpg")
            for t in row["times"]
        ]
        paths = [root / "c3" / n for n in names]
        out = detect(paths) if row["method"] == "faint" else track(paths, "c3", True)
        xy = out[0][1]
        s = response(root, dict(camera="c3", inputs=names), xy)
        print(
            json.dumps(
                dict(
                    target=row["target"],
                    method=row["method"],
                    future_error=row["future"][0],
                    diagnostic=timing(s) if s is not None else None,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
