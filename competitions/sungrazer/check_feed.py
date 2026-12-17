from triage import reports, duplicates
from forward import time
from pathlib import Path
import json, sys


def check(candidates, raw):
    feed = reports(raw)
    if not feed:
        raise ValueError("No parseable reports")
    return [
        duplicates(
            dict(camera="c2", times=[time(Path(p)).isoformat() for p in r["files"]]),
            r["xy"],
            feed,
        )
        for r in candidates
        if r["hits"] >= 3
    ]


if __name__ == "__main__":
    raw = Path(sys.argv[2]).read_text()
    print(
        len(reports(raw)),
        [r[0] for r in reports(raw)[:2]],
        check(json.loads(Path(sys.argv[1]).read_text()), raw),
    )
