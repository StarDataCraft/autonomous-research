"""Summarize the saved audit without downloading imagery."""

from collections import Counter
import json
from pathlib import Path


def locked(hits):
    return "111" in "".join(map(str, hits))


if __name__ == "__main__":
    data = json.loads(Path(__file__).with_name("trust_results.json").read_text())
    for prefix in ["15", "17", "18", "19", "1", "201003", "201004", "recent"]:
        rows = [r for k, r in data.items() if k.startswith(prefix)]
        print(
            prefix,
            len(rows),
            len({h for r in rows for h in r["files"].values()}),
            Counter(e["status"] for r in rows for e in r["events"]),
        )
        if not prefix.startswith("1"):
            continue
        reset = [r for r in rows if "reset_hits" in r]
        prior = [r for r in reset if locked(r["hits"][:6])]
        eligible = [
            r
            for r in rows
            if any(e["match"] and e["status"] != "pending" for e in r["events"])
        ]
        print(
            "baseline",
            sum(sum(r["baseline"]) for r in rows),
            "hits",
            sum(sum(r["hits"]) for r in rows),
            sum(len(r["hits"]) for r in rows),
            "reset",
            sum(locked(r["reset_hits"]) for r in reset),
            len(reset),
            "prior",
            sum(locked(r["reset_hits"]) for r in prior),
            len(prior),
            "retained",
            sum(any(e["retained"] for e in r["events"]) for r in eligible),
            len(eligible),
        )
