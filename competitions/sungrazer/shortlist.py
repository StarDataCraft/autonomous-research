"""Offline-first triage of local windows. Does not register, claim or post."""

from datetime import datetime
from pathlib import Path
from urllib.request import urlopen
from itertools import product
import sys, json
from bridge import bridge
from triage import FEED, inspect, reports
from follow import follow


def shortlist(root, folders, feed):
    if not feed:
        raise ValueError("Report lookup unavailable")
    pool = {"c2": [], "c3": []}
    for folder in folders:
        for r in inspect(root, folder, feed):
            if r["future_hits"] < 3 or r["shuffled_ge"] >= 10:
                continue
            d = json.loads((folder / (r["window"] + ".json")).read_text())
            k = r["rank"] - 1
            r["source"] = folder.name
            r["links"] = []
            r["follow"] = follow(root, d, k)
            pool[d["camera"]].append((r, d, k))
    for (r, a, i), (s, b, j) in product(pool["c2"], pool["c3"]):
        delta = datetime.fromisoformat(a["times"][0]) - datetime.fromisoformat(
            b["times"][-1]
        )
        if not 0 < delta.total_seconds() <= 10800:
            continue
        try:
            check = bridge(root, a, i, b, j)
        except ValueError as e:
            for item in (r, s):
                item.setdefault("incomplete", []).append(str(e))
            continue
        if all(check[key]["compatible"] for key in ["historical", "overlay"]):
            for here, other in [(r, s), (s, r)]:
                here["links"].append(
                    dict(
                        window=other["window"],
                        source=other["source"],
                        rank=other["rank"],
                        known_overlap=bool(other["overlap"]),
                        check=check,
                    )
                )
    for group in pool.values():
        for r, _, _ in group:
            if r["overlap"]:
                status = "report overlap"
            elif any(link["known_overlap"] for link in r["links"]):
                status = "possible duplicate"
            elif r.get("incomplete"):
                status = "incomplete calibration"
            elif r["follow"]["status"] != "tested":
                status = "incomplete follow-up"
            elif r["follow"]["future_hits"] < 3 or r["follow"]["shuffled_ge"] >= 10:
                status = "weak follow-up"
            else:
                status = "manual check"
            r.pop("review")
            yield dict(status=status, **r)


if __name__ == "__main__":
    feed = reports(urlopen(FEED, timeout=30).read().decode())
    for r in shortlist(Path(sys.argv[1]), list(map(Path, sys.argv[2:])), feed):
        print(json.dumps(r), flush=True)
