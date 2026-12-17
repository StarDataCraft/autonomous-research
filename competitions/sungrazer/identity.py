"""Local C3 to C2 association, keeping unpublished coordinates private."""

from pathlib import Path
import sys, json
import numpy as np
from bridge import center
from dual import link, parse
from starfield import time, residual
from datetime import datetime
from trust import alerts


def table(names, xy):
    t = [(time(Path(p)) - datetime(2000, 1, 1)).total_seconds() / 3600 for p in names]
    return np.column_stack([t, xy])


def validate(root):
    model = json.loads(Path("dual.json").read_text())
    pool = {k: parse(root / k) for k in model["held"]}
    hits = wrong = total = 0
    for k, (a, b) in pool.items():
        hits += int(link(a, b, model["params"])["compatible"])
        for j, (c, _) in pool.items():
            if j == k:
                continue
            shifted = c.copy()
            shifted[:, 0] += a[0, 0] - c[0, 0]
            wrong += int(link(shifted, b, model["params"])["compatible"])
            total += 1
    return [hits, len(pool), wrong, total]


def assess(root, records, groups, field):
    s = json.loads(Path("dual.json").read_text())["params"][0]
    c2, c3 = [center(sorted((root / c).glob("*.jpg")), c) for c in ("c2", "c3")]
    offset = c3 - s * (c2 - 512)
    out = []
    for r in records:
        if r["hits"] < 3:
            continue
        a = table(r["files"], r["xy"])
        pairs = []
        for data in groups:
            for tr in data["tracks"]:
                start = tr["start"] + 12
                names = list(data["files"])[start : start + len(tr["xy"])]
                b = table(names, tr["xy"])
                b = b[b[:, 0] <= a[0, 0]]
                if len(b) < 5 or a[0, 0] - b[-1, 0] > 3:
                    continue
                d = link(a, b, [s, *offset, *offset], 0)
                d["support"] = sum(tr["good"][: len(b)])
                d["field_delta"] = round(
                    residual(
                        list(map(Path, names[: len(b)])), b[:, 1:], field["velocity"]
                    ),
                    3,
                )
                pairs.append(d)
        out.append(
            dict(
                compared=len(pairs),
                compatible=sum(p["compatible"] for p in pairs),
                supported=sum(
                    p["compatible"] and p["support"] >= 4 and p["field_delta"] > 1
                    for p in pairs
                ),
                nearest=min((p["position_px"] for p in pairs), default=None),
            )
        )
    return out


if __name__ == "__main__":
    root, archive, records, field, *groups = map(Path, sys.argv[1:])
    load = lambda p: json.loads(p.read_text())
    results = assess(root, load(records), list(map(load, groups)), load(field))
    print(
        json.dumps(
            dict(
                validation=validate(archive),
                links=results,
                drift=[
                    round(
                        residual(
                            list(
                                map(
                                    Path,
                                    list(d["files"])[
                                        12 + t["start"] : 12 + t["start"] + 10
                                    ],
                                )
                            ),
                            np.array(t["xy"][:10]),
                            load(field)["velocity"],
                        ),
                        3,
                    )
                    for d in [load(groups[0])]
                    for t in d["tracks"]
                    if any(
                        e["id"] == (t["start"], t["zone"], t["rank"])
                        and e["status"] == "drift"
                        for e in alerts(d)
                    )
                ],
            )
        )
    )
