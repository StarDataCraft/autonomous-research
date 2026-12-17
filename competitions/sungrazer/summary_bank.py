"""Aggregate frozen predictions. Each channel receives its own candidate budget."""

import json
from pathlib import Path


def load(name):
    path = Path(__file__).with_name("bank_evidence") / (name + ".jsonl")
    return {r["key"]: r for r in map(json.loads, path.read_text().splitlines())}


if __name__ == "__main__":
    a, b, c = load("inner"), load("outer"), load("reset")
    assert a.keys() == b.keys()
    assert all(a[k]["hashes"] == b[k]["hashes"] for k in a)
    pos = sorted(k for k in a if "hits" in a[k])
    neg = sorted(set(a) - set(pos))
    assert set(pos) == set(c)
    print(
        "objects, controls, unique images:",
        len(pos),
        len(neg),
        len({h for r in a.values() for h in r["hashes"].values()}),
    )
    print("ID  N  fixed  rerank  inner  outer  either  reset3")
    totals = []
    for k in pos:
        x, y = a[k]["hits"], b[k]["hits"]
        either = sum(i or j for i, j in zip(x["bank"], y["bank"], strict=True))
        vals = [
            len(x["bank"]),
            sum(x["first"]),
            sum(x["rerank"]),
            sum(x["bank"]),
            sum(y["bank"]),
            either,
            int("111" in "".join(map(str, c[k]["hits"]["bank"]))),
        ]
        totals.append(vals)
        print(k, *vals)
    print("sum", *map(sum, zip(*totals)))
    for gate in ["strict", "review"]:
        for channels in ([a], [a, b]):
            print(
                gate,
                len(channels),
                [k for k in pos if any(t[k]["matched"][gate] for t in channels)],
                [k for k in neg if any(t[k]["flags"][gate] for t in channels)],
            )
