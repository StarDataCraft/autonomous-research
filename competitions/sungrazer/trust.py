"""Select one prediction per exposure. Scores are relative, not probabilities."""

import json, sys
from pathlib import Path
from math import log


def transverse(xy):
    dx, dy = [b - a for a, b in zip(xy[0], xy[-1])]
    return abs(dy) >= 0.30 * abs(dx) and abs(dy) >= 2


def score(r, age):
    history = r["good"][max(0, age - 6) : age]
    prior = max(0, min(1, (r["seed"] - 1) / 1.6))
    value = (sum(history) + 2 * prior) / (len(history) + 2) - 0.035 * log(r["rank"])
    if age >= 6:
        value += 0.085 * max(-1, min(2, sum(r["excess"]) / 6))
    if age >= 5 and not transverse(r["xy"][:age]):
        value -= 0.55
    return value


def select(data):
    previous = None
    result = []
    for k in range(len(data["files"]) - 12):
        choices = []
        for r in data["tracks"]:
            age = k - r["start"]
            if not 0 <= age < len(r["xy"]):
                continue
            key = (r["start"], r["zone"], r["rank"])
            value = score(r, age)
            if key == previous:
                value += 0.10
            choices.append((value, key, r["xy"][age]))
        if not choices:
            previous = None
            result.append(None)
            continue
        value, previous, xy = max(choices)
        result.append(dict(id=previous, xy=xy, score=round(value, 4)))
    return result


def alerts(data):
    events = []
    for r in data["tracks"]:
        g, e = r["good"], r["excess"]
        if (
            len(g) < 6
            or sum(g[:4]) < 3
            or not all(g[4:6])
            or sum(x > 1 for x in e) < 4
            or sum(e) / 6 < 1.2
        ):
            continue
        status = (
            "pending"
            if len(g) < 10
            else ("confirmed" if sum(g[6:10]) >= 3 else "rejected")
        )
        if status == "confirmed" and not transverse(r["xy"][:10]):
            status = "drift"
        events.append(
            dict(
                id=(r["start"], r["zone"], r["rank"]),
                frame=r["start"] + 18,
                status=status,
                decision=r["start"] + 22 if status != "pending" else None,
            )
        )
    return events


def transitions(data, rows):
    """Post-exposure support state, separate from catalog identity."""
    tracks = {(r["start"], r["zone"], r["rank"]): r for r in data["tracks"]}
    state = "search"
    history = []
    changes = []
    for k, row in enumerate(rows):
        hit = False
        if row:
            key = tuple(row["id"])
            hit = bool(tracks[key]["good"][k - key[0]])
        history.append(hit)
        if len(history) < 3:
            continue
        if state == "locked" and not any(history[-3:]):
            state = "lost"
        elif state != "locked" and all(history[-3:]):
            state = "locked"
        else:
            continue
        changes.append([k + 13, state])
    return changes


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text())
    rows = select(data)
    print(
        json.dumps(
            dict(predictions=rows, alerts=alerts(data), support=transitions(data, rows))
        )
    )
