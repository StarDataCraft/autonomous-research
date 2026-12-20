"""Resume private C2 and C3 forecasts. No publication or automatic claims."""

import hashlib, json, re, sys
from datetime import timedelta, datetime, timezone
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from fetch import NASA
from follow_trust import Exposure
from stack_follow import evidence, time


def anchors(root, c2, c3):
    r = next(row for row in json.loads(c2.read_text()) if row["hits"] >= 3)
    last = time(Path(r["files"][-1]))
    times = [(time(Path(n)) - last).total_seconds() / 3600 for n in r["files"]]
    v, p = np.polyfit(times[-8:], r["xy"][-8:], 1)
    result = {"c2": (last, p, v)}
    hashes = json.loads(Path("field_audit.json").read_text())["inputs"]
    paths = [root / "c3" / n for n in sorted(hashes) if "_c3_" in n][-24:]
    for f in paths:
        if hashlib.sha256(f.read_bytes()).hexdigest() != hashes[f.name]:
            raise ValueError(f.name)
    last = time(paths[-1])
    t = np.array([(time(f) - last).total_seconds() / 3600 for f in paths])
    for row in json.loads(c3.read_text()):
        v = np.array(row["velocity"])
        p = row["xy"] - t[:12].mean() * v
        good = evidence(paths[12:], p + np.outer(t[12:], v))
        if sum(good[:4]) >= 3 and sum(good[4:]) >= 6:
            if "c3" in result:
                raise ValueError("ambiguous C3")
            result["c3"] = (last, p, v)
    if "c3" not in result:
        raise ValueError("missing C3")
    return result


def listing(cam, last):
    names = []
    for day in sorted({last.date(), (last + timedelta(hours=6)).date()}):
        if day > datetime.now(timezone.utc).date():
            continue
        date = day.strftime("%Y%m%d")
        base = f"{NASA}{date[:4]}/{cam}/{date}/"
        with urlopen(base, timeout=25) as f:
            html = f.read().decode()
        allnames = sorted(set(re.findall(date + r"_\d{4}_" + cam + "_1024.jpg", html)))
        if not allnames:
            raise ValueError("empty index")
        for n in allnames:
            h = (time(Path(n)) - last).total_seconds() / 3600
            if 0 < h <= 6:
                names.append((n, h, base + n))
    return names[:10]


def update(cam, anchor, cache):
    last, p, v = anchor
    names = listing(cam, last)
    for n, h, url in names:
        if n in cache:
            continue
        f = Exposure(url)
        xy = p + h * v
        cache[n] = dict(
            sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
            hit=evidence([f], [xy])[0],
            xy=xy.tolist(),
        )
    return dict(new_window=len(names), hits=sum(cache[n]["hit"] for n, h, url in names))


if __name__ == "__main__":
    root, c2, c3, dest = map(Path, sys.argv[1:])
    state = json.loads(dest.read_text()) if dest.exists() else {}
    for cam, anchor in anchors(root, c2, c3).items():
        try:
            print(cam, update(cam, anchor, state.setdefault(cam, {})))
        except (ValueError, OSError) as exc:
            print(cam, "unavailable", exc)
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(state))
        tmp.replace(dest)
