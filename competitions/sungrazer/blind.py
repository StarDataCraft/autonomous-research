from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys, json, hashlib
import numpy as np
from datetime import datetime
from fetch import NASA, NRL, get
from follow_trust import Exposure
from fine import detect, time
from audit import reference

IDS = [
    1907,
    1908,
    1909,
    1910,
    1911,
    1912,
    1913,
    1914,
    1916,
    1917,
    1918,
    1920,
    1922,
    1930,
]


def load(s):
    d, hm = s.split("T")
    day = d.replace("-", "")
    name = day + "_" + hm.replace(":", "") + "_c3_1024.jpg"
    for i in range(3):
        try:
            return Exposure(f"{NASA}{day[:4]}/c3/{day}/{name}")
        except OSError:
            if i == 2:
                raise


def predict(root, n):
    cat = root / str(n)
    get(f"{NRL}comet_txts/soho{n}_xy.txt", cat)
    stamps = sorted(
        {
            line.split()[0] + "T" + line.split()[1][:5]
            for line in cat.read_text().splitlines()
            if " C3 " in line
        }
    )[:12]
    if len(stamps) < 12:
        return "short"
    with ThreadPoolExecutor(4) as pool:
        paths = list(pool.map(load, stamps))
    data = dict(
        stamps=stamps,
        hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],
        pred=detect(paths),
    )
    (root / f"{n}.json").write_text(json.dumps(data))
    return "saved"


def grade(root, n):
    row = json.loads((root / f"{n}.json").read_text())
    cat = reference(root / str(n), "C3")
    truth = np.array([cat[s] for s in row["stamps"]])
    dates = list(map(datetime.fromisoformat, row["stamps"]))
    t = np.array([(d - dates[0]).total_seconds() / 3600 for d in dates])
    for key, tracks in row["pred"].items():
        a = np.array(tracks)
        xy = a[:, None, :2] + (t - t.mean())[None, :, None] * a[:, None, 2:]
        err = np.median(np.linalg.norm(xy - truth, axis=2), axis=1)
        row[key] = next((i + 1 for i, e in enumerate(err) if e <= 5), None)
    return row


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(exist_ok=True)
    for n in IDS:
        if (root / f"{n}.json").exists():
            continue
        try:
            print(n, predict(root, n), flush=True)
        except OSError as e:
            print(n, e, flush=True)
