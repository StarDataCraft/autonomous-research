"""Local review triage. Never submits a claim or infers discovery from absence."""

from pathlib import Path
import html, re, json, sys
from datetime import datetime
from urllib.request import urlopen
import numpy as np
from point import contrast
from PIL import Image
from scipy.ndimage import maximum_filter

FEED = "https://sungrazer.nrl.navy.mil/plain-text-reports"


def reports(raw):
    found = []
    for block in raw.split("plain-text-report views-row")[1:]:
        text = " ".join(html.unescape(re.sub("<[^>]*>", " ", block)).split())
        match = re.search(
            r"(report_\w+_\d{14})\b.*?(\d{4}-\d\d-\d\d) (.*?)\b(C[23]) ((?:\d\d:?\d\d \d{1,4} \d{1,4} ?)+)",
            text,
        )
        if not match:
            continue
        key, date, kind, cam, data = match.groups()
        xy = {}
        for hh, mm, x, y in re.findall(r"(\d\d):?(\d\d) (\d+) (\d+)", data):
            xy[date + "T" + hh + ":" + mm] = [int(x), int(y)]
        found.append((key, cam.lower(), kind, xy))
    return found


def duplicates(record, track, feed):
    matches = []
    for key, cam, kind, xy in feed:
        if record["camera"] != cam:
            continue
        dist = [
            np.linalg.norm(p - xy[t[:16]])
            for t, p in zip(record["times"], np.asarray(track))
            if t[:16] in xy
        ]
        close = sum(float(d) <= 5 for d in dist)
        if close:
            matches.append(
                dict(
                    report=key,
                    kind=kind,
                    shared=len(dist),
                    close=close,
                    median_px=round(float(np.median(dist)), 3),
                )
            )
    return matches


def response(folder, record, xy):
    # Sample every predicted location in every exposure, not just the diagonal.
    x, y = np.rint(xy).astype(int).T
    if x.min() < 12 or y.min() < 12 or x.max() > 1011 or y.max() > 1011:
        return None
    left, top = x.min() - 12, y.min() - 12
    scores = []
    for name in record["inputs"]:
        if Path(name).name != name:
            raise ValueError(name)
        with Image.open(folder / record["camera"] / name) as im:
            cut = np.array(
                im.crop((left, top, x.max() + 13, y.max() + 13)).convert("L")
            )
        z = contrast(cut)
        scores.append(maximum_filter(z, 3)[y - top, x - left])
    return np.clip(np.array(scores), -2, 5)


def timing(scores):
    # Fixed-position temporal background. This diagnostic uses all frames.
    signal = scores - np.median(scores, axis=0)
    diagonal = np.diag(signal)
    idx = np.arange(len(scores))
    rng = np.random.default_rng(33)
    scrambled = np.argsort(rng.random((999, len(scores))), axis=1)
    better = int((signal[scrambled, idx].mean(axis=1) >= diagonal.mean()).sum())
    return dict(
        mean_excess=round(float(diagonal.mean()), 3),
        future_excess=round(float(diagonal[-4:].mean()), 3),
        future_hits=int((diagonal[-4:] > 1).sum()),
        shuffled_ge=better,
    )


def inspect(folder, results, feed):
    for file in sorted(results.glob("*.json")):
        record = json.loads(file.read_text())
        for k, c in enumerate(record["checks"]):
            if not c or not c["review"]:
                continue
            xy = np.array(record["tracks"][k])
            scores = response(folder, record, xy)
            if scores is None:
                continue
            test = timing(scores)
            matches = duplicates(record, xy, feed)
            yield dict(
                window=file.stem,
                rank=k + 1,
                **test,
                overlap=matches,
                review=not matches
                and test["future_hits"] >= 3
                and test["shuffled_ge"] < 10
            )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    feed = reports(urlopen(FEED, timeout=30).read().decode())
    if not feed:
        raise ValueError("Cannot verify latest report format")
    for directory in sys.argv[2:]:
        for r in inspect(folder, Path(directory), feed):
            print(json.dumps(r), flush=True)
