"""Compare co-moving central brightness to nearby parallel trajectories."""

from pathlib import Path
import json, sys
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def stack(root, record, xy):
    patches = []
    for name, (x, y) in zip(record["inputs"], xy, strict=True):
        x, y = round(x), round(y)
        if not 22 <= min(x, y) or max(x, y) > 1001:
            return None
        with Image.open(root / record["camera"] / name) as im:
            a = np.array(im.crop((x - 22, y - 22, x + 23, y + 23)).convert("L"), float)
        signal = gaussian_filter(a, 0.9) - gaussian_filter(a, 2.5)
        scale = max(0.2, 1.4826 * np.median(abs(signal - np.median(signal))))
        patches.append(np.clip(signal / scale, -4, 6)[5:-5, 5:-5])
    avg = np.mean(patches, 0)
    dy, dx = np.indices(avg.shape) - 17
    radius = np.hypot(dx, dy)
    center = avg[radius <= 2].max()
    ring = avg[(radius >= 5) & (radius <= 15)]
    return dict(
        center=round(float(center), 3),
        higher=int((ring >= center).sum()),
        ring=len(ring),
        peak_distance=round(float(radius.ravel()[avg.argmax()]), 2),
    )


def flagged(folder):
    for f in sorted(folder.glob("*.json")):
        d = json.loads(f.read_text())
        for i, c in enumerate(d["checks"]):
            if c and c["review"]:
                yield d, i


if __name__ == "__main__":
    for folder in sys.argv[2:]:
        for d, i in flagged(Path(folder)):
            print(
                d["times"][0],
                d["camera"],
                i + 1,
                stack(Path(sys.argv[1]), d, d["tracks"][i]),
            )
