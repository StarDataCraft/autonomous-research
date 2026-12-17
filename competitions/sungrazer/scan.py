"""Scan a private window of LASCO C2 1024px JPEGs. Does not post reports."""

import argparse
import json
import hashlib
from pathlib import Path
from datetime import datetime
from PIL import Image
import numpy as np
from evaluate import detect


def scan(folder, prior, controls):
    paths = sorted(folder.glob("????????_????_c2_1024.jpg"))
    if not 7 <= len(paths) <= 24:
        raise ValueError("Use 7–24 C2 frames per window")
    times = [datetime.strptime(p.name[:13], "%Y%m%d_%H%M") for p in paths]
    if any((b - a).total_seconds() > 3600 for a, b in zip(times, times[1:])):
        raise ValueError("Split gaps longer than one hour")
    frames = np.stack([np.array(Image.open(p).convert("L")) for p in paths])
    if frames.shape[1:] != (1024, 1024):
        raise ValueError("Expected 1024x1024 JPEGs")
    result = detect(frames, times, "c2", prior, controls)
    result["inputs"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
    }
    result["times"] = [t.isoformat() for t in times]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--prior", default="prior")
    parser.add_argument("--controls", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(scan(args.folder, args.prior, args.controls), allow_nan=False))
