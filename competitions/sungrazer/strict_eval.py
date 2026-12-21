"""Audit the exact five-frame production proposals against catalog positions."""
import json
import sys
from pathlib import Path

import numpy as np
from audit import reference
from replay_inputs import inputs
from sentinel import screen
from stellar import classify


if __name__ == '__main__':
    roots = list(map(Path,sys.argv[1:]))
    for line in Path('continuity.jsonl').read_text().splitlines():
        row = json.loads(line)
        key = row['id']
        root = next(d for d in roots if (d/key).exists())
        paths = [root/name for name in list(inputs(row))[1:]]
        ref = reference(root/key,'C3')
        truth = np.array([ref[s] for s in row['stamps']])
        flags = []

        def collect(method, files, xy):
            error = np.linalg.norm(xy-truth,axis=1)
            matched = max(np.median(error[:8]),np.median(error[8:])) <= 5
            flags.append([method, bool(matched), classify(files,xy)])

        screen(paths, [], collect)
        print(json.dumps(dict(id=key,flags=flags)),flush=True)
