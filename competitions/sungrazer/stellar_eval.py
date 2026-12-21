"""Replay catalog positions and independently generated 8+4 flags."""
import json
import sys
from pathlib import Path
import numpy as np
from audit import reference
from longer import candidates
from stellar import classify
from replay_inputs import inputs


def replay(roots, selected=None):
    for line in Path('continuity.jsonl').read_text().splitlines():
        row = json.loads(line)
        key = row['id']
        if selected and key not in selected:
            continue
        root = next(d for d in roots if (d/key).exists())
        paths = [root/name for name in list(inputs(row))[1:]]
        ref = reference(root/key, 'C3')
        truth = np.array([ref[k] for k in row['stamps']])
        flags = []
        for xy in candidates(paths):
            error = np.linalg.norm(xy-truth, axis=1)
            matched = max(np.median(error[:8]),np.median(error[8:])) <= 5
            flags.append([bool(matched),classify(paths,xy)])
        yield dict(id=key, catalog=classify(paths,truth), flags=flags)


if __name__ == '__main__':
    for result in replay(list(map(Path,sys.argv[1:]))):
        print(json.dumps(result),flush=True)
