"""Compare locked stellar and curved predictions on subsequent frames only."""
import json
import sys
from pathlib import Path
import numpy as np
from forward import time, read
from stack_follow import contrast, measure, evidence
from star_check import local_drift
from stellar import classify


def follow(directory, record):
    seed = [directory / 'c3' / name for name in record['files']]
    future = sorted(p for p in (directory/'c3').glob('*.jpg')
                    if 0 < (time(p)-time(seed[-1])).total_seconds() <= 21600)[:5]
    if not future:
        return {'status':'pending'}
    xy = np.array(record['xy'])
    drift, pairs = local_drift(seed, xy)
    anchor = xy[4] + measure(contrast(read([seed[4]])[0]), xy[4])[0]
    hours = np.array([(time(p)-time(seed[0])).total_seconds()/3600 for p in future])
    ref = (time(seed[4])-time(seed[0])).total_seconds()/3600
    star = anchor + np.outer(hours-ref, drift)
    curve = np.column_stack([np.polyval(k,hours) for k in np.array(record['coeff']).T])
    return dict(label=classify(seed,xy),pairs=pairs,star=evidence(future,star),
                forecast=evidence(future,curve))


if __name__ == '__main__':
    root, private = map(Path,sys.argv[1:])
    print(json.dumps(follow(root,json.loads(private.read_text()))))
