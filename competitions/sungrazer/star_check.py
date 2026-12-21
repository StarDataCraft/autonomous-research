"""Compare a private forecast against nearby stellar drift on identical frames."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from forward import time, read
from starfield import peaks
from stack_follow import contrast, measure


def local_drift(paths, predicted):
    dt = (time(paths[-1])-time(paths[0])).total_seconds()/3600
    if not 1 <= dt <= 8 or len(paths) != len(predicted):
        raise ValueError('window')
    a, b = peaks(paths[0]), peaks(paths[-1])
    distance, ids = cKDTree(b).query(a+[3*dt,0])
    local = (distance < 5) & (np.linalg.norm(b[ids]-predicted[-1],axis=1)<240)
    if len(set(ids[local])) < 12:
        raise ValueError('insufficient local stars')
    drift = np.median((b[ids[local]]-a[local])/dt,axis=0)
    return drift, int(local.sum())


def compare(paths, predicted, anchor):
    drift, pairs = local_drift(paths, predicted)
    maps = [contrast(f) for f in read(paths)]
    start = predicted[anchor]+measure(maps[anchor],predicted[anchor])[0]
    hours = [(time(p)-time(paths[anchor])).total_seconds()/3600 for p in paths]
    star = start+np.outer(hours,drift)
    displacement = predicted[-1] - predicted[0]
    mismatch = np.linalg.norm(displacement - (star[-1] - star[0]))
    result = dict(pairs=pairs,frames=len(paths), displacement_error=float(mismatch))
    for label,series in [('star',star),('forecast',predicted)]:
        hits = []
        for m,p in zip(maps,series):
            shift,z = measure(m,p)
            if np.linalg.norm(shift)<=2.5 and z>=2.5:
                hits.append(float(np.linalg.norm(shift)))
        result[label] = dict(hits=len(hits),mean_px=round(float(np.mean(hits)),3) if hits else None)
    return result


if __name__ == '__main__':
    root,private = map(Path,sys.argv[1:])
    row = json.loads(private.read_text())
    paths = sorted((root/'c3').glob('*.jpg'))
    i = paths.index(root/'c3'/row['files'][0])
    paths = paths[max(i-14,0):i+13]
    i = paths.index(root/'c3'/row['files'][0])
    t = [(time(p)-time(paths[i])).total_seconds()/3600 for p in paths]
    pred = np.column_stack([np.polyval(k,t) for k in np.array(row['coeff']).T])
    print(json.dumps(compare(paths,pred,i+4)))
