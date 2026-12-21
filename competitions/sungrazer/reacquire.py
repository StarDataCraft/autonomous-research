"""Estimate a common offset on two frames, freeze it before testing four more."""
from pathlib import Path
import json
import sys
import numpy as np
from forward import read, time, controls, verify_maps
from five import preview
from audit import reference
from replay_inputs import inputs


def locate(maps, prediction):
    grid = np.mgrid[-8:9,-8:9].reshape(2,-1).T
    points = np.rint(prediction[:2]).astype(int)[:,None,:]+grid
    valid = ((points >= 3) & (points < 1021)).all(axis=(0,2))
    if not valid.any():
        return None
    x,y = points[:,valid].transpose(2,0,1)
    scores = maps[np.arange(2)[:,None],y,x]
    offsets = grid[valid]
    strength = np.minimum(scores,4).mean(axis=0) - .025*np.sum(offsets**2,axis=1)
    strength[scores.min(axis=0)<1.5] = -np.inf
    if not np.isfinite(strength).any():
        return None
    return offsets[strength.argmax()]


def recover(before, after, seeds):
    if len(before)!=5 or len(after)!=6:
        raise ValueError('Expected five seed and six follow-up frames')
    times = np.array([(time(f)-time(before[0])).total_seconds()/3600 for f in before+after])
    if np.any(np.diff(times)<=0) or np.any(np.delete(np.diff(times),4)>1) or times[5]-times[4]>6:
        raise ValueError('Invalid cadence')
    bg = np.median(read(before),axis=0).astype('f')
    acquisition = verify_maps(read(after[:2]),bg)
    held = verify_maps(read(after[2:]),bg)
    for seed in seeds:
        v,p = np.polyfit(times[:5],seed,1)
        prediction = p+np.outer(times[5:],v)
        shift = locate(acquisition,prediction)
        base = controls(held,prediction[2:])
        moved = prediction[2:]+shift if shift is not None else None
        check = controls(held,moved) if moved is not None else None
        yield (prediction[2:] if base and base['review'] else None,
               moved if check and check['review'] else None)


def evaluate(roots):
    for row in map(json.loads,Path('continuity.jsonl').read_text().splitlines()):
        key = row['id']
        root = next(r for r in roots if (r/key).exists())
        paths = [root/n for n in list(inputs(row))[1:]]
        before, after = paths[:5], paths[6:]
        gap = (time(after[0])-time(before[-1])).total_seconds()/60
        if gap <= 60:
            continue
        ref = reference(root/key,'C3')
        truth = np.array([ref[k] for k in row['stamps']])
        seeds = [truth[:5]] + [truth[:5]+[i,j] for i in (-60,-30,0,30,60)
                              for j in (-60,-30,0,30,60) if i or j]
        scores = list(recover(before,after,seeds))
        def match(xy):
            return xy is not None and bool(np.median(np.linalg.norm(xy-truth[-4:],axis=1))<=5)
        yield dict(id=key,gap_min=gap,locked=match(scores[0][0]),shifted=match(scores[0][1]),
                   controls=len(scores)-1,null=[sum(s[i] is not None for s in scores[1:]) for i in (0,1)])


if __name__=='__main__':
    for row in evaluate(list(map(Path,sys.argv[1:]))):
        print(json.dumps(row),flush=True)
