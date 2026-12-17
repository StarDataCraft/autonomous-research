"""Offline paired scoring of ten complete bank_capture exports."""
import argparse
import csv
import json
from pathlib import Path
import sys
from hashlib import sha256
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from bank_capture import VISITS, MODEL, DIGEST, SOURCE

PROBE=SOURCE.parent.parent
sys.path.insert(0,str(PROBE))
from score_bank import index_bank,metrics
from decode import DEFAULT,logits

PAIR_HASH='9fa9f6e100192679029067aa5fceaa7eb72e1fd353aff747223a00e0cf24019f'
WEIGHT_HASH='93d3f9382b03e6f50f8c3aedf577f4a25ada3d861f8261b3cdd3ddaa0fd498f2'


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def manifest():
    pairs=SOURCE.parent/'pairs.csv'
    for file,expected in [(SOURCE,DIGEST),(pairs,PAIR_HASH),(DEFAULT,WEIGHT_HASH)]:
        if digest(file)!=expected:
            raise ValueError(f'Changed artifact: {file.name}')
    order,groups=index_bank()
    with pairs.open() as src:
        finals=np.array([int(r['final']) for r in csv.DictReader(src)])
    return order,groups,finals


def load_visit(file,v,order):
    with safe_open(str(file),framework='pt') as f:
        if f.metadata()!=dict(model=MODEL,visit=str(v),source=DIGEST):
            raise ValueError(f'Wrong metadata at visit {v}')
        if set(f.keys())!=set(order):
            raise ValueError(f'Wrong question IDs at visit {v}')
        tensors=[f.get_tensor(k) for k in order]
        if any(t.shape!=(2304,) or not t.is_floating_point() for t in tensors):
            raise ValueError(f'Invalid tensor at visit {v}')
    h=torch.stack(tensors)
    if not h.isfinite().all():
        raise ValueError(f'Non-finite input at visit {v}')
    return h


def credit(scores,labels,groups):
    axis={v:i for i,v in enumerate(labels.tolist())}
    l,r,a,b=torch.tensor([[l,r,axis[a],axis[b]] for _,l,r,a,b in groups]).T
    z=scores.double()
    margin=(z[l,a]-z[l,b])+(z[r,b]-z[r,a])
    return ((margin>0).double()+.5*(margin==0)).numpy()


def summarize(credits,finals):
    passes=credits[:9].reshape(3,3,-1).mean(1)
    delta=passes[2]-passes[0]
    _,codes=np.unique(finals,return_inverse=True)
    sizes=np.bincount(codes)
    totals=np.bincount(codes,weights=delta)
    rng=np.random.default_rng(1712)
    samples=[]
    for _ in range(20):
        idx=rng.integers(len(sizes),size=(500,len(sizes)))
        samples.extend(totals[idx].sum(1)/sizes[idx].sum(1))
    return dict(pairs=len(finals),clusters=len(sizes),passes=passes.mean(1).tolist(),
                visit47=float(credits[9].mean()),delta=float(delta.mean()),
                interval95=np.quantile(samples,[.025,.975]).tolist())


@torch.no_grad()
def evaluate(folder):
    torch.set_num_threads(2)
    order,groups,finals=manifest()
    weights=load_file(str(DEFAULT))
    labels=weights['values']
    reports={}
    credits=[]
    for v in VISITS:
        file=folder/f'v{v}.safetensors'
        scores=logits(weights,load_visit(file,v,order),v)
        detail=metrics(scores,labels,groups)
        c=credit(scores,labels,groups)
        if c.mean()!=detail['all']['assignment']:
            raise ValueError('Paired scorers disagree')
        credits.append(c)
        reports[v]=dict(sha256=digest(file),metrics=detail)
    kinds=np.array([g[0] for g in groups])
    subsets={}
    for key in ['all','add','multiply','subtract']:
        mask=np.ones(len(groups),dtype=bool) if key=='all' else kinds==key
        subsets[key]=summarize(np.stack(credits)[:,mask],finals[mask])
    return dict(model=MODEL,questions=DIGEST,pairs=PAIR_HASH,weights=WEIGHT_HASH,
                visits=reports,assignment=subsets,seed=1712,draws=10000)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    report=evaluate(args.folder)
    with args.output.open('x') as stream:
        json.dump(report,stream,indent=2)
        stream.write('\n')
    print(report['assignment']['all'])
