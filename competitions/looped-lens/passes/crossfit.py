"""Compare reading methods on the same repeated targets with five group-held-out folds."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
from data import ALIGNED,KEEP,ROOT,DOMAINS,dump
from study import read,canonical,target,direct,summary,contrast
from distill import norm
from fit_map import head
from replay import tensor
from trajectory import credit


def identity(row):
    meta=row.get('meta',{})
    return canonical(next((meta[k] for k in ['subject','landmark','work','given','bank_id']
                           if meta.get(k)),row['prompt']))


def assign(rows,index):
    groups=defaultdict(list)
    for i in index:
        groups[identity(rows[i])].append(i)
    pool=defaultdict(list)
    for k,g in groups.items():
        if len({target(rows[i]) for i in g})==1:
            pool[target(rows[g[0]])].append(k)
    active=sorted(k for k,v in pool.items() if len(v)>=5)
    items=[]
    for key in active:
        names=sorted(pool[key],key=lambda s:sha256(('pass/'+s).encode()).digest())
        for j,name in enumerate(names):
            items.extend((i,j%5,active.index(key)) for i in groups[name])
    return items,active


def ridge(x,y,fold,n):
    # Dual analogue of loop_probe/train.py, scaling and centering within each fold.
    x=F.normalize(x.double(),dim=1)
    predictions=torch.empty(len(x),n,dtype=torch.double)
    for k in range(5):
        train=fold!=k
        a=x[train]
        center=a.mean(0)
        a-=center
        scale=a.square().sum(1).mean().sqrt()
        a/=scale
        b=(x[~train]-center)/scale
        labels=F.one_hot(y[train],n).double()
        freq=labels.mean(0)
        assert (freq>0).all()
        gram=a@a.T
        gram.diagonal().add_(.01)
        predictions[~train]=(b@a.T)@torch.linalg.solve(gram,labels-freq)+freq
    return predictions.numpy()


def rank(scores,y):
    gold=scores[np.arange(len(y)),y]
    return (credit(gold[:,None]-scores).sum(1)-.5)/(scores.shape[1]-1)


@torch.no_grad()
def run(cache):
    torch.set_num_threads(2)
    rows,raw,_,ids=read(cache)
    w=head(cache)
    scale=tensor(cache/'norm.weight-0000000000.bin').float()
    output={}
    for name,fs in DOMAINS.items():
        meta,baseline,probe=[],[],[]
        sizes={}
        for f in fs:
            index=[i for i,r in enumerate(rows) if r['family']==f and target(r) in ids and direct(r)==(name=='reference')]
            items,keys=assign(rows,index)
            if len(keys)<2:
                continue
            idx,fold,y=map(torch.tensor,zip(*items))
            sizes[f]=len(keys)
            selected=[dict(rows[i],group=identity(rows[i])) for i in idx]
            for k in range(5):
                assert not {r['group'] for r,b in zip(selected,fold) if b==k} & {
                    r['group'] for r,b in zip(selected,fold) if b!=k}
            bank=w[[i for s in keys for i in ids[s]]].float()
            cols=[len(ids[s]) for s in keys]
            left,right=[],[]
            for v in ALIGNED:
                h=raw[idx,KEEP.index(v)].float()
                scores=(norm(h,scale).float()@bank.T).bfloat16().float()
                pref=torch.stack([p.amax(1) for p in scores.split(cols,1)],1)
                left.append(rank(pref.numpy(),y.numpy()))
                right.append(rank(ridge(h,y,fold,len(keys)),y.numpy()))
            meta.extend(selected)
            baseline.extend(np.array(left).T.reshape(-1,3,3).mean(2))
            probe.extend(np.array(right).T.reshape(-1,3,3).mean(2))
        if not meta:
            output[name]=dict(n=0)
            continue
        baseline,probe=map(np.asarray,(baseline,probe))
        dif=probe-baseline
        out=dict(n=len(meta),classes=sizes,head=summary(meta,baseline),ridge=summary(meta,probe),
                 change_contrast=contrast(meta,dif[:,2]-dif[:,0]),
                 change_by_target=contrast(meta,dif[:,2]-dif[:,0],target))
        output[name]=out
        print(name,len(meta),sizes,out['head']['means'],out['ridge']['means'],out['change_contrast'],flush=True)
    dump(ROOT/'crossfit.json',output)


if __name__=='__main__':
    run(Path(sys.argv[1]))
