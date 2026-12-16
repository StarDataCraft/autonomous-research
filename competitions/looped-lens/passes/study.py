"""Shared inputs and stratified paired uncertainty."""
from collections import defaultdict
import numpy as np
import torch
from tokenizers import Tokenizer
from data import KEEP, ROOT, records,group,DOMAINS
from replay import tensor

SEED=1712


def canonical(t):
    return str(t).strip().lower()


def target(q):
    return canonical(q['intermediate'])


def direct(q):
    return target(q)==canonical(q['answer'])


def domain(q):
    return next(k for k,fs in DOMAINS.items() if q['family'] in fs)


def read(cache):
    rows=records(cache,'fresh')
    raw=torch.stack([tensor(cache/'passes'/(q['id']+'.raw')).view(len(KEEP),2304) for q in rows])
    assert torch.isfinite(raw).all()
    assert all(torch.equal(raw[:,KEEP.index(6)],raw[:,KEEP.index(v)]) for v in [18,30])
    tok=Tokenizer.from_file(str(cache/'tokenizer.json'))
    words=[canonical(tok.decode([i],skip_special_tokens=False)) for i in range(200058)]
    ids=defaultdict(list)
    for i,s in enumerate(words[:199998]):
        ids[s].append(i)
    assert len({target(q) for q in rows if target(q) not in ids})==126
    return rows,raw,words,ids


def interval(values,codes):
    _,idx=np.unique(codes,return_inverse=True)
    size=np.bincount(idx)
    sums=np.bincount(idx,weights=values)
    return sums,size


def contrast(rows,values,cluster=group):
    rng=np.random.default_rng(SEED)
    families=np.array([q['family'] for q in rows])
    assert len(rows)==len(values)>0
    means=[]
    draws=np.zeros(10000)
    for f in sorted(set(families)):
        i=np.flatnonzero(families==f)
        totals,sizes=interval(np.array(values)[i],[cluster(rows[j]) for j in i])
        means.append(float(totals.sum()/sizes.sum()))
        for k in range(0,len(draws),500):
            take=rng.integers(len(totals),size=(500,len(totals)))
            draws[k:k+500]+=totals[take].sum(1)/sizes[take].sum(1)
    return dict(estimate=float(np.mean(means)),interval95=np.quantile(draws/len(means),[.025,.975]).tolist())


def summary(rows,matrix):
    # Columns are pass means. Rows are items or pre-averaged matched groups.
    assert matrix.shape==(len(rows),3)
    fam=np.array([q['family'] for q in rows])
    by={k:dict(n=int((fam==k).sum()),means=matrix[fam==k].mean(0).tolist()) for k in sorted(set(fam))}
    diff=matrix[:,2]-matrix[:,0]
    report=dict(n=len(rows),families=by,means=np.mean([s['means'] for s in by.values()],0).tolist(),
                last_minus_first=contrast(rows,diff))
    if 'intermediate' in rows[0]:
        report['target_cluster']=contrast(rows,diff,target)
    return report
