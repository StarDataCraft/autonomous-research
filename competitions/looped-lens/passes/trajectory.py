"""Analyze exact-string preference and all within-answer pair assignments."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
import torch
from data import ALIGNED,KEEP,ROOT,DOMAINS,dump
from study import read,domain,canonical,target,direct,summary
from distill import norm
from fit_map import head,digest
from replay import tensor,blocks
from transfer import transform


def state(raw,v,query):
    # Runner resets past the first block at visits 18 and 30.
    saved=blocks(torch.arange(48),v).tolist()
    vals=raw[:,[KEEP.index(j) for j in saved+[v]]].float()
    z=vals*torch.rsqrt(vals.square().mean(-1,keepdim=True)+1e-6)
    weights=((z@query)/48).softmax(1)
    out=(weights[:,:,None]*z).sum(1).bfloat16()
    check=transform('native',vals[0,-1].bfloat16(),vals[0,:-1].bfloat16(),query)
    assert torch.allclose(out[0].float(),check.float(),rtol=.01,atol=.001)
    return out


def credit(x):
    return (x>0).astype(float)+.5*(x==0)


def compute(qs,scores,axis):
    # scores [item,visit,string]. Same candidates for every member of this family.
    y=np.array([axis[target(q)] for q in qs])
    gold=scores[np.arange(len(qs)),:,y]
    pref=(credit(gold[:,:,None]-scores).sum(2)-.5)/(scores.shape[2]-1)
    groups=defaultdict(list)
    for i,q in enumerate(qs):
        groups[q['kind'],canonical(q['answer'])].append(i)
    pair_rows=[]
    pair_scores=[]
    for (kind,answer),g in groups.items():
        pairs=[(i,j) for i,j in combinations(g,2) if y[i]!=y[j]]
        if not pairs:
            continue
        i,j=np.array(pairs).T
        margin=gold[i]+gold[j]-scores[i,:,y[j]]-scores[j,:,y[i]]
        pair_scores.append(credit(margin).mean(0))
        pair_rows.append(dict(family=qs[0]['family'],kind=kind,id=answer,pairs=len(pairs)))
    return pref,pair_rows,pair_scores


@torch.no_grad()
def run(cache):
    torch.set_num_threads(2)
    rows,raw,words,ids=read(cache)
    q=tensor(cache/'attn_res.output_query-0000000000.bin',torch.float32)
    scale=tensor(cache/'norm.weight-0000000000.bin').float()
    targets=sorted(set(target(r) for r in rows if target(r) in ids))
    token_ids=[i for t in targets for i in ids[t]]
    subhead=head(cache)[token_ids].float()
    labels=torch.tensor([j for j,t in enumerate(targets) for i in ids[t]])
    result=dict(states=digest(raw),visits=ALIGNED,targets=len(targets),tokens=len(token_ids))
    for mode in ['raw','native']:
        values=[]
        for v in ALIGNED:
            h=raw[:,KEEP.index(v)] if mode=='raw' else state(raw,v,q)
            logits=(norm(h,scale).float()@subhead.T).bfloat16().float()
            pooled=torch.full((len(rows),len(targets)),-torch.inf)
            pooled.scatter_reduce_(1,labels.expand_as(logits),logits,reduce='amax')
            assert pooled.isfinite().all()
            values.append(pooled.numpy())
        scores=np.stack(values,axis=1)
        out={}
        for name,fs in DOMAINS.items():
            qs,rank,groups,pairs=[],[],[],[]
            for f in fs:
                idx=[i for i,r in enumerate(rows) if r['family']==f and target(r) in ids
                     and direct(r)==(name=='reference')]
                subset=[rows[i] for i in idx]
                classes=sorted(set(target(r) for r in subset))
                assert len(classes)>1
                axis={k:j for j,k in enumerate(classes)}
                cols=[targets.index(k) for k in classes]
                pref,gr,pa=compute(subset,scores[idx][:,:,cols],axis)
                qs.extend(subset)
                rank.extend(pref)
                groups.extend(gr)
                pairs.extend(pa)
            def aggregate(meta,arr):
                matrix=np.asarray(arr)
                s=summary(meta,matrix.reshape(-1,3,3).mean(2))
                s['micro_by_visit']=matrix.mean(0).tolist()
                return s
            res={'rank':aggregate(qs,rank),'matched_groups':len(groups),
                 'pairs':sum(g['pairs'] for g in groups)}
            if groups:
                res['assignment']=aggregate(groups,pairs)
            print(mode,name,len(qs),res['rank']['means'],res['rank']['last_minus_first'],
                  len(groups),res['pairs'],res.get('assignment',{}).get('means'),flush=True)
            out[name]=res
        result[mode]=out
    dump(ROOT/'trajectory.json',result)


if __name__=='__main__':
    run(Path(sys.argv[1]))
