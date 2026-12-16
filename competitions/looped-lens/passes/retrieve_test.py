"""Run frozen full-vocabulary transfer. No training, per-task switches or prompt input."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from data import ROOT,KEEP,VISITS,partition,dump
from distill import norm,restore
from lens import adapt
from study import read,contrast,target,direct
from fit_map import head,digest
from retrieve import load_entry
from translate import translate
from replay import tensor
from merge import merge


def trained(cache):
    seen={target(q) for q in json.loads((cache/'residual/fit.json').read_text())}
    seen.update(str(q['target']) for q in partition(cache)[0]['train'])
    return seen


def rank(z,w,selector):
    choices=[]
    for batch in z.flatten(0,1).split(256):
        scores=(batch@w.T).float()
        choices.extend(selector(line) for line in scores)
        del scores
    return torch.tensor(choices).view(len(z),len(VISITS),10)


def report(rows,outputs,words,ids,seen):
    family=np.array([q['family'] for q in rows])
    exposed=np.array([target(q) in seen for q in rows])
    answer=np.array(list(map(direct,rows)))
    eligible=np.array([target(q) in ids for q in rows])
    scores={}
    for name,out in outputs.items():
        hits=np.array([[any(words[i]==target(q) for i in line) for line in item]
                       for q,item in zip(rows,out.tolist())])
        scores[name]=hits.mean(1)
    parts={}
    for key,mask in [('all',np.ones(len(rows),bool)),('reachable',eligible),('direct',answer),
                     ('distinct',~answer),('seen',exposed),('unseen',~exposed),
                     ('reachable_unseen',eligible&~exposed),('distinct_unseen',~answer&~exposed)]:
        subset=[q for q,ok in zip(rows,mask) if ok]
        factors=sorted(set(family[mask]))
        part=dict(n=len(subset),families=len(factors),methods={})
        for label,s in scores.items():
            means={f:float(s[(family==f)&mask].mean()) for f in factors}
            r=dict(macro=float(np.mean(list(means.values()))),micro=float(s[mask].mean()),
                   hits=int(round(s[mask].sum()*len(VISITS))),any_visit=int((s[mask]>0).sum()),
                   by_family=means)
            if label!='plain':
                delta=(s-scores['plain'])[mask]
                r['change']=contrast(subset,delta)
                r['by_target']=contrast(subset,delta,target)
                assert np.isclose(r['change']['estimate'],r['macro']-part['methods']['plain']['macro'])
            part['methods'][label]=r
        print(key,len(subset),{k:round(r['macro'],4) for k,r in part['methods'].items()},flush=True)
        parts[key]=part
    return parts


@torch.no_grad()
def run(cache):
    torch.set_num_threads(2)
    rows,raw,words,ids=read(cache)
    states=digest(raw)
    assert states==json.loads((ROOT/'trajectory.json').read_text())['states']
    h=raw[:,[KEEP.index(v) for v in VISITS]]
    del raw
    w=head(cache)
    lexical,previous=load_entry(cache)
    scale=tensor(cache/'norm.weight-0000000000.bin').float()
    z=norm(h,scale)
    out={}
    for label in ['plain','supervised','tuned']:
        if label=='plain':
            translated=z
        elif label=='supervised':
            translated=torch.stack([translate(previous,h[:,j],z[:,j],v,180)
                                    for j,v in enumerate(VISITS)],1)
        else:
            bank=restore('tuned')
            translated=torch.stack([adapt(h[:,j],z[:,j],bank,v) for j,v in enumerate(VISITS)],1)
        out[label]=rank(translated,w,lexical.select)
        np.save(cache/'passes'/(label+'.npy'),out[label].numpy(),allow_pickle=False)
        print('Projected',label,flush=True)
    table=lexical.classes()
    out['merge']=torch.tensor([merge(a,b,table) for a,b in zip(out['plain'].flatten(0,1).tolist(),
                              out['tuned'].flatten(0,1).tolist())]).view_as(out['plain'])
    assert torch.equal(out['plain'][:,:,0],out['merge'][:,:,0])
    for result in out.values():
        assert all(len({table[t] for t in line})==10 for line in result.flatten(0,1).tolist())
    np.save(cache/'passes/merge.npy',out['merge'].numpy(),allow_pickle=False)
    parts=report(rows,out,words,ids,trained(cache))
    passed={k:all(parts[p]['methods'][k]['change']['interval95'][0]>0 for p in ['all','unseen'])
            for k in ['tuned','merge']}
    dump(ROOT/'transfer.json',dict(states=states,visits=VISITS,outputs={k:digest(t) for k,t in out.items()},
                                   slices=parts,passes_gate=passed))


if __name__=='__main__':
    run(Path(sys.argv[1]))
