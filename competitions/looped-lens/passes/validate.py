"""Round trips for the trained maps and independent numerical and metadata checks."""
from pathlib import Path
import json,sys
from hashlib import sha256
import numpy as np
import torch
from data import ROOT,VISITS,records,KEEP,ALIGNED
from distill import restore,load_examples,norm
from lens import adapt
from study import read,target
from fit_map import digest,head
from replay import tensor,blocks
from retrieve import load_entry
from trajectory import compute
from crossfit import ridge
from train import fit
from allocation import allocate


def tests(cache):
    torch.set_num_threads(2)
    model=restore('tuned')
    init=restore('ridge')
    sel=json.loads((ROOT/'selection.json').read_text())
    losses=np.mean([[r['kl'] for r in hist] for hist in sel['history'].values()],0)
    assert sel['epoch']==1+np.argmin(losses[1:])
    assert set(model)==set(init) and len(model)==12
    x,_,_=load_examples(cache,'audit')
    scale=tensor(cache/'norm.weight-0000000000.bin').float()
    for j,v in enumerate(VISITS):
        h=x[:3,j]
        z=norm(h,scale)
        basis=model[f'v{v}.basis']
        assert basis.shape==(64,2304)
        torch.testing.assert_close(basis@basis.T,torch.eye(64),atol=3e-6,rtol=1e-4)
        joined=adapt(h,z,model,v)
        for i in range(len(h)):
            torch.testing.assert_close(adapt(h[i],z[i],model,v),joined[i],atol=.01,rtol=.01)
    for bad in [torch.ones(2303),torch.zeros(2304,dtype=torch.long),torch.full((2304,),float('nan'))]:
        try:
            adapt(bad,bad,model,12)
        except ValueError:
            pass
        else:
            raise AssertionError('Expected invalid input rejection')
    print('Epoch selection, both weight imports, orthonormal bases, batch equivalence and bad inputs passed.')
    qs=[dict(family='fixture',kind='fixed',answer='0',intermediate=k) for k in ['x','y']]
    for a,goal in [(np.eye(2),1.),(-np.eye(2),0.),(np.zeros((2,2)),.5)]:
        pref,groups,scores=compute(qs,a[:,None,:],{'x':0,'y':1})
        assert (pref==goal).all() and groups[0]['pairs']==1 and scores[0][0]==goal
    torch.manual_seed(123)
    features=torch.randn(60,32)
    labels=torch.arange(60)%3
    fold=torch.arange(60)%5
    dual=ridge(features,labels,fold,3)
    for k in range(5):
        w,b=next(fit(features[fold!=k],labels[fold!=k],3,[.01]))
        reference=torch.nn.functional.linear(torch.nn.functional.normalize(features[fold==k],dim=1),w,b)
        np.testing.assert_allclose(dual[fold==k],reference.numpy(),atol=1e-5)
    assert all(set(blocks(torch.arange(48),v).tolist()).issubset(KEEP) for v in ALIGNED)
    print('Correct, swapped and tied assignments passed. Five dual ridge fits matched primal solutions.')
    rows,raw,words,ids=read(cache)
    transfer=json.loads((ROOT/'transfer.json').read_text())
    assert digest(raw)==transfer['states']==json.loads((ROOT/'trajectory.json').read_text())['states']
    lexical,_=load_entry(cache)
    table=lexical.classes()
    out={}
    assert transfer['slices']['reachable']['n']==sum(target(r) in ids for r in rows)
    for name,expected in transfer['outputs'].items():
        arr=np.load(cache/'passes'/(name+'.npy'),allow_pickle=False)
        assert arr.shape==(2175,3,10) and digest(torch.from_numpy(arr))==expected
        assert arr.min()>=0 and arr.max()<200058
        assert all(len({table[t] for t in row})==10 for row in arr.reshape(-1,10))
        hits=sum(target(q) in {words[t] for t in line} for q,item in zip(rows,arr) for line in item)
        assert hits==transfer['slices']['all']['methods'][name]['hits']
        out[name]=arr
    w=head(cache)
    for j,v in enumerate(VISITS):
        h=raw[0,KEEP.index(v)]
        z=adapt(h,norm(h,scale),model,v)
        ranked=lexical.select((z@w.T).float())
        assert len(set(ranked)&set(out['tuned'][0,j]))>=9
    print('Verified state digests, all 26,100 top-ten lists, aggregate hits and a single-example full-head replay.')
    for k in [0,2,5,8,10]:
        a=list(range(10))
        b=list(range(5,15))
        r=allocate(a,b,list(range(15)),k)
        assert r[:k]==a[:k] and len(set(r))==10
    print('Five prefix policies preserve prefix length, token count and lexical uniqueness.')


if __name__=='__main__':
    tests(Path(sys.argv[1]))
