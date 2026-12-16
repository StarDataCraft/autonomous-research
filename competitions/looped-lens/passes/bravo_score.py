"""Select the prefix on BRAVO validation and freeze before scoring BRAVO test."""
from pathlib import Path
from hashlib import sha256
import sys,json
import numpy as np
import torch
from tokenizers import Tokenizer
from allocation import allocate
from bravo_fetch import FAMILIES
from data import ROOT,dump
from collect_data import VISITS
from study import target,canonical,contrast
from retrieve import predict,load_entry
from retrieve_test import trained
from fit_map import head,digest
from replay import tensor
from transfer import judge,macro


def subject(q):
    return canonical(q['meta'].get('subject') or q['id'])


@torch.no_grad()
def run(cache,split):
    torch.set_num_threads(2)
    grid=[0,2,5,8,10]
    if split=='test':
        k=json.loads((ROOT/'bravo_val.json').read_text())['selected']
        grid=sorted(set([0,10,k]))
    path=cache/'passes'
    data=(path/f'bravo-{split}.json').read_bytes()
    assert sha256(data).hexdigest()==json.loads((ROOT/'bravo_data.json').read_text())[split]['sha256']
    rows=json.loads(data)
    raw=torch.stack([tensor(path/(q['gid']+'.bravo')).view(10,2304) for q in rows])
    assert torch.isfinite(raw).all()
    tok=Tokenizer.from_file(str(cache/'tokenizer.json'))
    bank=trained(cache)
    known=np.array([target(q) in bank for q in rows])
    two=np.array([q['family'].endswith('twohop') for q in rows])
    lexical,weights=load_entry(cache)
    table=lexical.classes()
    scale=tensor(cache/'norm.weight-0000000000.bin').float()
    w=head(cache)
    base,new=[predict(raw,g,scale,w,weights,lexical) for g in [0,180]]
    out=dict(states=digest(raw),n=len(rows),unseen=int((~known).sum()),twohop=int(two.sum()),methods={})
    passes={}
    for prefix in grid:
        ids=torch.tensor([allocate(a,b,table,prefix) for a,b in
                          zip(base.flatten(0,1).tolist(),new.flatten(0,1).tolist())]).view_as(base)
        assert torch.equal(ids[:,:,:prefix],base[:,:,:prefix])
        if prefix==0:
            assert torch.equal(ids,new)
        counts,passed=judge([(None,q) for q in rows],tok,ids,VISITS,FAMILIES)
        ok=np.array([float((q['family'],q['id']) in passed) for q in rows])
        assert int(ok.sum())==len(passed)
        passes[prefix]=ok
        stats=dict(counts=counts,macro=macro(counts),total=len(passed),unseen=int(ok[~known].sum()),
                   twohop=int(ok[two].sum()),sha256=digest(ids))
        out['methods'][prefix]=stats
        print(split,prefix,stats,flush=True)
    if split=='val':
        valid=[i for i in grid if out['methods'][i]['unseen']>=out['methods'][10]['unseen']]
        k=max(valid,key=lambda i:(out['methods'][i]['macro'],i))
    out['selected']=k
    out['differences']={}
    for b in [0,10]:
        diff=passes[k]-passes[b]
        out['differences'][b]=dict(by_item=contrast(rows,diff),by_subject=contrast(rows,diff,subject),
                                  gains=int((diff>0).sum()),losses=int((diff<0).sum()))
    if split=='test':
        out['passes_gate']=k not in (0,10) and out['differences'][10]['by_item']['interval95'][0]>0 and (
            out['methods'][k]['unseen']>=out['methods'][10]['unseen'])
    dump(ROOT/f'bravo_{split}.json',out)
    print(k,out['differences'])


if __name__=='__main__':
    if sys.argv[2] not in ['val','test']:
        raise ValueError('Unknown split')
    run(Path(sys.argv[1]),sys.argv[2])
