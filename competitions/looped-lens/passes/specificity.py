"""How much final-token agreement is explained by the read token alone? Offline diagnostic."""
from pathlib import Path
import sys,json
from collections import Counter,defaultdict
import torch
from data import ROOT,records,VISITS,dump
from distill import load_examples,norm,project,restore
from lens import adapt
from replay import tensor
from fit_map import head


def modal(tokens):
    return Counter(tokens).most_common(1)[0][0]


@torch.no_grad()
def run(cache):
    torch.set_num_threads(2)
    train=records(cache,'fit')
    qs=records(cache,'audit')
    _,_,source=load_examples(cache,'fit')
    x,y,top=load_examples(cache,'audit')
    freq=defaultdict(list)
    for row,token in zip(train,source[:,0].tolist()):
        freq[row['ids'][-1]].append(token)
    fallback=modal(source[:,0].tolist())
    labels=top[:,0].long()
    # Metadata-only nulls are for analysis, never called by a lens.
    baseline=torch.tensor([modal(freq[r['ids'][-1]]) if freq[r['ids'][-1]] else fallback for r in qs])
    w=head(cache)
    scale=tensor(cache/'norm.weight-0000000000.bin').float()
    reference=project(norm(y,scale),w).float().argmax(1)
    assert torch.equal(labels,reference)
    masks={'all':torch.ones(len(qs),dtype=torch.bool),'mode':labels==fallback,'other':labels!=fallback}
    info={'mode_token':fallback,'rows':len(labels),'types':len(set(labels.tolist())),'counts':{}}
    bank=restore('tuned')
    methods={'constant':torch.full_like(labels,fallback),'read_token':baseline}
    for j,v in enumerate(VISITS):
        h=x[:,j]
        z=adapt(h,norm(h,scale),bank,v)
        methods[str(v)]=project(z,w).float().argmax(1)
    for name,mask in masks.items():
        info['counts'][name]=dict(n=int(mask.sum()),**{m:int(((pred==labels)&mask).sum()) for m,pred in methods.items()})
    for v in VISITS:
        assert info['counts']['all'][str(v)]==json.loads((ROOT/'fidelity.json').read_text())['visits'][str(v)]['tuned']['top1']
    print(info)
    dump(ROOT/'specificity.json',info)


if __name__=='__main__':
    run(Path(sys.argv[1]))
