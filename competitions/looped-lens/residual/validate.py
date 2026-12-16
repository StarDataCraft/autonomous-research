"""Check frozen results, single-visit inference and exported artifacts."""
from inspect_states import inspect, HERE, VISITS
from pathlib import Path
from hashlib import sha256
import sys
import json
import torch
import numpy as np
from fit_map import read, digest
from partitions import VISITS as PROBE_VISITS
from train import load


def check(cache):
    torch.set_num_threads(2)
    x = load(cache,'test')
    for name in ['ridge','linear','nonlinear']:
        for j,v in enumerate(PROBE_VISITS):
            batch = inspect(x[:3,j],v,name)['decimal_values']
            one = inspect(x[1,j],v,name)['decimal_values'][0]
            assert batch[1]==one and len(set(one))==5
    print('Three probe variants passed batched and single-item checks at all ten visits.')
    for x in [torch.zeros(2303),torch.zeros(2304,dtype=torch.long),torch.full((2304,),float('nan'))]:
        try:
            inspect(x,47,'linear')
        except ValueError:
            continue
        raise AssertionError('Accepted invalid input')
    print('Rejected invalid width, integer and non-finite fixtures.')
    meta = json.loads((HERE/'dev.json').read_text())
    assert int(max(['30','90','180'],key=lambda k:meta['scores'][k]['macro']))==meta['gain']
    for split in ['dev','audit','transfer','test','lexical']:
        info = json.loads((HERE/(split+'.json')).read_text())
        assert info['gain']==meta['gain'] and info['weights']==meta['weights']
        for g,expected in info['outputs'].items():
            path = cache/'residual'/f'{split}-{g}.npy'
            assert sha256(path.read_bytes()).hexdigest()==expected
            ids = np.load(path,allow_pickle=False)
            assert ids.shape==(info['scores'][g]['items'],10,10)
            assert ids.min()>=0 and ids.max()<200058
            assert (np.diff(np.sort(ids,axis=-1),axis=-1)>0).all()
    print('Validated SHA-256, token bounds and unique lists across five replay sets.')
    rows,raw = read(cache,'dev')
    assert digest(raw)==meta['states']
    ids = np.load(cache/'residual'/f"dev-{meta['gain']}.npy",allow_pickle=False)
    # Compare sets instead of tie order for matvec vs matrix multiplication.
    overlap = []
    for j,v in enumerate(VISITS):
        out = inspect(raw[0,j],v,'translator',cache)['token_ids'][0]
        overlap.append(len(set(out)&set(ids[0,j])))
    assert min(overlap)>=9,overlap
    print('Full vocabulary CLI vs replay, first development item, per-visit top-ten overlap',overlap)
    first = inspect(raw[0,0],VISITS[0],'merge',cache)['token_ids'][0]
    original = np.load(cache/'residual'/'dev-0.npy',allow_pickle=False)[0,0]
    assert len(set(first))==10 and first[0]==original[0]
    print('Merged decoder returned ten distinct IDs with original first choice.')
    for split in ['audit','transfer','lexical','test']:
        detail = json.loads((HERE/(split+'_scores.json')).read_text())
        primary = detail['primary']
        assert sum(x['gains'] for x in primary['families'].values())==primary['gains']
        assert sum(x['losses'] for x in primary['families'].values())==primary['losses']
        if split!='audit':
            assert detail['counts'][1]-detail['counts'][0]==primary['gains']-primary['losses']
        else:
            assert sum(x['n'] for x in primary['families'].values())==566
    print('Paired totals and per-family counts agree.')


if __name__=='__main__':
    check(Path(sys.argv[1]))
