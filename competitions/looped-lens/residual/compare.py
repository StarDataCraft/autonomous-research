"""Paired, cluster-aware comparison on the earlier diagnostic split."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np
import torch
from safetensors.torch import load_file
from collect_data import HERE
from decode import DEFAULT, logits
from evaluate import assignment, ci
from nonlinear import read, SEEDS
from partitions import VISITS, partition
from train import labels, load


def restore(name):
    if name=='ridge':
        path = DEFAULT
        config = path.with_name('selection.json')
    else:
        path = HERE/(name+'.safetensors')
        config = HERE/(name+'_selection.json')
    assert sha256(path.read_bytes()).hexdigest()==json.loads(config.read_text())['sha256']
    return load_file(str(path))


@torch.no_grad()
def run(cache):
    torch.set_num_threads(2)
    split,pairs,values = partition(cache)
    rows = split['test']
    y = labels(rows,values)
    index = {q['id']:i for i,q in enumerate(rows)}
    ij = torch.tensor([[index[p['left']],index[p['right']]] for p in pairs])
    finals = np.array([p['final'] for p in pairs])
    same = np.array([p['same_wrapper'] for p in pairs])
    data = load(cache,'test')
    result = dict(n=len(rows),pairs=len(ij),visits=VISITS,models={},differences={})
    means = {}
    for model in ['ridge','linear','nonlinear']:
        weights = restore(model)
        assert weights['values'].tolist()==values
        for seed in ([None] if model=='ridge' else [None]+SEEDS):
            key = model if seed is None else f'{model}_{seed}'
            detail = {}
            raw = []
            for j,v in enumerate(VISITS):
                scores = (logits(weights,data[:,j],v) if model=='ridge'
                          else read(weights,data[:,j],v,seed))
                credit,detail[v] = assignment(scores,y,ij)
                raw.append(credit)
            m = np.array(raw[:9]).reshape(3,3,-1).mean(1)
            means[key] = m
            result['models'][key] = dict(per_visit=detail,pass_means=m.mean(1).tolist(),
                same_wrapper=m[:,same].mean(1).tolist(),change=ci(m[2]-m[0],finals),
                top1_per_pass=(np.array([x['rows_top1'] for x in detail.values()][:9])
                               .reshape(3,3).mean(1)/len(rows)).tolist())
            print(key,m.mean(1),detail[47],flush=True)
    reference = json.loads(DEFAULT.with_name('results.json').read_text())
    assert np.allclose(reference['aligned_means'],means['ridge'].mean(1))
    for other in ['ridge','linear']:
        delta = means['nonlinear']-means[other]
        diff = dict(late=ci(delta[2],finals),gap_change=ci(delta[2]-delta[0],finals),
                    late_same_wrapper=ci(delta[2,same],finals[same]))
        result['differences'][other] = diff
        print(other,diff)
    (HERE/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]))
