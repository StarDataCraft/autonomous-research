"""Exploratory only. Separate filtering from merging on two already inspected sets."""
from pathlib import Path
import json
import sys

import torch
from tokenizers import Tokenizer
from fetch_round2 import FAMILIES
from fetch_round3 import TASKS
from replay import HERE, tensor
from round2 import read, paired
from transfer import judge, macro


@torch.no_grad()
def run(cache, upstream, entry):
    sys.path[:0] = [str(entry), str(upstream)]
    import lexical_lens as lens
    from runner.lens import load_entry
    torch.set_num_threads(2)
    visits = load_entry(entry / 'submission.yaml')[1]
    tok = Tokenizer.from_file(str(cache / 'tokenizer.json'))
    full = lens.classes()
    tables = {
        'filter_only': [i if k != -1 else -1 for i,k in enumerate(full)],
        'merge_only': [k if k != -1 else i for i,k in enumerate(full)],
        'lexical': full,
    }
    scale = tensor(cache / 'norm.weight-0000000000.bin').float()
    head = torch.cat([tensor(p) for p in sorted(cache.glob('unembed.weight-*.bin'))])
    head = head.view(201024, 2304)[:200058]
    report = {}
    for split, families in [('lexical', TASKS), ('test', FAMILIES)]:
        rows, raw, digest = read(cache, split, tok)
        x = raw[:, visits].flatten(0,1).float()
        x = (scale*x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)).bfloat16()
        outputs = {key:[] for key in ['plain',*tables]}
        for batch in x.split(256):
            scores = (batch @ head.T).float()
            top = scores.topk(10).indices.tolist()
            extra = scores.topk(128).indices.tolist()
            outputs['plain'].extend(top)
            for j, (a,b) in enumerate(zip(top,extra)):
                for key, table in tables.items():
                    best = lens.choose(a+b, table)
                    if len(best) < 10:
                        best = lens.choose(a+scores[j].argsort(descending=True).tolist(),table)
                    assert len(best) == 10
                    outputs[key].append(best)
            del scores
        counts, passes = {}, {}
        for key, data in outputs.items():
            ids = torch.tensor(data).reshape(len(rows),10,10)
            counts[key], passes[key] = judge(rows,tok,ids,visits,families)
            print(split,key,counts[key],macro(counts[key]),flush=True)
        frozen = json.loads((HERE / (split+'.json')).read_text())
        if split == 'lexical':
            assert frozen['rows_sha256'] == digest
            assert all(counts[k] == v for k,v in frozen['counts'].items())
        else:
            assert frozen['counts']['starter'] == counts['plain']
        comparisons = {k:paired(rows,passes['plain'],p,families) for k,p in passes.items() if k != 'plain'}
        report[split] = dict(counts=counts, paired=comparisons,
                            macro={k:macro(c) for k,c in counts.items()})
        (HERE/'components.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    run(*(Path(p).resolve() for p in sys.argv[1:]))
