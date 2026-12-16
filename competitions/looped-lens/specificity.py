"""Post-hoc check of how much the released lexical filter gains on unrelated readouts."""
import asyncio
import json
from pathlib import Path
import sys

import numpy as np
import torch
from tokenizers import Tokenizer

from fetch_numeric import ARITH
from numeric_check import mismatch
from replay import HERE, tensor
from round2 import read
from round3 import rank
from transfer import judge


@torch.no_grad()
def check(cache, upstream, entry):
    sys.path[:0] = [str(entry), str(upstream), str(upstream/'final-evals')]
    import lexical_lens as lens
    from runner.lens import load_entry
    torch.set_num_threads(2)
    tok = Tokenizer.from_file(str(cache/'tokenizer.json'))
    visits = load_entry(entry/'submission.yaml')[1]
    scale = tensor(cache/'norm.weight-0000000000.bin').float()
    head = torch.cat([tensor(p) for p in sorted(cache.glob('unembed.weight-*.bin'))])
    head = head.view(201024,2304)[:200058]
    out = {}
    for split in ['arithmetic','lexical']:
        rows, raw, digest = read(cache,split,tok)
        previous = json.loads((HERE/('numeric_arithmetic.json' if split=='arithmetic' else 'lexical.json')).read_text())
        assert previous['rows_sha256'] == digest
        indices = [i for i,(_,q) in enumerate(rows) if q['family'] in ARITH]
        subset = [rows[i] for i in indices]
        scores = rank(raw[indices][:,visits],scale,head,lens)
        cached = np.load(cache/split/'ranks.npz',allow_pickle=False)
        assert np.array_equal(scores['lexical'].numpy(),cached['chosen'][indices])
        result = {}
        for label, ids in scores.items():
            counts, wins = judge(subset,tok,ids,visits,ARITH)
            if label in previous['counts']:
                assert all(counts[k] == previous['counts'][label][k] for k in ARITH)
            assign = asyncio.run(mismatch(subset,ids,visits,tok,wins))
            if split == 'arithmetic' and label == 'lexical':
                assert assign == previous['assignment']['lexical']
            result[label] = {'counts':counts,'assignment':assign}
        for mode in ['matched','mismatched']:
            result[mode+'_delta'] = sum(result['lexical']['assignment'][f][mode] -
                                        result['plain']['assignment'][f][mode] for f in ARITH)/len(ARITH)
        print(split,result['matched_delta'],result['mismatched_delta'],flush=True)
        out[split] = result
    (HERE/'specificity.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__ == '__main__':
    check(*(Path(p).resolve() for p in sys.argv[1:]))
