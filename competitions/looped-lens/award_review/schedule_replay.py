"""Exploratory fixed-schedule replay, using the unchanged released lexical lens."""
from pathlib import Path
from hashlib import sha256
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import numpy as np
from tokenizers import Tokenizer
from replay import HERE, tensor
from round2 import read,paired
from transfer import judge,macro


@torch.no_grad()
def main(cache):
    sys.path.insert(0,str(Path(sys.argv[3]).resolve()))
    from runner.lens import load_entry
    torch.set_num_threads(2)
    entry=Path(sys.argv[2]).resolve()
    sys.path.insert(0,str(entry))
    import lexical_lens as lens
    assert sha256((entry/'lexical_lens.py').read_bytes()).hexdigest()==(HERE/'lexical-checks.txt').read_text().split()[-1]
    base=load_entry(entry/'submission.yaml')[1]
    schedules={'released':base,'first':[12,24,27,29,42,43,44,45,46,47],
               'second':[24,27,29,36,42,43,44,45,46,47],'third':[24,29,43,44,45,46,47]}
    snapshot=json.loads(Path(__file__).with_name('standings.json').read_text())
    assert [r['visits'] for r in snapshot['public_top_three']]==list(schedules.values())[1:]
    tok=Tokenizer.from_file(str(cache/'tokenizer.json'))
    scale=tensor(cache/'norm.weight-0000000000.bin').float()
    head=torch.cat([tensor(p) for p in sorted(cache.glob('unembed.weight-*.bin'))]).view(201024,2304)[:200058]
    record={'schedules':schedules}
    for split in ('lexical','test'):
        rows,raw,digest=read(cache,split,tok)
        frozen=json.loads((HERE/'components.json').read_text())[split]['counts']['lexical']
        previous=np.load(cache/split/'ranks.npz',allow_pickle=False)
        assert str(previous['rows_sha256'])==digest and previous['visits'].tolist()==base
        memo={v:torch.tensor(previous['chosen'][:,i]) for i,v in enumerate(base)}
        out={}
        for name,visits in schedules.items():
            assert len(visits)<=10
            for v in visits:
                if v in memo:continue
                x=raw[:,v].float()
                x=(scale*x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)).bfloat16()
                prediction=[]
                for batch in x.split(256):
                    scores=(batch @ head.T).float()
                    prediction.extend(lens.select(line) for line in scores)
                    del scores
                memo[v]=torch.tensor(prediction)
            ids=torch.stack([memo[v] for v in visits],1)
            counts,p=judge(rows,tok,ids,visits,list(frozen))
            if name=='released':
                assert counts==frozen
                baseline=p
            out[name]={'counts':counts,'macro':macro(counts),'gains':len(p-baseline),'losses':len(baseline-p)}
            print(split, name, counts, macro(counts),len(p-baseline),len(baseline-p),flush=True)
        record[split]=out
        (cache/'award_study.json').write_text(json.dumps(record,indent=2)+'\n')
if __name__=='__main__':
    main(Path(sys.argv[1]))
