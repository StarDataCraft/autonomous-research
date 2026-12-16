"""Guard against cache mixups, row reuse and decoder-boundary regressions."""
import hashlib
import json
from pathlib import Path
import sys

import torch
from replay import blocks, load, tensor
from fetch_transfer import FAMILIES


def audit(root):
    # Explicit visit checks against the boundary semantics of Inkling2LoopTextModel.
    visits=torch.arange(48)
    expected={0:[],1:[0],6:[0],7:[0,6],12:[0,6],13:[0,6,12],
              17:[0,6,12],18:[0],19:[0,18],24:[0,18],25:[0,18,24],
              30:[0],36:[0,30],37:[0,30,36],42:[0,30,36],47:[0,30,36,42]}
    for k,v in expected.items():
        assert blocks(visits,k).tolist()==v
    print(len(expected),'boundary checks passed')
    tok,qs,_,_,_=load(root)
    used={q['model_input'] for q in qs}
    used_ids={q['id'] for q in qs}
    seen=set()
    for split in ('val','test'):
        records=json.loads((root/split/'transfer.json').read_text())
        assert {q['family'] for r,q in records}==set(FAMILIES)
        for i,(r,q) in enumerate(records):
            assert q['id'] not in used_ids and q['model_input'] not in used
            assert r['public'] and r['license'].startswith('MIT')
            assert r['id']==q['id'] and r['split']==split and r['family']==q['family']
            assert r['model_input']==q['model_input']
            assert len(q['options'])==5 and q['intermediate'] in q['options']
            assert tok.encode(q['model_input'],add_special_tokens=False).ids==r['ids']
            assert tok.decode([r['ids'][-1]],skip_special_tokens=False)==r['read_token']
            used.add(q['model_input'])
            used_ids.add(q['id'])
            data=root/split/f'{i}.bin'
            assert data.stat().st_size==48*2304*2
            digest=hashlib.sha256(data.read_bytes()).digest()
            assert digest not in seen
            seen.add(digest)
            assert torch.isfinite(tensor(data)).all()
        print(split,len(records),'unique public inputs checked')
    assert len(used)==450
    print('No exact input or ID overlap between the three sets')
    # Include only bytes actually needed to replay these comparisons.
    for name,files in [
        ('model', sorted(root.glob('*.bin'))+[root/'tokenizer.json']),
        ('practice', [root/'items.json']+[root/k/'questions.jsonl' for k in ['inputs','private']]+
         [root/str(i)/k for i in range(10) for k in ('raw','top_ids','final')]),
        ('transfer',sorted(root.glob('*/*.bin'))+sorted(root.glob('*/*.jsonl'))+sorted(root.glob('*/transfer.json')))]:
        h=hashlib.sha256()
        for f in files:
            h.update(str(f.relative_to(root)).encode()+b'\0')
            h.update(hashlib.sha256(f.read_bytes()).digest())
        print(name,'combined SHA-256',h.hexdigest())


if __name__=='__main__':
    torch.set_num_threads(1)
    audit(Path(sys.argv[1]))
