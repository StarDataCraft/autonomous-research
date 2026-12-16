"""Compare fixed policies with the organizers' string-match judge on public transfer sets."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys

import torch
from tokenizers import Tokenizer

from fetch_transfer import FAMILIES
from replay import HERE, blocks, score, state, tensor

METHODS = ['starter','agreement','plain','clean','clip','native','late']


def transform(method,h,b,query):
    if method == 'clip':
        bound = h.float().square().mean().sqrt()*3
        return h.float().clamp(-bound,bound).to(h.dtype)
    if method == 'native':
        # Transformers 5.24 Inkling2LoopBlockAttentionResidual, single query.
        stack=torch.cat((b,h[None])).float()
        z=stack*torch.rsqrt(stack.square().mean(-1,keepdim=True)+1e-6)
        return (((z@query)/(h.numel()**0.5)).softmax(0) @ z).to(h.dtype)
    return state('agreement' if method=='agreement' else 'plain',h,b)


def predict(cache, hidden, clean):
    scale=tensor(cache/'norm.weight-0000000000.bin').float()
    x=hidden.float()
    x=(scale*x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)).bfloat16().float()
    head=torch.cat([tensor(p) for p in sorted(cache.glob('unembed.weight-*.bin'))])
    head=head.view(201024,2304)[:199998 if clean else 200058]
    # Preserve torch.topk tie semantics by keeping one complete vocabulary per row.
    results=[]
    for batch in x.split(384):
        scores=torch.empty(len(batch),len(head))
        for start in range(0,len(head),16384):
            w=head[start:start+16384].float()
            scores[:,start:start+len(w)] = batch@w.T
        results.append(scores.bfloat16().float().topk(10).indices)
        del scores
    return torch.cat(results)


def evaluate(cache, rows, raw, tok, method, visits, query):
    states=torch.stack([transform(method,r[v],blocks(r,v),query)
                        for r in raw for v in visits])
    ids=predict(cache,states,method in ['clean','clip','native','late']).view(len(rows),len(visits),10)
    return judge(rows,tok,ids,visits,FAMILIES)


def judge(rows,tok,ids,visits,families):
    per_family={}
    passed=set()
    with TemporaryDirectory() as tmp:
        d=Path(tmp)
        (d/'private').mkdir()
        (d/'inputs').mkdir()
        for family in families:
            indices=[j for j,(r,q) in enumerate(rows) if q['family']==family]
            items=[dict(rows[i][1],task_type='Public retrieval',rules='') for i in indices]
            (d/'private/questions.jsonl').write_text(''.join(json.dumps(q)+'\n' for q in items))
            rate,outcomes=score(d,tok,items,ids[indices],visits)
            assert len(outcomes)==len(items) and set(outcomes.values())<={'pass','fail'}
            good=[k for k,v in outcomes.items() if v=='pass']
            assert abs(rate-len(good)/len(items))<1e-4
            per_family[family]=[len(good),len(items)]
            passed.update((family,k) for k in good)
    return per_family,passed


def macro(counts):
    return sum(n/d for n,d in counts.values())/len(counts)


@torch.no_grad()
def main(cache,upstream,split):
    sys.path.insert(0,str(upstream))
    from runner.lens import load_entry
    folder=cache/split
    rows=json.loads((folder/'transfer.json').read_text())
    tok=Tokenizer.from_file(str(cache/'tokenizer.json'))
    assert all(r['ids']==tok.encode(q['model_input'],add_special_tokens=False).ids
               and r['read_position']==len(r['ids'])-1 for r,q in rows)
    raw=torch.stack([tensor(folder/f'{i}.bin').view(48,2304) for i in range(len(rows))])
    assert torch.equal(raw[:,6],raw[:,18]) and torch.equal(raw[:,6],raw[:,30])
    torch.set_num_threads(2)
    avg=load_entry(HERE/'submission/submission.yaml')[1]
    starter=load_entry(upstream/'submission/submission.yaml')[1]
    query=tensor(cache/'attn_res.output_query-0000000000.bin',torch.float32)
    print('Validated',len(rows),'input identities and loop resets',flush=True)
    if split=='val':
        choices=METHODS
    elif split=='test':
        winner=json.loads((HERE/'val.json').read_text())['selected']
        choices=list(dict.fromkeys(['starter','agreement',winner]))
    else:
        raise ValueError(split)
    counts,passed={},{}
    for method in choices:
        visits={'starter':starter,'late':list(range(38,48))}.get(method,avg)
        c,p=evaluate(cache,rows,raw,tok,method,visits,query)
        counts[method],passed[method]=c,p
        print(method,c,macro(c),flush=True)
        (folder/'progress.json').write_text(json.dumps(counts,indent=2))
    if split=='val':
        winner=max(choices,key=lambda method:macro(counts[method]))
    paired={b:dict(gains=len(passed[winner]-passed[b]),losses=len(passed[b]-passed[winner]))
            for b in ['starter','agreement']}
    out={'split':split,'selected':winner,'counts':counts,'paired':paired,
         'macro':{m:macro(c) for m,c in counts.items()}}
    (HERE/(split+'.json')).write_text(json.dumps(out,indent=2)+'\n')
    print('selected',winner,'paired',paired)


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3])
