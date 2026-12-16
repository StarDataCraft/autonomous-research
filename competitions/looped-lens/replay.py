"""Offline practice replay. Keep all question texts, labels and readouts in the cache."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch
from tokenizers import Tokenizer
from submission.agreement import direction

HERE = Path(__file__).resolve().parent
os.environ['LENS_EVAL_JUDGE'] = 'string-match'


def blocks(raw, visit):
    """Reconstruct only the block inputs the runner passes at this visit.

    At a boundary, the incoming state is appended AFTER the call. The
    recurrent middle restarts with only the pre-loop blocks at visits 18,30.
    """
    taken = []
    for v in range(visit):
        if v in (18,30):
            taken = [0]
        if v % 6 == 0:
            taken.append(v)
    if visit in (18,30):
        taken = [0]
    return raw[taken]


def tensor(path, dtype=torch.bfloat16):
    return torch.frombuffer(bytearray(path.read_bytes()), dtype=dtype)


def load(cache):
    tok = Tokenizer.from_file(str(cache/'tokenizer.json'))
    questions = [json.loads(l) for l in (cache/'inputs/questions.jsonl').read_text().splitlines()]
    index = {r['id']:(i,r) for i,r in enumerate(json.loads((cache/'items.json').read_text()))}
    assert len(questions)==len(index)==10
    raw, final, ref = [], [], []
    for q in questions:
        i,row=index[q['id']]
        ids=tok.encode(q['model_input'],add_special_tokens=False).ids
        assert ids==row['ids'] and q['model_input']==row['model_input']
        assert row['read_position']==q['read_position']==len(ids)-1
        assert row['read_token']==q['read_token']==tok.decode([ids[-1]],skip_special_tokens=False)
        d=cache/str(i)
        raw.append(tensor(d/'raw').reshape(48,2304))
        final.append(tensor(d/'final'))
        ref.append(tensor(d/'top_ids',torch.int32))
    raw=torch.stack(raw)
    for v in (18,30):
        assert torch.equal(raw[:,6],raw[:,v])
    return tok,questions,raw,torch.stack(final),torch.stack(ref)


def project(cache, states):
    """Bfloat16 model input and weights with fp32 CPU accumulation."""
    scale=tensor(cache/'norm.weight-0000000000.bin').float()
    x=states.float()
    x=(scale*x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)).bfloat16().float()
    weights=sorted(cache.glob('unembed.weight-*.bin'))
    assert sum(p.stat().st_size for p in weights)==201024*2304*2
    # Read once, process in vocabulary chunks to limit peak memory.
    head=torch.cat([tensor(p) for p in weights]).view(201024,2304)
    return torch.cat([x @ w.float().T for w in head[:200058].split(8192)],dim=1)


def conditions(starter, visits):
    return [('starter',starter),('plain',visits),('agreement',visits),
            ('fixed',visits),('contrast',visits)]


def state(method,h,b):
    if method in ('plain','starter'):
        return h
    if method=='agreement':
        return direction(h,b)
    if method=='fixed':
        if len(b)<2:
            return h
        avg=torch.nn.functional.normalize(b[1:].float(),dim=-1).mean(0)
        return (h.float()+0.5*h.float().norm()*avg).to(h.dtype)
    if method=='contrast':
        return (2*h.float()-direction(h,b).float()).to(h.dtype)
    raise ValueError(method)


def score(cache, tok, questions, tokens, visits):
    from evaluator import Dataset
    from evaluator.evaluate import evaluate
    with TemporaryDirectory() as name:
        dest=Path(name)
        with (dest/'readouts.jsonl').open('w') as stream:
            for question,ids in zip(questions,tokens):
                readouts=[dict(layer=v,tokens=[tok.decode([i],skip_special_tokens=False)
                         or tok.id_to_token(i) for i in top]) for v,top in zip(visits,ids.tolist())]
                stream.write(json.dumps(dict(id=question['id'],readouts=readouts))+'\n')
        report=evaluate([Dataset('practice',cache/'inputs',cache/'private',dest)])
    return report['metrics']['pass_rate'],report['details']['outcomes']


@torch.no_grad()
def main(cache, upstream):
    sys.path.insert(0,str(upstream))
    from runner.lens import load_entry
    starter=load_entry(upstream/'submission/submission.yaml')[1]
    visits=load_entry(HERE/'submission/submission.yaml')[1]
    torch.set_num_threads(2)
    tok,questions,raw,final,ref=load(cache)
    print('Matched 10 public inputs, token IDs and read positions. Loop resets verified.')
    variants=conditions(starter,visits)
    states=list(final)
    for method,vs in variants:
        states.extend(state(method,r[v],blocks(r,v)) for r in raw for v in vs)
    logits=project(cache,torch.stack(states))
    for mode,scores in [('bf16',logits.bfloat16().float()),('fp32_logits',logits)]:
        # Rank before soft-capping, matching the official baseline.
        ids=scores.topk(10).indices
        matches=int((ids[:10,0]==ref[:,0]).sum())
        overlap=sum(len(set(a.tolist())&set(b[:10].tolist())) for a,b in zip(ids[:10],ref))
        print(mode,'final top-1 matches',matches,'/ 10, top-10 overlap',overlap,'/ 100')
        if matches!=10:
            raise ValueError('Cache validation failed. Do not interpret lens scores.')
        offset=10
        for method,vs in variants:
            n=len(vs)*len(questions)
            rate,outcomes=score(cache,tok,questions,ids[offset:offset+n].view(len(questions),len(vs),10),vs)
            failed=[q['id'] for q in questions if outcomes[q['id']]!='pass']
            print(mode,method,rate,'misses',failed,flush=True)
            offset+=n
        assert offset==len(ids)


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
