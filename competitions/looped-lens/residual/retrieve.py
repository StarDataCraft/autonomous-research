"""Project each visit independently across 200,058 tokens, then apply the fixed selector."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import sys
import json
import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from collect_data import HERE, VISITS, SEEN, NEW
from fit_map import head, read, WEIGHTS, digest
from replay import tensor
from translate import translate

GAINS = [30,90,180]


def vocab(tok):
    return [tok.decode([i],skip_special_tokens=False).strip().lower() for i in range(200058)]


def coverage(rows,ids,words):
    return np.array([[any(words[i]==q['intermediate'].strip().lower() for i in line)
                      for line in item] for q,item in zip(rows,ids.tolist())])


def summarize(rows,ids,words):
    c = coverage(rows,ids,words)
    factors = np.array([q['family'] for q in rows])
    means = {f:float(c[factors==f].mean()) for f in sorted(set(factors))}
    return dict(macro=float(np.mean(list(means.values()))),by_family=means,hits=int(c.sum()),
                covered=int(c.any(1).sum()),visits=c.sum(0).tolist(),items=len(rows))


def load_entry(cache):
    entry = cache/'lexical-entry'
    sys.path.insert(0,str(entry))
    import lexical_lens as lens
    assert sha256((entry/'lexical_lens.py').read_bytes()).hexdigest()==(HERE.parent/'lexical-checks.txt').read_text().split()[-1]
    assert sha256(WEIGHTS.read_bytes()).hexdigest()==json.loads((HERE/'map.json').read_text())['sha256']
    return lens,load_file(str(WEIGHTS))


def predict(raw,gain,scale,w,bank,lens):
    h = raw.float()
    z = (scale*h*torch.rsqrt(h.square().mean(-1,keepdim=True)+1e-6)).bfloat16()
    translated = torch.stack([translate(bank,h[:,j],z[:,j],v,gain) for j,v in enumerate(VISITS)],1)
    assert torch.isfinite(translated).all()
    out = []
    for batch in translated.flatten(0,1).split(256):
        scores = (batch@w.T).float()
        out.extend(lens.select(line) for line in scores)
        del scores
    assert all(len(set(line))==10 for line in out)
    return torch.tensor(out).reshape(len(raw),10,10)


@torch.no_grad()
def run(cache,split):
    torch.set_num_threads(2)
    lens,bank = load_entry(cache)
    scale = tensor(cache/'norm.weight-0000000000.bin').float()
    w = head(cache)
    tok = Tokenizer.from_file(str(cache/'tokenizer.json'))
    words = vocab(tok)
    if split=='dev':
        gains = [0]+GAINS
    else:
        selected = json.loads((HERE/'dev.json').read_text())
        assert selected['weights']==sha256(WEIGHTS.read_bytes()).hexdigest()
        gains = [0,selected['gain']]
    if split in ['dev','audit','transfer']:
        rows,raw = read(cache,split)
    else:
        from round2 import read as historical
        assert split in ['test','lexical']
        meta,x,prior_digest = historical(cache,split,tok)
        rows,raw = [q for _,q in meta],x[:,VISITS]
    result = dict(states=digest(raw),weights=sha256(WEIGHTS.read_bytes()).hexdigest(),scores={},outputs={})
    for gain in gains:
        if split in ['test','lexical'] and gain==0:
            saved = np.load(cache/split/'ranks.npz',allow_pickle=False)
            assert saved['visits'].tolist()==VISITS and str(saved['rows_sha256'])==prior_digest
            ids = torch.tensor(saved['chosen'])
        else:
            ids = predict(raw,gain,scale,w,bank,lens)
        path = cache/'residual'/f'{split}-{gain}.npy'
        np.save(path,ids.numpy(),allow_pickle=False)
        result['outputs'][gain] = sha256(path.read_bytes()).hexdigest()
        result['scores'][gain] = summarize(rows,ids,words)
        print(split,gain,result['scores'][gain],flush=True)
    result['gain'] = max(gains[1:],key=lambda g:result['scores'][g]['macro'])
    (HERE/(split+'.json')).write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
