"""Read held-out states only after the development choice and probe weights are frozen."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from partitions import HERE, VISITS, partition
from train import fit, labels, load
from decode import DEFAULT, logits

SEED = 20261217


def assignment(scores, y, pairs):
    a,b = pairs.T
    s = scores.double()
    left = s[a,y[a]]-s[a,y[b]]
    right = s[b,y[b]]-s[b,y[a]]
    margin = left+right
    credit = ((margin>0).double() + (margin==0).double()/2).numpy()
    top = scores.argmax(-1)==y
    details = dict(correct=int((margin>0).sum()), tied=int((margin==0).sum()),
                   assignment=float(credit.mean()), both_prefer=int(((left>0)&(right>0)).sum()),
                   both_top1=int((top[a]&top[b]).sum()), paired_top1=int(top[pairs].sum()),
                   rows_top1=int(top.sum()), rows_top5=int((scores.topk(5).indices==y[:,None]).any(1).sum()))
    return credit, details


def ci(credit, finals):
    _, codes = np.unique(finals,return_inverse=True)
    counts = np.bincount(codes)
    total = np.bincount(codes,weights=credit)
    draws = np.random.default_rng(SEED).integers(len(counts),size=(10000,len(counts)))
    ratios = total[draws].sum(1)/counts[draws].sum(1)
    return dict(estimate=float(np.mean(credit)), interval95=np.quantile(ratios,[.025,.975]).tolist(),
                pairs=len(credit), groups=len(counts))


def nuisance(train, test):
    # No interaction terms. Position indicators cannot encode which group to evaluate.
    keys = sorted({q['template'] for q in train+test})
    def encode(rows):
        x = torch.zeros(len(rows),3*21+len(keys))
        for i,q in enumerate(rows):
            for j,n in enumerate(q['nums']):
                assert 0<=n<=20
                x[i,21*j+n] = 1
            x[i,63+keys.index(q['template'])] = 1
        return x
    return encode(train),encode(test)


def permutation(train, y):
    groups = defaultdict(list)
    for i,q in enumerate(train):
        groups[q['template']].append(i)
    out = y.clone()
    rng = np.random.default_rng(SEED)
    for g in groups.values():
        out[g] = y[rng.permutation(g)]
        assert sorted(out[g].tolist())==sorted(y[g].tolist())
    return out


def classify(x, y, test, size, alpha):
    w,b = next(fit(x,y,size,[alpha]))
    return torch.nn.functional.linear(torch.nn.functional.normalize(test,dim=-1), w,b)


def numeric_head(cache,vocab):
    # Read only the vocabulary rows for the 51 fixed classes, with no labels used for ranking.
    tok = Tokenizer.from_file(str(cache/'tokenizer.json'))
    ids = [tok.encode(str(v),add_special_tokens=False).ids for v in vocab]
    assert all(len(t)==1 for t in ids)
    files = sorted(cache.glob('unembed.weight-*.bin'))
    assert sum(p.stat().st_size for p in files)==201024*2304*2
    def row(i):
        start = i*2304*2
        buf = bytearray()
        for p in files:
            size = p.stat().st_size
            if start >= size:
                start -= size
                continue
            with p.open('rb') as f:
                f.seek(start)
                buf.extend(f.read(2304*2-len(buf)))
            if len(buf)==2304*2:
                return torch.frombuffer(buf,dtype=torch.bfloat16).float()
            start = 0
        raise ValueError('Incomplete head')
    head = torch.stack([row(t[0]) for t in ids])
    norm = torch.frombuffer(bytearray((cache/'norm.weight-0000000000.bin').read_bytes()),
                            dtype=torch.bfloat16).float()
    def project(x):
        z = (norm*x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)).bfloat16()
        return (z.float() @ head.T).bfloat16().float()
    return project


@torch.no_grad()
def evaluate(cache):
    torch.set_num_threads(2)
    settings = json.loads((HERE/'selection.json').read_text())
    assert sha256(DEFAULT.read_bytes()).hexdigest() == settings['sha256']
    v = settings['selected_visit']
    alpha = settings['selected_alpha']
    bank = load_file(str(DEFAULT))
    splits, pairs, vocab = partition(cache)
    assert bank['values'].tolist() == vocab
    rows, train = splits['test'], splits['train']
    assert len(pairs) == 91
    index = {q['id']:i for i,q in enumerate(rows)}
    ij = torch.tensor([[index[p['left']],index[p['right']]] for p in pairs])
    finals = np.array([p['final'] for p in pairs])
    y = labels(rows,vocab)
    train_y = labels(train,vocab)
    x = load(cache,'test')
    projector = numeric_head(cache,vocab)
    result = dict(selected_visit=v,n_items=len(rows),pairs=len(pairs),probes={},head={},controls={})
    credits, raw = {},{}
    for j, visit in enumerate(VISITS):
        scores = logits(bank,x[:,j],visit)
        credits[visit],result['probes'][visit] = assignment(scores,y,ij)
        raw[visit],result['head'][visit] = assignment(projector(x[:,j]),y,ij)
        print(visit, result['probes'][visit], flush=True)
    u = load(cache,'train')[:,VISITS.index(v)]
    shuffled = classify(u,permutation(train,train_y),x[:,VISITS.index(v)],len(vocab),alpha)
    nt,ne = nuisance(train,rows)
    ctrl = classify(nt,train_y,ne,len(vocab),alpha)
    for name,scores in [('shuffled_training_labels',shuffled),('operand_position_template',ctrl)]:
        _, result['controls'][name] = assignment(scores,y,ij)
    masks = {'all':np.ones(len(pairs),dtype=bool),
             'same_wrapper':np.array([p['same_wrapper'] for p in pairs]),
             'associative':np.array([p['family']!='subtract' for p in pairs])}
    for f in ('add','multiply','subtract'):
        masks[f] = np.array([p['family']==f for p in pairs])
    result['primary'] = {k:ci(credits[v][m],finals[m]) for k,m in masks.items()}
    result['difference_from_head'] = ci(credits[v]-raw[v],finals)
    means = [np.mean([credits[j] for j in VISITS[i:i+3]],0) for i in (0,3,6)]
    result['aligned_means'] = [float(m.mean()) for m in means]
    result['pass_three_minus_one'] = ci(means[2]-means[0],finals)
    print(result['primary'],result['pass_three_minus_one'])
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    evaluate(Path(sys.argv[1]))
