"""Supervised reduced-rank regression. Only fit rows are used."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import torch
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
from collect_data import HERE, VISITS, partition
from replay import tensor
from translate import features

WEIGHTS = HERE/'translator.safetensors'
RANK = 128
RIDGE = .03


def read(cache,split):
    path = cache/'residual'
    payload = (path/(split+'.json')).read_bytes()
    info = json.loads((HERE/'data.json').read_text())[split]
    assert sha256(payload).hexdigest()==info['sha256']
    rows = json.loads(payload)
    raw = torch.stack([tensor(path/(q['id']+'.bin')).view(10,2304) for q in rows])
    assert torch.isfinite(raw).all()
    return rows,raw


def arithmetic(cache):
    path = cache/'probe'
    parts,_,_ = partition(cache)
    ids = {r['id'] for r in parts['train']}
    rows = [json.loads(line) for name in ['math_two_sd','math_two']
            for line in (path/(name+'.jsonl')).read_text().splitlines()]
    rows = [r for r in rows if r['id'] in ids]
    assert len(rows)==len(ids)==3540
    by_id = {}
    file = None
    checksum = sha256()
    for r in json.loads((path/'locations.json').read_text()):
        if file!=r['file']:
            file = r['file']
            data = (path/file).read_bytes()
            states = torch.frombuffer(bytearray(data),dtype=torch.bfloat16).view(-1,48,2304)
        i = r['offset']
        digest = sha256(memoryview(data)[i*221184:(i+1)*221184]).digest()
        checksum.update(r['id'].encode()+b'\0'+digest)
        if r['id'] in ids:
            by_id[r['id']] = states[i,VISITS]
    assert checksum.hexdigest()==json.loads((HERE.parent/'loop_probe/activation_audit.json').read_text())['activation_sha256']
    for r in rows:
        r['exact_ids'] = r['target_single']
        assert len(r['exact_ids'])==1
    return rows,torch.stack([by_id[q['id']] for q in rows])


def head(cache):
    return torch.cat([tensor(p) for p in sorted(cache.glob('unembed.weight-*.bin'))]).view(201024,2304)[:200058]


def digest(states):
    return sha256(memoryview(states.view(torch.uint8).numpy())).hexdigest()


@torch.no_grad()
def fit(cache):
    torch.set_num_threads(2)
    rows,a = read(cache,'fit')
    more,b = arithmetic(cache)
    rows += more
    raw = torch.cat([a,b])
    assert len(set(q['model_input'] for q in rows))==len(rows)
    # For a linear frozen head this is the gradient of mean target logit w.r.t. its input.
    w = head(cache)
    y = F.normalize(torch.stack([w[q['exact_ids']].float().mean(0) for q in rows]),dim=-1)
    del w
    y -= y.mean(0)
    eig,vec = torch.linalg.eigh(y.T@y)
    basis = vec[:,-RANK:].T.contiguous()
    targets = y@basis.T
    bank = {'basis':basis}
    for j,v in enumerate(VISITS):
        h = raw[:,j].float()
        center = F.normalize(h,dim=1).mean(0)
        x = features(h,center).double()
        gram = x.T@x
        gram.diagonal().add_(RIDGE)
        encoder = torch.cholesky_solve(x.T@targets.double(),torch.linalg.cholesky(gram))
        bank[f'v{v}.mean'] = center
        bank[f'v{v}.encoder'] = encoder.float().contiguous()
        print('visit',v,flush=True)
    save_file(bank,str(WEIGHTS))
    restored = load_file(str(WEIGHTS))
    assert all(torch.equal(t,restored[k]) for k,t in bank.items())
    info = dict(rows=len(rows),families=dict(Counter(q['family'] for q in rows)),
                targets=len(set(q['intermediate'] for q in rows)),states_sha256=digest(raw),
                rank=RANK,ridge=RIDGE,energy=float(eig[-RANK:].sum()/eig.sum()),
                visits=VISITS,bytes=WEIGHTS.stat().st_size,sha256=sha256(WEIGHTS.read_bytes()).hexdigest())
    (HERE/'map.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)


if __name__=='__main__':
    fit(Path(sys.argv[1]))
