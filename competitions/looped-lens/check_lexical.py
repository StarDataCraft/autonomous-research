"""Validate the generated module and its full-vocabulary callback, without NDIF."""
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import ZipFile
from hashlib import sha256

import torch
from replay import load, tensor


@torch.no_grad()
def run(cache, official, entry):
    sys.path[:0] = [str(entry), str(official)]
    from runner.lens import load_entry, load_lens
    from submit import package
    import lexical_lens as lens
    torch.set_num_threads(2)
    name, visits = load_entry(entry / 'submission.yaml')
    fn = load_lens(name)
    assert visits == load_entry(official / 'submission/submission.yaml')[1]
    with ZipFile(io.BytesIO(package(entry,200))) as z:
        assert sorted(z.namelist()) == ['lexical_lens.py','submission.yaml']
        assert z.testzip() is None
        assert z.read('lexical_lens.py') == (entry / 'lexical_lens.py').read_bytes()
    print('Official function loader, manifest and archive passed')
    tok, _, raw, _, _ = load(cache)
    table = lens.classes()
    assert len(table) == 200058
    canonical = {}
    for i, cls in enumerate(table):
        key = tok.decode([i],skip_special_tokens=True).casefold().strip()
        valid = i < 199998 and '\ufffd' not in key and any(ch.isalnum() for ch in key)
        assert cls == (canonical.setdefault(key,i) if valid else -1)
    print('Full tokenizer round trip passed for', len(table), 'IDs')
    invalid = [i for i,k in enumerate(table) if k == -1]
    keep = list(canonical.values())[:10]
    scores = torch.zeros(len(table))
    scores[invalid[:130]] = 10
    scores[keep] = torch.arange(9, -1, -1).float() + 0.5
    assert lens.select(scores) == keep
    variants = [i for i, k in enumerate(table) if k >= 0 and i != k]
    token = variants[0]
    assert lens.choose([token,table[token]],table) == [token]
    print('Adversarial top 128 fallback and variant priority passed')
    scale = tensor(cache / 'norm.weight-0000000000.bin').float()
    head = torch.cat([tensor(p) for p in sorted(cache.glob('unembed.weight-*.bin'))])
    head = head.view(201024,2304)[:200058]
    def norm(h):
        x = h.float()
        return (scale*x*torch.rsqrt(x.square().mean()+1e-6)).bfloat16()
    model = SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(norm=norm)),
                            lm_head=lambda x:torch.nn.functional.linear(x,head))
    for j,v in enumerate(visits):
        h = raw[j,v].clone()
        ids = fn(model,h,torch.empty(0,2304),v)
        assert torch.equal(h,raw[j,v])
        assert len(ids) == len({table[i] for i in ids}) == 10
        assert -1 not in {table[i] for i in ids}
        assert all(isinstance(i,int) and 0 <= i < len(table) for i in ids)
        assert ids == fn(model,h,torch.ones(4,2304),v)
    print('Full CPU output head passed 20 callbacks on ten cached practice states')
    print('Generated module SHA256',sha256((entry/'lexical_lens.py').read_bytes()).hexdigest())


if __name__ == '__main__':
    run(*(Path(p).resolve() for p in sys.argv[1:]))
