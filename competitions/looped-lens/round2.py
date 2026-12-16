"""Fixed-visit development and fresh transfer with the official local judge."""
from hashlib import sha256
from pathlib import Path
import json
import sys

import torch
from tokenizers import Tokenizer

from calibration import METHODS, fit, transform, use_norm
from fetch_round2 import FAMILIES, NEW
from replay import HERE, tensor
from transfer import judge, macro


def read(cache, split, tok):
    folder = cache / split
    plan = folder / ('transfer.json' if split in ('val','test') else 'rows.json')
    rows = json.loads(plan.read_text())
    digest = sha256(plan.read_bytes())
    states = []
    for i, (r, q) in enumerate(rows):
        assert r['public'] and r['license'].startswith('MIT')
        assert r['split'] == {'reference':'train', 'val':'val', 'fresh':'test', 'lexical':'test', 'test':'test', 'arithmetic':'test', 'control':'val'}[split]
        assert r['ids'] == tok.encode(r['model_input'], add_special_tokens=False).ids
        assert r['read_position'] == len(r['ids']) - 1
        assert r['read_token'] == tok.decode([r['ids'][-1]], skip_special_tokens=False)
        if split == 'reference':
            assert q is None
        else:
            assert r['model_input'] == q['model_input'] and r['id'] == q['id']
        path = folder / f'{i}.bin'
        digest.update(sha256(path.read_bytes()).digest())
        states.append(tensor(path).view(48, 2304))
    raw = torch.stack(states)
    assert torch.isfinite(raw).all()
    assert all(torch.equal(raw[:, 6], raw[:, j]) for j in (18, 30))
    assert len({r['model_input'] for r, _ in rows}) == len(rows)
    return rows, raw, digest.hexdigest()


def project(method, raw, visits, params, scale, head):
    x = torch.stack([transform(method, raw[:, v], *params[v]) for v in visits], 1)
    x = x.flatten(0, 1)
    if use_norm(method):
        x = x.float()
        x = (scale * x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)).bfloat16()
    # One vector times the full vocabulary. No pooling over examples or visits.
    results = []
    for batch in x.split(256):
        logits = batch @ head.T
        results.append(logits.float().topk(10).indices)
    return torch.cat(results).reshape(len(raw), len(visits), 10)


def paired(rows, base, candidate, families):
    out = {}
    for f in families:
        keys = {(f, q['id']) for _, q in rows if q['family'] == f}
        out[f] = {'gains':len(keys & (candidate - base)), 'losses':len(keys & (base - candidate)),
                  'both':len(keys & candidate & base), 'neither':len(keys - candidate - base)}
    return out


@torch.no_grad()
def run(cache, upstream, split):
    sys.path.insert(0, str(upstream))
    from runner.lens import load_entry
    torch.set_num_threads(2)
    visits = load_entry(upstream / 'submission/submission.yaml')[1]
    assert visits == [12, 24, 34, 35, 36, 43, 44, 45, 46, 47]
    tok = Tokenizer.from_file(str(cache / 'tokenizer.json'))
    ref, samples, refhash = read(cache, 'reference', tok)
    assert len(ref) == 128
    params = {v:fit(samples[:, v]) for v in visits}
    rows, raw, rowhash = read(cache, split, tok)
    assert not ({r['model_input'] for r, _ in ref} & {r['model_input'] for r, _ in rows})
    if split == 'val':
        methods, families = METHODS, FAMILIES
    elif split == 'fresh':
        dev = json.loads((HERE / 'development.json').read_text())
        assert dev['reference_sha256'] == refhash and dev['visits'] == visits
        methods, families = ('plain', dev['selected']), NEW
    else:
        raise ValueError(split)
    scale = tensor(cache / 'norm.weight-0000000000.bin').float()
    head = torch.cat([tensor(p) for p in sorted(cache.glob('unembed.weight-*.bin'))])
    head = head.view(201024, 2304)[:200058]
    counts, pairs, averages = {}, {}, {}
    for m in methods:
        ids = project(m, raw, visits, params, scale, head)
        c, passed = judge(rows, tok, ids, visits, families)
        assert sum(n for n, _ in c.values()) == len(passed)
        assert sum(d for _, d in c.values()) == len(rows)
        if m == 'plain':
            baseline = passed
            if split == 'val':
                assert c == json.loads((HERE / 'val.json').read_text())['counts']['starter']
        else:
            pairs[m] = paired(rows, baseline, passed, families)
            for f, values in pairs[m].items():
                assert sum(values.values()) == c[f][1]
                assert values['both'] + values['gains'] == c[f][0]
                assert values['both'] + values['losses'] == counts['plain'][f][0]
        counts[m] = c
        averages[m] = macro(c)
        print(m, c, averages[m], flush=True)
        (cache / split / 'round2-progress.json').write_text(json.dumps(counts))
    selected = max(methods[1:], key=averages.get)
    result = dict(split=split, visits=visits, reference_sha256=refhash, rows_sha256=rowhash,
                  counts=counts, paired=pairs, macro=averages, selected=selected)
    output = HERE / ('development.json' if split == 'val' else 'fresh.json')
    output.write_text(json.dumps(result, indent=2) + '\n')
    print('selected', selected)


if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3])
