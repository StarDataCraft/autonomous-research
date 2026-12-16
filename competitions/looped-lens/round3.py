"""Paired fixed-logit test of lexical diversity. No internet calls."""
import json
from pathlib import Path
import sys

import torch
from tokenizers import Tokenizer
from fetch_round3 import TASKS
from replay import HERE, load, score, tensor
from round2 import paired, read
from transfer import judge, macro
from uncertainty import summarize


def rank(states, scale, head, lens, unrounded=False):
    x = states.flatten(0, 1).float()
    x = (scale * x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)).bfloat16()
    base, clean = [], []
    for batch in x.split(256):
        if unrounded:
            logits = torch.empty(len(batch), len(head))
            for i in range(0, len(head), 16384):
                weights = head[i:i+16384].float()
                logits[:, i:i+len(weights)] = batch.float() @ weights.T
        else:
            logits = (batch @ head.T).float()
        initial = logits.topk(10).indices
        base.append(initial)
        clean.extend(lens.select(row) for row in logits)
        del logits
    assert all(len(set(row)) == len(row) == 10 for row in clean)
    return {'plain':torch.cat(base).view(len(states), 10, 10),
            'lexical':torch.tensor(clean).view(len(states), 10, 10)}


@torch.no_grad()
def run(cache, upstream, entry, unrounded=False):
    sys.path[:0] = [str(entry), str(upstream)]
    from runner.lens import load_entry, load_lens
    import lexical_lens
    lens, visits = load_entry(entry / 'submission.yaml')
    assert load_lens(lens) is lexical_lens.readout
    assert visits == load_entry(upstream / 'submission/submission.yaml')[1]
    torch.set_num_threads(2)
    tok = Tokenizer.from_file(str(cache / 'tokenizer.json'))
    rows, raw, rowhash = read(cache, 'lexical', tok)
    scale = tensor(cache / 'norm.weight-0000000000.bin').float()
    head = torch.cat([tensor(p) for p in sorted(cache.glob('unembed.weight-*.bin'))])
    head = head.view(201024, 2304)[:200058]
    tokens = rank(raw[:,visits], scale, head, lexical_lens, unrounded)
    counts, passes = {}, {}
    for key, ids in tokens.items():
        counts[key], passes[key] = judge(rows, tok, ids, visits, TASKS)
        assert sum(n for n, _ in counts[key].values()) == len(passes[key])
        assert sum(d for _, d in counts[key].values()) == len(rows)
        print(key, counts[key], macro(counts[key]), flush=True)
    result = dict(split='lexical', visits=visits, rows_sha256=rowhash, counts=counts,
                  paired={'lexical':paired(rows, passes['plain'], passes['lexical'], TASKS)},
                  macro={m:macro(c) for m,c in counts.items()}, selected='lexical')
    result['uncertainty'] = summarize(result)
    tok, qs, practice, _, _ = load(cache)
    extra = rank(practice[:,visits], scale, head, lexical_lens, unrounded)
    result['practice'] = {m:score(cache, tok, qs, v, visits)[0] for m,v in extra.items()}
    assert result['practice']['plain'] == 0.6
    print(result['practice'], result['uncertainty'])
    target = 'sensitivity.json' if unrounded else 'lexical.json'
    (HERE / target).write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    if len(sys.argv) not in (4,5) or (len(sys.argv) == 5 and sys.argv[-1] != '--unrounded'):
        raise SystemExit('usage: round3.py CACHE UPSTREAM ENTRY [--unrounded]')
    run(*(Path(arg).resolve() for arg in sys.argv[1:4]), unrounded=len(sys.argv) == 5)
