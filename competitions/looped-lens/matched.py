"""Cross two readouts with two fixed schedules. No selection or training."""
import json
from pathlib import Path
import sys

import torch
from tokenizers import Tokenizer

from replay import HERE, tensor
from transfer import evaluate, macro


def compare(left, right):
    return {
        'left_only': len(left - right),
        'right_only': len(right - left),
        'both_pass': len(left & right),
    }


@torch.no_grad()
def cross(cache, upstream, split):
    from runner.lens import load_entry
    folder = cache / split
    frozen = json.loads((HERE / (split + '.json')).read_text())
    rows = json.loads((folder / 'transfer.json').read_text())
    tok = Tokenizer.from_file(str(cache / 'tokenizer.json'))
    for item, question in rows:
        assert item['ids'] == tok.encode(question['model_input'], add_special_tokens=False).ids
        assert item['read_position'] == len(item['ids']) - 1
    raw = torch.stack([tensor(folder / f'{i}.bin').view(48, 2304) for i in range(len(rows))])
    for restart in [18, 30]:
        assert torch.equal(raw[:, 6], raw[:, restart])
    schedules = {
        'starter': load_entry(upstream / 'submission/submission.yaml')[1],
        'spread': load_entry(HERE / 'submission/submission.yaml')[1],
    }
    originals = {'plain_starter': 'starter', 'agreement_spread': 'agreement',
                 'plain_spread': 'plain'}
    counts, passes = {}, {}
    for schedule, visits in schedules.items():
        for method in ('plain', 'agreement'):
            label = f'{method}_{schedule}'
            c, p = evaluate(cache, rows, raw, tok, method, visits, None)
            assert len(p) == sum(n for n, _ in c.values())
            if originals.get(label) in frozen['counts']:
                assert c == frozen['counts'][originals[label]]
            counts[label], passes[label] = c, p
            print(split, label, c, macro(c), flush=True)
    contrasts = [('plain_starter', 'agreement_starter'),
                 ('plain_spread', 'agreement_spread'),
                 ('plain_starter', 'plain_spread'),
                 ('agreement_starter', 'agreement_spread'),
                 ('plain_starter', 'agreement_spread')]
    paired = {f'{a} vs {b}': compare(passes[a], passes[b]) for a, b in contrasts}
    previous = frozen['paired']['agreement']
    check = paired['plain_starter vs agreement_spread']
    assert (check['left_only'], check['right_only']) == (previous['gains'], previous['losses'])
    return {'schedules': schedules, 'counts': counts, 'paired': paired,
            'macro': {k: macro(v) for k, v in counts.items()}}


if __name__ == '__main__':
    cache, upstream = [Path(arg).resolve() for arg in sys.argv[1:]]
    sys.path.insert(0, str(upstream))
    torch.set_num_threads(2)
    results = {}
    for split in ['val', 'test']:
        results[split] = cross(cache, upstream, split)
        (HERE / 'matched.json').write_text(json.dumps(results, indent=2) + '\n')
