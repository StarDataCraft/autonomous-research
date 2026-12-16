"""Offline rank diagnostics on previously scored data. No prompt or label enters projection."""
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer
import torch

from round2 import read
from replay import tensor


@torch.no_grad()
def trace(cache, upstream, entry, splits):
    sys.path[:0] = [str(entry), str(upstream)]
    import lexical_lens as lens
    from runner.lens import load_entry
    visits = load_entry(entry / 'submission.yaml')[1]
    torch.set_num_threads(2)
    tok = Tokenizer.from_file(str(cache / 'tokenizer.json'))
    scale = tensor(cache / 'norm.weight-0000000000.bin').float()
    head = torch.cat([tensor(p) for p in sorted(cache.glob('unembed.weight-*.bin'))])
    head = head.view(201024, 2304)[:200058]
    for split in splits:
        _, raw, digest = read(cache, split, tok)
        x = raw[:, visits].flatten(0, 1).float()
        x = (scale*x*torch.rsqrt(x.square().mean(-1, keepdim=True)+1e-6)).bfloat16()
        original, ranking, values = [], [], []
        for batch in x.split(256):
            logits = (batch @ head.T).float()
            chosen = torch.tensor([lens.select(row) for row in logits])
            # Diagnostic depth only. The submitted interface always returns ten IDs.
            deep = logits.topk(512)
            original.append(chosen)
            ranking.append(deep.indices)
            values.append(deep.values)
            del logits
        path = cache / split / 'ranks.npz'
        np.savez(path, chosen=torch.cat(original).numpy().reshape(len(raw),10,10),
                 ranking=torch.cat(ranking).numpy().reshape(len(raw),10,512),
                 values=torch.cat(values).numpy().reshape(len(raw),10,512),
                 rows_sha256=digest, visits=visits)
        print(split, len(raw), digest, flush=True)


if __name__ == '__main__':
    trace(*(Path(p).resolve() for p in sys.argv[1:4]), sys.argv[4:] or ['lexical', 'test'])
