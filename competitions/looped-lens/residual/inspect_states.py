"""Read decimal labels for any of three probes, or project states into full-vocabulary token IDs."""
import argparse
from pathlib import Path
import json
import sys

import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent),str(HERE.parent/'loop_probe')]
from compare import restore
from decode import logits
from nonlinear import read
from translate import translate
from merge import merge
from collect_data import VISITS
from retrieve import load_entry
from fit_map import head
from replay import tensor


@torch.no_grad()
def inspect(h,visit,model,cache=None):
    if h.ndim==1:
        h = h.unsqueeze(0)
    if h.ndim!=2 or not len(h) or h.shape[1]!=2304 or not h.is_floating_point() or not h.isfinite().all():
        raise ValueError('Expected [2304] or [N,2304] finite floating point input')
    if model not in ['translator','merge']:
        bank = restore(model)
        scores = (logits if model=='ridge' else read)(bank,h,visit)
        return dict(decimal_values=bank['values'][scores.topk(5).indices].tolist())
    if visit not in VISITS or cache is None:
        raise ValueError('Full vocabulary requires a supported visit and --cache')
    lens,bank = load_entry(cache)
    scale = tensor(cache/'norm.weight-0000000000.bin').float()
    w = head(cache)
    gain = json.loads((HERE/'dev.json').read_text())['gain']
    ids = []
    for batch in h.float().split(128):
        z = (scale*batch*torch.rsqrt(batch.square().mean(-1,keepdim=True)+1e-6)).bfloat16()
        scores = (translate(bank,batch,z,visit,gain) @ w.T).float()
        corrected = [lens.select(s) for s in scores]
        if model=='merge':
            original = [lens.select(s) for s in (z @ w.T).float()]
            corrected = [merge(a,b,lens.classes()) for a,b in zip(original,corrected)]
        ids.extend(corrected)
    return dict(token_ids=ids)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('file',type=Path,help='Local safetensors file containing h')
    p.add_argument('--visit',type=int,required=True)
    p.add_argument('--model',choices=['ridge','linear','nonlinear','translator','merge'],required=True)
    p.add_argument('--cache',type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(inspect(load_file(str(args.file))['h'],args.visit,args.model,args.cache)))
