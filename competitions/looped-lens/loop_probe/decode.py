"""Small offline reader for the exported visit-specific linear probes."""
import argparse
from pathlib import Path
import torch
from safetensors.torch import load_file

DEFAULT = Path(__file__).resolve().parent/'probes.safetensors'


def logits(weights, h, visit):
    """Use only the state entering one visit at the read position."""
    key = f'v{visit}'
    if key+'.weight' not in weights:
        raise ValueError('No probe for this visit')
    if h.shape[-1] != 2304 or not h.is_floating_point():
        raise ValueError('Expected a floating-point state of width 2304')
    if not torch.isfinite(h).all():
        raise ValueError('Non-finite state')
    x = torch.nn.functional.normalize(h.float(),dim=-1)
    return torch.nn.functional.linear(x,weights[key+'.weight'].to(x.device),
                                      weights[key+'.bias'].to(x.device))


def predict(weights, h, visit, k=5):
    """Return decimal labels ordered by ridge score. These are not token IDs."""
    if not 1 <= k <= len(weights['values']):
        raise ValueError('k outside the fitted vocabulary')
    ranks = logits(weights,h,visit).topk(k,dim=-1).indices
    return weights['values'].to(ranks.device)[ranks]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('states',help='Safetensors file with a floating-point tensor named h')
    parser.add_argument('--visit',required=True,type=int)
    parser.add_argument('--weights',default=str(DEFAULT))
    parser.add_argument('--k',default=5,type=int)
    args = parser.parse_args()
    print(predict(load_file(args.weights),load_file(args.states)['h'],args.visit,args.k).tolist())
