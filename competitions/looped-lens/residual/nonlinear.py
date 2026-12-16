"""Offline arithmetic probe. Each call uses just one hidden state per example."""
import torch
import torch.nn.functional as F

SEEDS = [17,31,53]


def features(h, center):
    return 48*F.normalize(F.normalize(h.float(),dim=-1)-center,dim=-1)


def read(bank,h,visit,seed=None):
    if h.ndim<1 or h.shape[-1]!=2304 or not h.is_floating_point() or not h.isfinite().all():
        raise ValueError('Expected finite floating-point states of width 2304')
    prefix = f'v{visit}.'
    if prefix+'center' not in bank or (seed is not None and seed not in SEEDS):
        raise ValueError('Unsupported visit or seed')
    x = features(h,bank[prefix+'center'].to(h.device))
    predictions = []
    for s in SEEDS if seed is None else [seed]:
        def affine(inp,i):
            key = prefix+str(s)+f'.{i}.'
            return F.linear(inp,*(bank[key+t].to(x) for t in ['weight','bias']))
        hidden = affine(x,0)
        predictions.append(affine(hidden if 'linear' in bank else F.gelu(hidden),2))
    return torch.stack(predictions).mean(0)
