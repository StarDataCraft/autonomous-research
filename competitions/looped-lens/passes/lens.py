"""Single-visit readout. No dependence on prompt text, teacher, or any other visit."""
import torch
import torch.nn.functional as F


def unit(h):
    return F.normalize(h.float(),dim=-1)


def adapt(h,normalized,bank,visit):
    if h.shape!=normalized.shape or h.shape[-1]!=2304 or not h.is_floating_point():
        raise ValueError('Expected matching floating states of width 2304')
    if not h.isfinite().all() or not normalized.isfinite().all():
        raise ValueError('Non-finite state')
    def get(key):
        return bank[f'v{visit}.{key}'].to(device=h.device,dtype=torch.float32)
    coeff=(unit(h)-get('center'))@get('encoder')+get('bias')
    return (normalized.float()+coeff@get('basis')).to(normalized.dtype)
