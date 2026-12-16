"""Stateless single-visit translation into the input space of the frozen vocabulary head."""
import torch
import torch.nn.functional as F


def features(x,center):
    return F.normalize(F.normalize(x.float(),dim=-1)-center,dim=-1)


def translate(bank,h,normalized,visit,gain):
    if h.shape!=normalized.shape or h.shape[-1]!=2304 or not h.is_floating_point():
        raise ValueError('Expected matching hidden and normalized states of width 2304')
    if not gain:
        return normalized
    def param(name):
        return bank[f'v{visit}.{name}'].to(device=h.device,dtype=torch.float32)
    coeff = features(h,param('mean')) @ param('encoder')
    delta = coeff @ bank['basis'].to(device=h.device,dtype=torch.float32)
    return (normalized.float()+gain*delta).to(normalized.dtype)
