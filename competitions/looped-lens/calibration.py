"""Per-visit unsupervised shifts and low-rank projections, with no prompt features."""
import torch
from torch.nn.functional import normalize

METHODS = ('plain', 'direct', 'centered', 'centered_direct', 'deflated')


def fit(samples):
    """One visit only. Sample rows are not retained."""
    assert samples.ndim == 2 and samples.shape[0] > 3
    unit = normalize(samples.double(), dim=-1)
    mean = unit.mean(0)
    delta = unit - mean
    # The reference set is much smaller than the model width.
    eigenvalues, vectors = torch.linalg.eigh(delta @ delta.T)
    if eigenvalues[-3] <= 1e-12:
        raise ValueError('Reference set is rank deficient')
    axes = normalize(vectors[:, -3:].T @ delta, dim=-1)
    return mean.float(), axes.float()


def transform(method, h, mean, axes):
    if method not in METHODS:
        raise ValueError(method)
    if method in ('plain', 'direct'):
        return h
    centered = normalize(h.float(), dim=-1) - mean
    if method == 'deflated':
        centered = centered - (centered @ axes.T) @ axes
    return centered.to(h.dtype)


def use_norm(method):
    return method not in ('direct', 'centered_direct')
