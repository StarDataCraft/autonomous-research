"""Minimal demonstration: one shared error, two ways to spend 200 trials."""
import numpy as np

from .blindspot.domains import bump, get_domain, misfit
from .blindspot.kernel import Policy, simulate


def main():
    dom = get_domain("retention"); T, N = 200, 1500
    base = dom.P[dom.P.shape[0] // 4]                                 # a perfectly ordinary power-law forgetter
    truth = bump(dom, base, dom.coords[13], .1, 2.5)                   # ...plus a memory boost at middle delays
    r = np.random.default_rng(0); null = dom.P[r.integers(len(dom.P), size=4000)]
    print(f"Both rivals (power, exponential) are wrong: misfit {misfit(dom, truth):.3f} nats per evenly spread trial\n")
    print(f"{'how trials are chosen':34}{'conditions':>11}{'error noticed':>15}{'confident in a':>16}{'confident and':>15}")
    print(f"{'':34}{'used':>11}{'':>15}{'wrong rival':>16}{'no alarm':>15}")
    for name, p in (("evenly spread", Policy("b", "balanced")), ("information gain between rivals", Policy("e", "eig_model")),
                    ("information gain + 25% coverage", Policy("m", "eig_model", .25, "balanced"))):
        thr = np.quantile(simulate(dom.P, dom.mid, null, T, p, [T], 1).stat("glr"), .95)
        b = simulate(dom.P, dom.mid, np.repeat(truth[None], N, 0), T, p, [T], 2)
        hit = b.stat("glr")[:, 0] > thr; sure = b.pm[:, 0].max(1) >= .95
        print(f"{name:34}{(b.n[:, 0] > 0).sum(1).mean():>11.1f}{hit.mean():>15.0%}{sure.mean():>16.0%}{(sure & ~hit).mean():>15.0%}")
    print("\nOne hand-picked world, for illustration only. The evidence is in results/.")
