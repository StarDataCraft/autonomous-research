import numpy as np
import pytest

from prl.blindspot import reference as R
from prl.blindspot.domains import DOMAINS, KINDS, bump, get_domain, misfit, sample_worlds
from prl.blindspot.kernel import Policy, simulate


@pytest.mark.parametrize("name", DOMAINS)
@pytest.mark.parametrize("base", ["balanced", "eig_model", "eig_total"])
def test_kernel_matches_independent_reference(name, base):
    dom = DOMAINS[name](8); pt = np.clip(dom.P[5] * .8 + .1, .01, .99)
    b = simulate(dom.P, dom.mid, np.repeat(pt[None], 3, 0), 40, Policy("p", base), [40], 7)
    for c in range(3):
        seq, y = b.seq[c].astype(int), b.y[c].astype(int); f = R.final_stats(dom.P, dom.mid, seq, y, pt)
        assert np.allclose(f.pop("pm"), b.pm[c, -1], atol=1e-10)
        for k, v in f.items():
            assert v == pytest.approx(b.stat(k)[c, -1], abs=1e-9)
        if base.startswith("eig"):
            for t in range(40):
                u = R.utility(dom.P, dom.mid, R.posterior(dom.P, dom.mid, seq[:t], y[:t])[0], base)
                assert u[seq[t]] >= u.max() - 1e-10


def test_balanced_is_balanced_and_replay_replays():
    dom = DOMAINS["retention"](6); pt = np.repeat(dom.P[:1], 5, 0)
    b = simulate(dom.P, dom.mid, pt, 60, Policy("b", "balanced"), [60], 1)
    assert (b.n[:, 0] == 3).all()
    r = simulate(dom.P, dom.mid, pt, 60, Policy("y", "replay", yoke_to="b"), [60], 2, b.seq)
    assert (r.seq == b.seq).all() and (r.y != b.y).any()


def test_outcome_frequencies_match_truth():
    dom = DOMAINS["discounting"](5); pt = np.linspace(.1, .9, dom.D)
    b = simulate(dom.P, dom.mid, np.repeat(pt[None], 4000, 0), 48, Policy("r", "random"), [48], 3)
    f = b.k[:, 0].sum(0) / b.n[:, 0].sum(0)
    assert np.abs(f - pt).max() < .025


def test_truncated_run_is_a_prefix_of_a_longer_run():
    dom = DOMAINS["retention"](6); pt = np.repeat(dom.P[3:4], 4, 0); p = Policy("e", "eig_model")
    a, b = (simulate(dom.P, dom.mid, pt, T, p, [30], 9) for T in (30, 50))
    assert (a.seq == b.seq[:, :30]).all() and np.array_equal(a.stats, b.stats)


def test_worlds_are_in_band_and_members_have_zero_misfit():
    dom = DOMAINS["psychometric"](10); ws = sample_worlds(dom, 3, np.random.default_rng(0), (.03, .1))
    assert [w["kind"] for w in ws] == [k for k in KINDS for _ in range(3)]
    assert all(.03 <= misfit(dom, w["p"]) <= .1 for w in ws)
    assert misfit(dom, dom.P[17]) == pytest.approx(0, abs=1e-12)
    assert np.allclose(bump(dom, dom.P[17], dom.coords[0], .1, 0), dom.P[17])


def test_bad_input_is_rejected():
    dom = DOMAINS["retention"](5)
    with pytest.raises(ValueError):
        simulate(dom.P, dom.mid, np.ones((1, dom.D)), 10, Policy("r", "random"), [10], 0)
    with pytest.raises(ValueError):
        simulate(dom.P, dom.mid, dom.P[:1], 10, Policy("y", "replay"), [10], 0)


def test_locked_domains_are_deterministic_and_cannot_refit():
    a, b = get_domain("psychometric#4"), get_domain("psychometric#4")
    assert a.P.shape == (3, 21) and (a.P == b.P).all() and list(a.mid) == [0, 1, 2]
    assert not np.allclose(a.P, get_domain("psychometric#5").P)
