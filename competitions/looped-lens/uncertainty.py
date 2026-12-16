"""Paired stratified resampling from the four joint outcome counts."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def summarize(data):
    method = data['selected']
    outcomes = data['paired'][method]
    rng = np.random.default_rng(20261216)
    draws = []
    changes = {}
    for family, table in outcomes.items():
        g, l, b, z = [table[k] for k in ['gains', 'losses', 'both', 'neither']]
        n = g + l + b + z
        assert data['counts']['plain'][family] == [l + b, n]
        assert data['counts'][method][family] == [g + b, n]
        # Sampling joint categories is equivalent to resampling paired rows.
        reps = rng.multinomial(n, np.array([g, l, b+z]) / n, size=10000)
        changes[family] = (g-l)/n
        draws.append((reps[:, 0] - reps[:, 1])/n)
    delta = float(np.mean(list(changes.values())))
    assert abs(delta - (data['macro'][method] - data['macro']['plain'])) < 1e-10
    lo, hi = np.quantile(np.mean(draws, axis=0), [0.025, 0.975]).tolist()
    omitted = {k:float(np.mean([v for j,v in changes.items() if j != k])) for k in changes}
    return {'method':method, 'macro_delta':delta, 'paired_bootstrap_95':[lo, hi],
            'family_delta':changes, 'omit_one_family_delta':omitted,
            'advance':delta > 0 and lo > 0, 'seed':20261216, 'replicates':10000}


if __name__ == '__main__':
    summary = summarize(json.loads((ROOT / 'fresh.json').read_text()))
    print(json.dumps(summary, indent=2))
    (ROOT / 'uncertainty.json').write_text(json.dumps(summary, indent=2) + '\n')
