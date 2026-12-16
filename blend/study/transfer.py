"""Reproduce from this folder with python transfer.py [cache-directory]."""
import csv
import hashlib
import io
from pathlib import Path
import sys
import urllib.request
import zipfile

import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SOURCES = {
    'yacht': ('243/yacht+hydrodynamics', 'yacht_hydrodynamics.data',
              'aa52b68f88c4bb552187a53ef4c5753fa178f6a36035a3771c5bc04e078487ac'),
    'airfoil': ('291/airfoil+self+noise', 'airfoil_self_noise.dat',
                '5c7767ba53ad827d3f48ba1eb9434117f4892df8f10bc4c99e118a9e8a7ae07c'),
    'wine-red': ('186/wine+quality', 'winequality-red.csv',
                 '3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4'),
}

def data(name, cache):
    source, member, digest = SOURCES[name]
    path = cache / (source.split('/')[0]+'.zip')
    if not path.exists():
        url = 'https://archive.ics.uci.edu/static/public/'+source+'.zip'
        with urllib.request.urlopen(url, timeout=45) as response:
            raw = response.read()
    else:
        raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f'Archive changed for {name}. Review before using.')
    if not path.exists():
        path.write_bytes(raw)
    with zipfile.ZipFile(io.BytesIO(raw)) as z, z.open(member) as stream:
        arr = np.loadtxt(stream, **({'delimiter':';','skiprows':1} if name.startswith('wine-') else {}))
    x, y = arr[:, :-1], arr[:, -1]
    keys = {'yacht': x[:, :-1], 'airfoil': x[:, 1:], 'wine-red': x, 'wine-white': x}[name]
    groups = np.unique(keys, axis=0, return_inverse=True)[1].reshape(-1)
    return x, y, groups

def splits(groups, k, seed, grouped):
    cv = (GroupKFold if grouped else KFold)(k, shuffle=True, random_state=seed)
    seen = np.zeros(len(groups), dtype=int)
    for train, test in cv.split(groups, groups=groups if grouped else None):
        assert not np.intersect1d(train, test).size
        if grouped:
            assert not np.intersect1d(groups[train], groups[test]).size
        seen[test] += 1
        yield train, test
    assert np.all(seen == 1)

def pair(x, y, train, test):
    models = [make_pipeline(StandardScaler(), Ridge(alpha=20)),
              ExtraTreesRegressor(n_estimators=64, random_state=7, n_jobs=2)]
    return np.array([m.fit(x[train], y[train]).predict(x[test]) for m in models])

def weight(pred, y):
    a, b = pred
    d = a-b
    return float(np.clip(d @ (y-b) / (d @ d), 0, 1)) if d @ d else 0.5

def evaluate(x, y, groups, seed, grouped):
    folds = np.zeros(len(y), dtype=int)
    base = np.zeros((2,len(y)))
    weights = np.zeros(len(y))
    for k, (tr, te) in enumerate(splits(groups, 5, seed, grouped)):
        inner = np.zeros((2,len(tr)))
        for i, j in splits(groups[tr], 4, seed, grouped):
            inner[:,j] = pair(x, y, tr[i], tr[j])
        weights[te] = weight(inner, y[tr])
        base[:,te] = pair(x, y, tr, te)
        folds[te] = k
    shortcut = np.zeros(len(y))
    for k in range(5):
        mask = folds != k
        shortcut[~mask] = weight(base[:,mask], y[mask])
    a,b = base
    models = {'ridge':a, 'trees':b, 'equal':(a+b)/2,
              'nested':weights*a+(1-weights)*b,
              'shortcut':shortcut*a+(1-shortcut)*b}
    stats = {k:float(np.sqrt(np.mean((p-y)**2))) for k,p in models.items()}
    stats['mean_weight_a'] = float(weights.mean())
    rows = np.column_stack([folds, y, a, b, weights])
    return stats, rows

def main(cache):
    cache.mkdir(exist_ok=True,parents=True)
    print('sklearn', sklearn.__version__, 'numpy', np.__version__, flush=True)
    records = []
    for name in SOURCES:
        x,y,g = data(name,cache)
        print(name,len(y),len(set(g)),flush=True)
        for grouped in (False,True):
            stats = []
            for seed in (7,17,27):
                scores, preds = evaluate(x,y,g,seed,grouped)
                if grouped and seed == 7 and name == 'yacht':
                    np.savetxt('yacht.csv',preds,fmt=['%d']+['%.16g']*4,
                               header='fold,y,a,b,w',comments='',delimiter=',')
                records.append(dict(dataset=name, split='group' if grouped else 'row',
                                    seed=seed, n=len(y), groups=len(set(g)), **scores))
                stats.append(scores)
                with open('scores.csv','w',newline='') as out:
                    writer = csv.DictWriter(out,fieldnames=records[0].keys(),lineterminator='\n')
                    writer.writeheader()
                    writer.writerows(records)
            means = {k:np.mean([s[k] for s in stats]) for k in stats[0]}
            gain = 1 - means['nested']/min(means['ridge'],means['trees'])
            wins = sum(s['nested']<min(s['ridge'],s['trees']) for s in stats)
            print('group' if grouped else 'row', {k:round(float(v),5) for k,v in means.items()},
                  'gain %.3f%%'%(gain*100), 'wins', wins, flush=True)

if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path('.cache'))
