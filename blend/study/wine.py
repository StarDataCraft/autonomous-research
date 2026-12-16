"""Secondary check. Run with OMP_NUM_THREADS=1 python wine.py [cache-directory]."""
from pathlib import Path
import sys
import csv
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from transfer import SOURCES, data, splits, evaluate

def followup(name, cache):
    x, y, groups = data(name, cache)
    size = np.bincount(groups)
    errors = []
    print(name, len(y), len(size), 'groups')
    for seed in [7,17,27]:
        stats, records = evaluate(x, y, groups, seed, True)
        fold, _, a, b, w = records.T
        boosted = np.zeros(len(y))
        for k,(train,test) in enumerate(splits(groups,5,seed,True)):
            assert np.all(fold[test] == k)
            model = HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,
                      learning_rate=0.1,early_stopping=False,random_state=7)
            boosted[test] = model.fit(x[train], y[train]).predict(x[test])
        preds = np.array([a,b,(a+b)/2,w*a+(1-w)*b,boosted])
        loss = (preds-y)**2
        errors.append(np.stack([np.bincount(groups, weights=e) for e in loss]))
        row = np.sqrt(loss.mean(axis=1))
        if name == 'wine-red':
            with open('scores.csv') as f:
                old = next(s for s in csv.DictReader(f) if s['dataset']==name and
                           s['split']=='group' and s['seed']==str(seed))
            np.testing.assert_allclose(row[:4], [float(old[k]) for k in
                                      ('ridge','trees','equal','nested')], atol=1e-10,rtol=0)
        print(seed, row, flush=True)
    errors = np.array(errors)
    scores = np.sqrt(errors.sum(axis=2)/len(y))
    avg = scores.mean(axis=0)
    print('mean',avg,'nested gain vs best single of original pair %.4f%%' %
          (100*(1-avg[3]/min(avg[:2]))),'wins',sum(scores[:,3]<scores[:,:2].min(axis=1)))
    rng = np.random.default_rng(727)
    samples = []
    for _ in range(100):
        draws = rng.integers(0,len(size),size=(40,len(size)))
        counts = np.stack([np.bincount(d,minlength=len(size)) for d in draws])
        sums = errors @ counts.T
        samples.append(np.sqrt(sums / (counts @ size)).mean(axis=0))
    boot = np.concatenate(samples,axis=1)
    for i,j,label in [(3,1,'nested - trees'),(3,2,'nested - equal'),(4,3,'boosted - nested')]:
        print(label, 'delta %.6f'% (avg[i]-avg[j]), '95% resampling range',
              np.quantile(boot[i]-boot[j], [.025,.975]),flush=True)

if __name__=='__main__':
    cache = Path(sys.argv[1]) if len(sys.argv)>1 else Path('.cache')
    cache.mkdir(exist_ok=True,parents=True)
    url, _, digest = SOURCES['wine-red']
    SOURCES['wine-white'] = (url,'winequality-white.csv',digest)
    print('Order: Ridge, Extra Trees, Equal, Nested, Boosted')
    for name in ('wine-red','wine-white'):
        followup(name,cache)
