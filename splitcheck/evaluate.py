"""Cross-check browser engine against independent Python sets on UCI data."""
import sys
import json
import csv
import subprocess
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'blend' / 'study'))
from transfer import SOURCES, data, splits, pair

cache=Path(sys.argv[1]) if len(sys.argv)>1 else Path('../blend/study/.cache')
cache.mkdir(exist_ok=True,parents=True)
out=[]
for name in SOURCES:
    x,y,group=data(name,cache)
    repaired=None
    for seed in (7,17,27):
        fold=np.empty(len(group),int)
        for k, (_,test) in enumerate(splits(group,5,seed,False)):
            fold[test]=k
        payload='fold,group\n'+''.join(f'{f},{g}\n' for f,g in zip(fold,group))
        result=json.loads(subprocess.check_output(['node','audit.cjs'],input=payload,text=True))
        if name=='airfoil' and seed==7:
            Path('example.csv').write_text(payload)
        old=defaultdict(set)
        new=defaultdict(set)
        for i,(row,was,hit,target) in enumerate(result['assignment']):
            assert i+1==row and was==fold[i]
            old[group[i]].add(was)
            new[group[i]].add(target)
        assert all(len(v)==1 for v in new.values())
        hits=sum(len(old[g])>1 for g in group)
        assert result['summary']['exposed']==hits
        assert result['summary']['shared']==sum(len(s)>1 for s in old.values())
        target=np.array([r[3] for r in result['assignment']])
        if repaired is None:
            repaired=target
        np.testing.assert_array_equal(target,repaired)
        assert set(target)==set(range(5))
        out.append([name,seed,len(y),len(new),result['summary']['shared'],hits,0,
                    min(Counter(target).values()),max(Counter(target).values())])
    # A single deterministic partition for each dataset, independent of original folds.
    pred=np.zeros((2,len(y)))
    for k in range(5):
        tr,te=np.where(repaired!=k)[0],np.where(repaired==k)[0]
        assert not np.intersect1d(group[tr],group[te]).size
        pred[:,te]=pair(x,y,tr,te)
    print(name, 'RMSE after deterministic regrouping (Ridge, Extra Trees)',
          np.sqrt(np.mean((pred-y)**2,axis=1)))
with open('evaluation.csv','w',newline='') as f:
    writer=csv.writer(f,lineterminator='\n')
    writer.writerow(['dataset','seed','n','groups','shared_before','exposed_before',
                     'exposed_after','min_fold','max_fold'])
    writer.writerows(out)
