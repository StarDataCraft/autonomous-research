import json,numpy as np,pandas as pd,lightgbm as lgb,warnings
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
rng=np.random.default_rng(0);R={}
f=pd.read_pickle('../data/cohorts.pkl').reset_index(drop=True)
def auc(g,c,y='Y'): return np.mean([roc_auc_score(q[y],q[c]) for _,q in g.groupby('T') if 0<q[y].sum()<len(q)])
for nm,cl in(('contributor',f.who),('cohort x contributor',f['T'].astype(str)+f.who)):
    c=cl.astype('category').cat.codes.values;K=c.max()+1;G=[np.where(c==i)[0] for i in range(K)];bs=[]
    for _ in range(500):
        q=f.iloc[np.concatenate([G[i] for i in rng.integers(0,K,K)])];bs.append([auc(q,x) for x in('I','I0','lP','lS')])
    R['setmm_auc_ci '+nm]=dict(zip(('I','I0','lP','lS'),np.nanpercentile(bs,[2.5,97.5],axis=0).T.round(3).tolist()))
R['setmm_auc']={x:auc(f,x) for x in('I','I0','lP','lS')}
# within-stratum check: compare theorems of same contributor, cohort and section
f['st']=f['T'].astype(str)+f.who+f.sec.astype(str) if 'sec' in f else f['T'].astype(str)+f.who
num=den=0;r=[]
for x in('I','lP','lS'):
    w=s=0
    for _,q in f.groupby('st'):
        a,b=q.Y.sum(),len(q)-q.Y.sum()
        if a and b: s+=a*b*roc_auc_score(q.Y,q[x]);w+=a*b
    r.append(s/w)
R['setmm_within_contributor_cohort']=dict(zip(('I','lP','lS'),r))
# prospective share of theorems and value, top quintile by I
f['val']=f.n_ext*(f.P-1).clip(0);f['q']=f.groupby('T').I.transform(lambda x:pd.qcut(x.rank(method='first'),5,labels=False))
R['setmm_quintiles_of_I']=f.groupby('q').agg(reused=('Y','mean'),n=('n_ext','mean'),value=('val','mean')).round(3).to_dict('index')
m=pd.read_csv('../results/e6_mathlib.csv.gz').reset_index(drop=True);m['q']=m.groupby('T').I.transform(lambda x:pd.qcut(x.rank(method='first'),5,labels=False))
R['mathlib_quintiles_of_I']=m.groupby('q').agg(reused=('Y','mean'),n=('n_ext','mean')).round(3).to_dict('index')
# Mathlib: birth-only features, CV grouped by file (not forward-chained: outcome windows overlap)
m['area']=m.area.astype('category').cat.codes;c=['lP','lS','simp','auto','rare','area','I'];p=np.zeros(len(m))
for tr,te in GroupKFold(5).split(m,m.Y,m.file):
    p[te]=lgb.LGBMClassifier(n_estimators=200,learning_rate=.04,num_leaves=15,min_child_samples=50,verbose=-1,n_jobs=2,random_state=0).fit(m.loc[tr,c],m.Y[tr],categorical_feature=['area']).predict_proba(m.loc[te,c])[:,1]
m['p']=p;R['mathlib_birth_model_cv_auc']=auc(m,'p')
json.dump(R,open('../results/ci_extra.json','w'),indent=1,default=float);print(json.dumps(R,indent=1,default=float))
