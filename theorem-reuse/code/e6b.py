"""Mathlib: slopes, scaling, retrospective null; and like-for-like comparison with set.mm."""
import pickle,json
import numpy as np,pandas as pd
from irls import glm
from collections import Counter
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
f=pd.read_csv('../results/e6_mathlib.csv.gz');rng=np.random.default_rng(0);J={}
big=f.area.value_counts();ar=f.area.where(f.area.map(big)>300,'other')
X=pd.concat([pd.Series(1.,index=f.index,name='c'),f[['lP','lS','simp','auto','rare']],pd.get_dummies(f['T'],drop_first=True),pd.get_dummies(ar,drop_first=True)],axis=1).astype(float).values
cl=f.file.astype('category').cat.codes.values;K=cl.max()+1
for y,fam in(('Y','bin'),('n_ext','pois')):
    fit=lambda w:glm(X,f[y].values.astype(float),w,fam)[1:3]
    b=fit(np.ones(len(f)));bs=np.array([fit(rng.multinomial(K,np.ones(K)/K)[cl]+1e-9) for _ in range(300)])
    J[y]=dict(b=b.tolist(),ci=np.percentile(bs,[2.5,97.5],axis=0).T.tolist());print(y,'slopes per doubling lP,lS',J[y],flush=True)
f['b']=pd.cut(f.P,[0,4,8,16,32,64,128,256,1e9]).astype(str);f['val']=f.n_ext*(f.P-2).clip(0)
t=f.groupby('b').agg(m=('P','median'),N=('Y','size'),reused=('Y','mean'),n=('n_ext','mean'),value=('val','mean')).sort_values('m');print(t.round(3));t.to_csv('../results/e6_scaling.csv')
def auc(g,c): 
    return np.mean([roc_auc_score(q.Y,q[c]) for _,q in g.groupby('T') if 0<q.Y.sum()<len(q)])
ci=lambda c:np.percentile([auc(f.iloc[np.concatenate([G[i] for i in rng.integers(0,K,K)])],c) for _ in range(300)],[2.5,97.5]).round(3).tolist()
o=np.argsort(cl,kind='stable');G=np.split(o,np.cumsum(np.bincount(cl))[:-1])
J['auc']={c:[auc(f,c),*ci(c)] for c in('I','lP','lS')};print(J['auc'],flush=True)
# retrospective, library of 2026-12-24
A=pickle.load(open('../data/pk/ml_2026-12-24.pkl','rb'));last=lambda n:n.split('.')[-1]
c=Counter(last(x[0]) for x in A);L={last(x[0]):(len(x[5]),max(1,len(x[6]))) for x in A if x[1] and c[last(x[0])]==1 and '_' in last(x[0]) and len(last(x[0]))>=10}
n=Counter()
for u in A:
    for w in {q for tk in u[5]+u[6] for q in tk.split('.')}:
        if w in L and last(u[0])!=w: n[w]+=1
del A
q=np.array([(n[k],p,s) for k,(s,p) in L.items()],float);z=np.mean(q[:,0]==0);q=q[q[:,0]>0];N,P,S=np.log2(q).T
obs=spearmanr(N+P,P-S)[0];nl=[spearmanr(rng.permutation(N)+P,P-S)[0] for _ in range(200)]
J['retro']=dict(N=len(q),unused=z,rho_V_I=obs,null=[np.mean(nl),min(nl),max(nl)],rho_n_I=spearmanr(N,P-S)[0],rho_n_P=spearmanr(N,P)[0]);print(J['retro'])
json.dump(J,open('../results/e6.json','w'),indent=1,default=float)
