"""Independent checks of the parser and headline numbers by different code paths."""
import re,pickle,random,sys,json
import numpy as np,pandas as pd
sys.argv=['x']
src=open('a6_fragments.py').read().split("rows=[]")[0];exec(src)
A=pickle.load(open('../data/pk/2020.pkl','rb'));path='../data/setmm/snap/set_2020.mm'
# 1 essential-step count from full stack execution vs counting decoder
labs={d['label'] for d in A if d['kind']=='p'};T=trees(path,labs)
bad_=[d['label'] for d in A if d['label'] in T and len(T[d['label']])!=d['P']];print('proofs executed',len(T),'P mismatches',len(bad_))
# 2 citation counts by plain regex on proof label blocks
t=re.sub(r'\$\(.*?\$\)',' ',open(path,encoding='latin-1').read(),flags=re.S)
from collections import Counter
c=Counter()
for b in re.findall(r'\$=\s*\(([^)]*)\)',t): c.update(set(b.split()))
n=Counter(x for d in A if d['kind']=='p' for x in d['refs'])
S=[d['label'] for d in A if d['kind']=='p'];print('citation-count mismatches',sum(c[x]!=n[x] for x in S),'of',len(S))
# 3 headline AUC recomputed by direct pair counting for one cohort
f=pd.read_csv('../results/cohorts.csv.gz')
for T0 in(2018,2021):
    q=f[f['T']==T0];p=q[q.n_ext>0];z=q[q.n_ext==0];r=(p.P/p.S).values[:,None];s=(z.P/z.S).values[None]
    print(T0,'AUC(I) pairs',((r>s).mean()+.5*(r==s).mean()).round(4))
# 4 five random cohort theorems with their external users, for reading by eye
g=f[(f['T']==2021)&(f.n_ext>0)].sample(3,random_state=1);B=pickle.load(open('../data/pk/2024.pkl','rb'));w={d['label']:d for d in B}
for l,who,k in zip(g.label,g.who,g.n_ext): print(l,who,k,[(u['label'],u['who'],str(u['date'])) for u in B if u['kind']=='p' and l in u['refs'] and u['date'].year>2021 and u['who']!=who][:3])
v=pd.read_csv('../results/a6b_fragments.csv.gz');fc=pd.read_pickle('../data/cohorts.pkl');fc=fc[fc['T'].isin(v['T'].unique())]
from irls import glm
R={}
for nm,x,y,cl in(('unnamed_inlined',v.k,v.n,v['T'].astype(str)+v.who),('named',fc.P,fc.n_ext,fc['T'].astype(str)+fc.who)):
    m=((x>=6)&(x<=32)).values;X=np.c_[np.ones(m.sum()),np.log(x[m])];y=y[m].values.astype(float);cc=cl[m].astype('category').cat.codes.values;K=cc.max()+1
    b=[-glm(X,y,rng.multinomial(K,np.ones(K)/K)[cc]+1e-9)[1] for _ in range(300)];R[nm]=[-glm(X,y)[1],*np.percentile(b,[2.5,97.5])]
print('beta 6-32',R);json.dump(R,open('../results/a6_tail.json','w'),default=float)
