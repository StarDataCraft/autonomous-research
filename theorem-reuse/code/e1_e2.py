import pickle,json,datetime,warnings
import numpy as np,pandas as pd
from scipy.stats import spearmanr,rankdata
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm
warnings.filterwarnings('ignore')
rng=np.random.default_rng(0);R={}
# ---------- E1 retrospective on full latest snapshot
A=[d for d in pickle.load(open('../data/pk/2026.pkl','rb'))]
from collections import Counter
n=Counter()
for u in A:
    if u['kind']=='p':
        for x in u['refs']: n[x]+=1
P=[d for d in A if d['kind']=='p' and d['P']>0]
nn=np.array([n[d['label']] for d in P]);p=np.array([d['P'] for d in P]);s=np.array([d['S'] for d in P])
lU=np.array([d['lU'] for d in P]);lSu=np.log2([d['Su'] for d in P])
def e1(m,name):
    a,b,c=np.log2(nn[m]),np.log2(p[m]),np.log2(s[m]);u,v=lU[m],lSu[m]
    o={}
    for tag,g,q in(('wrapped',b,c),('unfolded',u,v)):
        obs=spearmanr(a+g,g-q)[0]
        null=[spearmanr(rng.permutation(a)+g,g-q)[0] for _ in range(500)]
        o[tag]=dict(rho_V_I=obs,null_mean=np.mean(null),null_lo=np.min(null),null_hi=np.max(null),
                    rho_n_I=spearmanr(a,g-q)[0],rho_n_num=spearmanr(a,g)[0],rho_n_den=spearmanr(a,q)[0])
    R['E1_'+name]=dict(N=int(m.sum()),**o);print(name,int(m.sum()),json.dumps(o,indent=0,default=float).replace('\n',' '))
print('share unused',np.mean(nn==0))
e1(nn>0,'cited');
mb=np.array([d['mathbox'] is None for d in P]);e1((nn>0)&mb,'cited_main')
al=np.array([spearmanr(nn,np.log2(p)-np.log2(s))[0],spearmanr(nn,lU-lSu)[0]]);print('incl. zeros rho(n,I),rho(n,I0)',al);R['E1_zeros']=al.tolist()
# ---------- E2
f=pd.read_pickle('../data/cohorts.pkl')
feats=['I','I0','T0','lP','lU','lS','lSu','bits','bpt','depth','nhyp','nv','ncon','newpair','rare','common','grow_max','grow_mean','mathbox','textbook','pos','au_rate','au_n','se_rate','se_new','se_old','e_ext','e_own']
tab=pd.DataFrame({k:[roc_auc_score(g.Y,g[k]) for _,g in f.groupby('T')] for k in feats},index=sorted(f['T'].unique())).T
tab['mean']=tab.mean(axis=1);print(tab.round(3).to_string());tab.to_csv('../results/e2_auc_by_cohort.csv')
def slope(f,ctrl,y='Y',boot=300,xs=('lP','lS')):
    X=f[list(xs)].copy()
    for c in ctrl: 
        if c in('T','who'): X=pd.concat([X,pd.get_dummies(f[c],prefix=c,drop_first=True).astype(float)],axis=1)
        else: X[c]=(f[c]-f[c].mean())/f[c].std()
    X=sm.add_constant(X.astype(float)).values;Y=f[y].values.astype(float)
    fam=sm.families.Binomial() if y=='Y' else sm.families.Poisson()
    def fit(w): 
        return sm.GLM(Y,X,family=fam,freq_weights=w).fit(maxiter=50).params[1:1+len(xs)]
    b=fit(np.ones(len(Y)));cl=f.who.astype('category').cat.codes.values;K=cl.max()+1;B=[]
    for _ in range(boot):
        w=rng.multinomial(K,np.ones(K)/K)[cl]
        try: B.append(fit(w.astype(float)+1e-9))
        except Exception: pass
    B=np.array(B);return {x:(round(float(b[i]),3),*np.round(np.percentile(B[:,i],[2.5,97.5]),3).tolist()) for i,x in enumerate(xs)}
f['whoT']=f.who
big=f.who.value_counts();f['who_']=f.who
g=f.copy()
R['E2']={}
for nm,c in(('cohort',['T']),('+mathbox,pos,section',['T','mathbox','pos','se_rate','se_new','au_rate']),):
    for y in('Y','n_ext'):
        q=slope(g,c,y);R['E2'][nm+'|'+y]=q;print(nm,y,q,flush=True)
top=g[g.who.isin(big[big>=50].index)]
for y in('Y','n_ext'):
    q=slope(top,['T','mathbox','pos','who'],y,boot=100);R['E2']['authorFE|'+y]=q;print('authorFE',len(top),y,q,flush=True)
q=slope(g,['T','mathbox','pos','se_rate','se_new','au_rate'],'Y',xs=('lU','lSu'));R['E2']['unfolded|Y']=q;print('unfolded',q)
json.dump(R,open('../results/e1_e2.json','w'),indent=1,default=float)
