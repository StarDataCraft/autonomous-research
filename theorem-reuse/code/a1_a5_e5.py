import pickle,json,datetime,re
import numpy as np,pandas as pd
from collections import defaultdict
from sklearn.metrics import roc_auc_score
from build import bad
f=pd.read_pickle('../data/cohorts.pkl').reset_index(drop=True);R={}
snap={}
def L(y):
    if y not in snap: snap.clear(); snap[y]=pickle.load(open('../data/pk/%d.pkl'%y,'rb'))
    return snap[y]
# A1 transitive reach
f['reach']=0
for T in range(2016,2024):
    B=L(T+3);t1=datetime.date(T,12,31);g=f[f['T']==T]
    A=None
    by={d['label'] for d in B};who=dict(zip(g.label,g.who));ids={l:i for i,l in enumerate(g.label) if l in by}
    mask=defaultdict(int);am=defaultdict(int)
    for l,i in ids.items(): am[who[l]]|=1<<i
    anc={};cnt=np.zeros(len(g),int)
    for d in B:
        m=0
        if d['kind']=='p':
            for x in d['refs']: m|=anc.get(x,0)
            if d['date'] and d['date']>t1 and not bad(d):
                q=m&~am.get(d['who'],0)
                while q:
                    b=q&-q;cnt[b.bit_length()-1]+=1;q^=b
        if d['label'] in ids: m|=1<<ids[d['label']]
        anc[d['label']]=m
    f.loc[g.index,'reach']=cnt
f['Yr']=(f.reach>0).astype(int);f['Yr5']=(f.reach>=5).astype(int)
a=lambda c,y:np.mean([roc_auc_score(q[y],q[c]) for _,q in f.groupby('T')])
R['A1']={y:{c:a(c,y) for c in('I','I0','lP','lS')} for y in('Yr','Yr5')};print('A1',f.Yr.mean(),pd.DataFrame(R['A1']).round(3).to_string())
r=f.groupby(pd.cut(f.P,[0,2,8,32,128,1e9])).reach.agg(['mean','median']);print(r)
# A5 celebrated
txt=open('../data/setmm/snap/set_2026.mm',encoding='latin-1').read()
cel=set()
for m in re.finditer(r'\$\(((?:(?!\$\)).)*?Metamath\s+100(?:(?!\$\)).)*?)\$\)\s+(\S+)\s+\$p',txt,re.S): cel.add(m.group(2))
A=L(2026)
n=defaultdict(int)
for u in A:
    if u['kind']=='p':
        for x in u['refs']: n[x]+=1
Q=pd.DataFrame([dict(label=d['label'],P=d['P'],S=d['S'],lU=d['lU'],lSu=np.log2(d['Su']),n=n[d['label']],tb=int(d['textbook']),cel=int(d['label'] in cel)) for d in A if d['kind']=='p' and d['P']>0 and not bad(d)])
Q['I']=np.log2(Q.P/Q.S);Q['I0']=Q.lU-Q.lSu;Q['lP']=np.log2(Q.P);Q['mlS']=-np.log2(Q.S);Q['top']=(Q.n>=Q.n.quantile(.98)).astype(int)
print('celebrated',Q.cel.sum(),'textbook',Q.tb.sum(),'cel examples',Q[Q.cel==1].label.head(8).tolist())
R['A5']={y:{c:roc_auc_score(Q[y],Q[c]) for c in('I','I0','lP','mlS','n')} for y in('cel','tb','top')};print(pd.DataFrame(R['A5']).round(3).to_string())
print('reuse of celebrated',Q[Q.cel==1].n.describe().to_dict(),'overlap cel & top',int((Q.cel&Q.top).sum()));R['A5n']=dict(cel=int(Q.cel.sum()),median_n_cel=float(Q[Q.cel==1].n.median()),overlap=int((Q.cel&Q.top).sum()),unused_cel=float((Q[Q.cel==1].n==0).mean()),unused_all=float((Q.n==0).mean()))
rng=np.random.default_rng(0);c1=Q[Q.cel==1];c0=Q[Q.cel==0];bs=[]
for _ in range(300):
    q=pd.concat([c1.sample(len(c1),replace=True,random_state=int(rng.integers(1e9))),c0.sample(4000,random_state=int(rng.integers(1e9)))]);bs.append((roc_auc_score(q.cel,q.I),roc_auc_score(q.cel,q.I0)))
R['A5ci']=np.percentile(bs,[2.5,97.5],axis=0).tolist();print('CI cel I,I0',R['A5ci'])
# E5 hindsight equivalence
P=pd.read_pickle('../data/pred.pkl')
key={d['key']:d['label'] for d in A if d['kind']=='p' and not bad(d)};lab={d['label'] for d in A}
kk={}
for T in range(2019,2023):
    for d in L(T):
        if d['kind']=='p': kk[T,d['label']]=key.get(d['key']) or (d['label'] if d['label'] in lab else None)
A=L(2026);users=defaultdict(list)
for u in A:
    if u['kind']=='p' and u['date'] and not bad(u):
        for x in u['refs']: users[x].append((u['date'].toordinal(),u['who']))
g=f[f['T'].between(2019,2022)].copy();taus=[1,3,6,9,12,18,24];rows=[]
for i,d in g.iterrows():
    l=kk.get((d['T'],d.label));us=[(t-d.date,w!=d.who) for t,w in users.get(l,[]) if t>=d.date]
    r=dict(i=i,Y2=int(any(e and 730<t<=1461 for t,e in us)))
    for x in taus: r['x%d'%x]=sum(e and t<=x*30.44 for t,e in us);r['a%d'%x]=sum(t<=x*30.44 for t,e in us)
    rows.append(r)
h=pd.DataFrame(rows).set_index('i');h['T']=g['T'];h['who']=g.who
for k in('context+intrinsic','intrinsic (stmt+proof)','P only'): h[k]=P.loc[h.index,k]
ea=lambda q,c:np.mean([roc_auc_score(x.Y2,x[c]) for _,x in q.groupby('T') if 0<x.Y2.sum()<len(x)])
cols=['context+intrinsic','intrinsic (stmt+proof)','P only']+['x%d'%x for x in taus]+['a%d'%x for x in taus]
for x in taus: h['c%d'%x]=h['x%d'%x]*1000+h['a%d'%x]
cols+=['c%d'%x for x in taus]
cl=(h['T'].astype(str)+h.who).astype('category').cat.codes.values;K=cl.max()+1;G=[np.where(cl==i)[0] for i in range(K)];B=[]
for _ in range(200):
    q=h.iloc[np.concatenate([G[i] for i in rng.integers(0,K,K)])];B.append([ea(q,c) for c in cols])
lo,hi=np.percentile(B,[2.5,97.5],axis=0)
r=pd.DataFrame(dict(auc=[ea(h,c) for c in cols],lo=lo,hi=hi),index=cols);print('E5 base',h.Y2.mean(),len(h));print(r.round(3).to_string());r.to_csv('../results/e5_hindsight.csv')
json.dump(R,open('../results/a1_a5.json','w'),indent=1,default=float)
