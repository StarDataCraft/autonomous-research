"""Build cohort table: features at snapshot T, outcomes from snapshot T+3."""
import pickle,datetime,math,sys
import numpy as np,pandas as pd
from collections import Counter,defaultdict
D='../data/pk/%d.pkl'
H=3
bad=lambda d:d['label'].endswith(('OLD','ALT','ALTV','OLDOLD','OLD7','ALT2')) or d['disc']
def outcomes(snap,since,until):
    """for every cited label: list of (contributor) of dated users in (since,until]"""
    r=defaultdict(list)
    for u in snap:
        if u['kind']!='p' or u['date'] is None or not(since<u['date']<=until) or bad(u): continue
        for x in u['refs']: r[x].append((u['who'],u['sec'],u['mathbox'],u['date'],u['label']))
    return r
def build(T,H=H):
    A=pickle.load(open(D%T,'rb'));B=pickle.load(open(D%(T+H),'rb'))
    t1=datetime.date(T,12,31);t0=datetime.date(T-1,12,31);t2=datetime.date(T+H,12,31)
    fut=outcomes(B,t1,t2);early=outcomes(A,datetime.date(1900,1,1),t1)
    bykey={d['key']:d['label'] for d in B if d['kind']=='p' and not bad(d)};blabel={d['label']:d for d in B}
    P=[d for d in A if d['kind']=='p' and d['date']]
    old=[d for d in P if d['date']<=t0]
    # symbol statistics from theorems born before t0 / during the year
    df=Counter();dfn=Counter();pairs=Counter();big=Counter();uni=Counter()
    for d in old:
        cs=set(d['consts']);df.update(cs);L=sorted(cs)
        for i,a in enumerate(L):
            for b in L[i+1:]: pairs[a,b]+=1
        s=['^']+d['norm']
        big.update(zip(s,s[1:]));uni.update(s[:-1])
    new=[d for d in P if t0<d['date']<=t1]
    for d in new: dfn.update(set(d['consts']))
    V=len(set(b for _,b in big))+1;No=len(old)
    # contributor / section history: rate of external reuse of older theorems, by users dated <=t1
    au=defaultdict(lambda:[0,0]);se=defaultdict(lambda:[0,0])
    ext=lambda d,U:sum(1 for w in U.get(d['label'],[]) if w[0]!=d['who'])
    for d in old:
        y=ext(d,early)>0
        for q,k in((au,d['who']),(se,d['sec'])): q[k][0]+=y;q[k][1]+=1
    secnew=Counter(d['sec'] for d in new);secold=Counter(d['sec'] for d in old)
    base=sum(v[0] for v in au.values())/max(1,sum(v[1] for v in au.values()))
    rows=[]
    for d in new:
        if bad(d): continue
        lab=bykey.get(d['key'])
        how='key'
        if lab is None:
            lab=d['label'] if d['label'] in blabel else None;how='label' if lab else 'missing'
        fu=fut.get(lab,[]) if lab else []
        cs=set(d['consts']);L=sorted(cs)
        pr=[(a,b) for i,a in enumerate(L) for b in L[i+1:]]
        s=['^']+d['norm']
        bits=-sum(math.log2((big[a,b]+.1)/(uni[a]+.1*V)) for a,b in zip(s,s[1:]))
        fr=[df[c] for c in cs] or [No]
        gr=[math.log2((dfn[c]+1)/(df[c]+1)) for c in cs] or [0]
        e=early.get(d['label'],[])
        a=au[d['who']];q=se[d['sec']]
        rows.append(dict(T=T,label=d['label'],who=d['who'],date=d['date'].toordinal(),match=how,
          n_ext=sum(w[0]!=d['who'] for w in fu),n_all=len(fu),n_ext_sec=len({w[1] for w in fu if w[0]!=d['who']}),
          n_ext_users=len({w[0] for w in fu if w[0]!=d['who']}),
          e_ext=sum(w[0]!=d['who'] for w in e),e_own=sum(w[0]==d['who'] for w in e),
          S=d['S'],P=d['P'],nref=len(d['refs']),lU=d['lU'],lSu=math.log2(d['Su']),depth=d['depth'],
          bits=bits,bpt=bits/len(d['norm']),nhyp=len(d['hyps']),nv=d['nv'],ncon=len(cs),
          newpair=sum(pairs[p]==0 for p in pr),npair=len(pr),
          rare=math.log2(min(fr)+1),common=float(np.mean([math.log2(f+1) for f in fr])),
          grow_max=max(gr),grow_mean=float(np.mean(gr)),
          mathbox=int(d['mathbox'] is not None),pos=d['pos']/len(A),textbook=int(d['textbook']),clen=d['clen'],
          ded=int(d['st'][1:3]==['(','ph'] and '->' in d['st'][:5]),
          eq=int('=' in d['st'] and '->' not in d['st']),bi=int('<->' in d['st']),imp=int('->' in d['st']),
          au_rate=(a[0]+5*base)/(a[1]+5),au_n=math.log2(a[1]+1),se_rate=(q[0]+5*base)/(q[1]+5),
          se_new=math.log2(secnew[d['sec']]+1),se_old=math.log2(secold[d['sec']]+1),
          stmt=' '.join(d['norm'])))
    return rows
if __name__=='__main__':
    R=[]
    for T in range(2016,2024):
        r=build(T);R+=r
        f=pd.DataFrame(r);print(T,len(f),'Y=%.3f'%(f.n_ext>0).mean(),'any=%.3f'%(f.n_all>0).mean(),dict(f.match.value_counts()),'authors',f.who.nunique(),flush=True)
    f=pd.DataFrame(R)
    f['lP']=np.log2(f.P.clip(1));f['lS']=np.log2(f.S);f['I']=f.lP-f.lS;f['I0']=f.lU-f.lSu
    f['T0']=np.logaddexp2(f.lU,f.lSu)-np.log2(f.S+f.P)
    f['Y']=(f.n_ext>0).astype(int)
    f.to_pickle('../data/cohorts.pkl');f.drop(columns=['stmt']).to_csv('../results/cohorts.csv.gz',index=False)
