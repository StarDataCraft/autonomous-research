"""A6: unnamed proof fragments ("virtual lemmas") vs named lemmas: reuse as a function of size k.
A fragment = connected set of k essential steps of a proof tree, labels + child positions. It recurs in a proof if the same labelled
tree embeds at some step. Run with an argument (A6b) to first inline every lemma born after t0, undoing the depletion of recurrent fragments by naming."""
import re,sys,pickle,datetime,json
import numpy as np,pandas as pd
from collections import defaultdict
from build import bad
STEP=re.compile(r'([U-Y]*)([A-T])|(Z)');RC=re.compile(r'\S+')
def trees(path,want):
    """label -> list of (reflabel,[child node ids or -1 for hypothesis]) for wanted theorems; nodes in RPN order (shared subproofs are one node)"""
    txt=open(path,encoding='latin-1').read();it=RC.finditer(txt)
    scope=[];eh=[];fh=[];var=set();info={};out={};lab=None
    def until(e):
        r=[]
        for m in it:
            t=m.group()
            if t==e: return r
            if t=='$(':
                for m in it:
                    if m.group()=='$)': break
                continue
            r.append(t)
    for m in it:
        t=m.group()
        if t=='$(':
            for m in it:
                if m.group()=='$)': break
        elif t=='${': scope.append((len(eh),len(fh)))
        elif t=='$}': a,b=scope.pop();del eh[a:];del fh[b:]
        elif t in('$c','$d'): until('$.')
        elif t=='$v': var.update(until('$.'))
        elif t=='$f': fh.append(until('$.')[1]);info[lab]=(0,0,False)
        elif t=='$e': eh.append(until('$.'))
        elif t in('$a','$p'):
            st=until('$.') if t=='$a' else until('$=');pf=None if t=='$a' else until('$.')
            vs={x for x in st if x in var}
            for e in eh: vs.update(x for x in e if x in var)
            nf=sum(v in vs for v in fh);ne=len(eh);info[lab]=(nf,ne,st[0]=='|-')
            if pf and lab in want and pf[0]=='(':
                k=pf.index(')');Ls=pf[1:k];M=nf+ne;stack=[];saved=[];nodes=[];ok=True
                for u,a,z in STEP.findall(''.join(pf[k+1:])):
                    if z: saved.append(stack[-1]);continue
                    n=0
                    for ch in u:n=n*5+ord(ch)-84
                    n=n*20+ord(a)-64
                    if n<=M: stack.append(-(2+n-nf-1) if n>nf else -1);continue
                    n-=M+1
                    if n<len(Ls):
                        F,E,ess=info[Ls[n]]
                        q=F+E
                        ch=stack[len(stack)-E:] if E else []
                        if q: del stack[len(stack)-q:]
                        if ess: nodes.append((Ls[n],ch));stack.append(len(nodes)-1)
                        else: stack.append(-1)
                    else: stack.append(saved[n-len(Ls)])
                assert len(stack)==1,lab
                out[lab]=nodes
        else: lab=t
    return out
rng=np.random.default_rng(1)
def inline(ns,lib):
    """replace each cited label in lib by its own proof tree (one level)"""
    out=[];mp={}
    def add(x,ch): out.append((x,ch));return len(out)-1
    for i,(x,ch) in enumerate(ns):
        c=[mp[v] if v>=0 else v for v in ch]
        if x in lib and lib[x]:
            m2={}
            for j,(y,c2) in enumerate(lib[x]):
                q=[m2[v] if v>=0 else (c[-v-2] if v<=-2 else -1) for v in c2]
                m2[j]=add(y,q)
            mp[i]=m2[len(lib[x])-1]
        else: mp[i]=add(x,c)
    return out
INL=len(sys.argv)>1
def grow(nodes,r,k):
    fr={r};cand=[(r,i,c) for i,c in enumerate(nodes[r][1]) if c>=0]
    while len(fr)<k and cand:
        j=rng.integers(len(cand));p,i,c=cand.pop(j)
        if c in fr: continue
        fr.add(c);cand+=[(c,i2,c2) for i2,c2 in enumerate(nodes[c][1]) if c2>=0]
    if len(fr)<k: return None
    def enc(v): return (nodes[v][0],tuple((i,enc(c)) for i,c in enumerate(nodes[v][1]) if c in fr))
    return enc(r)
def size(t): return 1+sum(size(c) for _,c in t[1])
def match(nodes,v,t):
    if v<0 or nodes[v][0]!=t[0]: return False
    ch=nodes[v][1]
    return all(i<len(ch) and match(nodes,ch[i],c) for i,c in t[1])
rows=[]
Ks=[1,2,3,4,6,8,12,16,24,32]
for T in (2016,2018,2020,2022,2023):
    A=pickle.load(open('../data/pk/%d.pkl'%T,'rb'));B=pickle.load(open('../data/pk/%d.pkl'%(T+3),'rb'))
    t0,t1=datetime.date(T-1,12,31),datetime.date(T,12,31)
    src={d['label']:d['who'] for d in A if d['kind']=='p' and d['date'] and t0<d['date']<=t1 and not bad(d)}
    tgt={d['label']:d['who'] for d in B if d['kind']=='p' and d['date'] and d['date']>t1 and not bad(d)}
    allnew={d['label'] for d in B if d['kind']=='p' and d['date'] and d['date']>t0}|set(src)
    TA=trees('../data/setmm/snap/set_%d.mm'%T,allnew);TB=trees('../data/setmm/snap/set_%d.mm'%(T+3),allnew)
    if INL: TA={l:inline(TA[l],TA) for l in src if l in TA};TB={l:inline(TB[l],TB) for l in tgt if l in TB}
    else: TA={l:TA[l] for l in src if l in TA};TB={l:TB[l] for l in tgt if l in TB}
    occ=defaultdict(list)
    for l,ns in TB.items():
        for i,(x,_) in enumerate(ns): occ[x].append((l,i))
    LB=[l for l in TA if TA[l]]
    for k in Ks:
        got=0;tries=0
        while got<1500 and tries<60000:
            tries+=1
            l=LB[rng.integers(len(LB))];ns=TA[l]
            if len(ns)<k: continue
            t=grow(ns,int(rng.integers(len(ns))),k)
            if t is None: continue
            if size(t)!=k: continue
            got+=1;hit=set()
            for l2,i in occ.get(t[0],()):
                if l2 not in hit and tgt[l2]!=src[l] and match(TB[l2],i,t): hit.add(l2)
            rows.append((T,k,src[l],len(hit)))
    print(T,len(TA),len(TB),flush=True)
v=pd.DataFrame(rows,columns=['T','k','who','n']);v.to_csv('../results/a6%s_fragments.csv.gz'%('b' if INL else ''),index=False)
g=v.groupby('k').n.agg(['size','mean',lambda x:(x>0).mean()]);g.columns=['N','n','reused'];g['value']=g.n*(g.index-1);print(g.round(4).to_string());g.to_csv('../results/a6%s_summary.csv'%('b' if INL else ''))
f=pd.read_pickle('../data/cohorts.pkl');f=f[f['T'].isin(v['T'].unique())]
def beta(P,n,cl,lo,hi,B=300):
    m=(P>=lo)&(P<=hi);x=np.log(P[m]);y=n[m].astype(float);c=pd.Series(cl[m]).astype('category').cat.codes.values
    import statsmodels.api as sm
    X=sm.add_constant(x);fit=lambda w:sm.GLM(y,X,family=sm.families.Poisson(),freq_weights=w).fit().params[1]
    b=fit(np.ones(len(y)));K=c.max()+1;bs=[fit(rng.multinomial(K,np.ones(K)/K)[c]+1e-9) for _ in range(B)]
    return [float(-b),*(-np.percentile(bs,[97.5,2.5]))]
R={}
vc=(v['T'].astype(str)+v.who).values;fc=(f['T'].astype(str)+f.who).values
for lo,hi in((2,32),(3,32),(2,8)):
    R[f'{lo}-{hi}']=dict(unnamed=beta(v.k.values,v.n.values,vc,lo,hi),named=beta(f.P.values,f.n_ext.values,fc,lo,hi));print(lo,hi,R[f'{lo}-{hi}'])
F=pd.read_pickle('../data/cohorts.pkl');Fc=(F['T'].astype(str)+F.who).values
for lo,hi in((2,1e9),(3,1e9),(3,128)): R[f'named all {lo}-{hi:g}']=beta(F.P.values,F.n_ext.values,Fc,lo,hi);print('named all cohorts',lo,hi,R[f'named all {lo}-{hi:g}'])
json.dump(R,open('../results/a6%s.json'%('b' if INL else ''),'w'),indent=1)
