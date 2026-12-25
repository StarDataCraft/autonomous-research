"""E6: replication on Mathlib source text. Births by snapshot difference; reuse by textual mention in new declarations of other files."""
import re,os,sys,json,pickle
import numpy as np,pandas as pd,statsmodels.api as sm
from collections import defaultdict,Counter
from sklearn.metrics import roc_auc_score
W='../data/mathlib/w/'
CM=re.compile(r'/-.*?-/',re.S);LC=re.compile(r'--[^\n]*')
DECL=re.compile(r'^(?P<attr>(?:@\[[^\]]*\]\s*)*)(?P<mod>(?:(?:private|protected|noncomputable|nonrec|public|meta|unsafe|partial|local|scoped)\s+)*)(?P<k>theorem|lemma|def|abbrev|instance|structure|class|inductive|example|irreducible_def)\b\s*(?P<n>[^\s:({\[⦃]*)',re.M)
END=re.compile(r'^(?:namespace|section|end|open|variable|universe|attribute|set_option|noncomputable section|public section|omit|include|local|scoped|notation|infix|macro|syntax|elab|simproc|initialize|@\[|deriving|alias|assert_not_exists|run_cmd|add_decl_doc|suppress_compilation|instance|example|#|theorem|lemma|def|abbrev|structure|class|inductive|private|protected|noncomputable|nonrec|irreducible_def|mutual)',re.M)
TOK=re.compile(r"[A-Za-z_α-ωΑ-Ω₀-₉ₐ-ₜ'!?0-9𝒜-𝓩𝕜ℕℤℝℂ]+(?:\.[A-Za-z_α-ωΑ-Ω₀-₉ₐ-ₜ'!?0-9]+)*|\S")
def split(body):
    """index of the top-level := (or first | / where) separating signature and proof"""
    dep=0;i=0
    while i<len(body):
        c=body[i]
        if c in '([{⦃⟨': dep+=1
        elif c in ')]}⦄⟩': dep-=1
        elif dep==0 and body.startswith(':=',i): return i,i+2
        elif dep==0 and body.startswith('\n  |',i) and i>0: return i,i
        i+=1
    return None
def load(d):
    out=[]
    for r,_,fs in os.walk(W+d+'/Mathlib'):
        for fn in fs:
            if not fn.endswith('.lean'): continue
            p=os.path.join(r,fn);t=open(p,encoding='utf-8').read();t=LC.sub('',CM.sub('',t));rel=os.path.relpath(p,W+d)
            ns=[];ev=sorted([(m.start(),'d',m) for m in DECL.finditer(t)]+[(m.start(),'n',m) for m in re.finditer(r'^(namespace|end|section|noncomputable section|public section)\b[ \t]*([^\s]*)',t,re.M)],key=lambda x:x[0])
            for pos,k,m in ev:
                if k=='n':
                    w,x=m.group(1),m.group(2)
                    if w=='namespace': ns.append(x)
                    elif w!='end': ns.append(None)
                    elif ns: ns.pop()
                    continue
                e=END.search(t,m.end());b=t[m.end():e.start() if e else len(t)]
                if m['k'] in('theorem','lemma'):
                    s=split(b)
                    if not s: continue
                    sig,pf=b[:s[0]],b[s[1]:]
                    name=m['n'];full='.'.join([x for x in ns if x]+[name]) if not name.startswith('_root_.') else name[7:]
                    out.append((full,1,rel,m['attr'],m['mod'],TOK.findall(sig),TOK.findall(pf)))
                else: out.append(('.'.join([x for x in ns if x]+[m['n']]),0,rel,m['attr'],m['mod'],TOK.findall(b),[]))
    return out
def cached(d):
    p='../data/pk/ml_%s.pkl'%d
    if not os.path.exists(p): pickle.dump(load(d),open(p,'wb'))
    return pickle.load(open(p,'rb'))
last=lambda n:n.split('.')[-1]
if __name__=='__main__':
    C=[('2023-06-30','2023-12-31','2025-12-31'),('2023-12-31','2024-06-30','2026-06-30'),('2024-06-30','2024-12-31','2026-12-24')]
    R=[]
    for d0,d1,d2 in C:
        A0,A,B=cached(d0),cached(d1),cached(d2)
        n0={x[0] for x in A0};l0={last(x[0]) for x in A0};nA={x[0] for x in A};cA=Counter(last(x[0]) for x in A);cB=Counter(last(x[0]) for x in B);fB={last(x[0]):x for x in B if x[1]}
        df=Counter()
        for x in A0: df.update(set(x[5]))
        new=[x for x in A if x[1] and x[0] not in n0 and last(x[0]) not in l0]
        L={}
        for x in new:
            l=last(x[0])
            if '_' in l and len(l)>=10 and cA[l]==1 and cB[l]<=1 and 'private' not in x[4]: L[l]=x
        nx=Counter();na=Counter();ea=Counter();files=defaultdict(set)
        for u in B:
            if u[0] in nA: continue
            for w in {q for tk in u[5]+u[6] for q in tk.split('.')}:
                if w in L and last(u[0])!=w:
                    na[w]+=1
                    if u[2]!=L[w][2] and u[2]!=(fB[w][2] if w in fB else None): nx[w]+=1;files[w].add(u[2])
        for l,x in L.items():
            S=len(x[5]);P=max(1,len(x[6]));id_=[w for w in x[5] if len(w)>2 and w[0].isalpha()]
            R.append(dict(T=d1,label=x[0],file=x[2],area=x[2].split('/')[1],S=S,P=P,simp=int('simp' in x[3]),n_ext=nx[l],n_all=na[l],n_files=len(files[l]),
              kept=int(cB[l]==1),auto=int(P<=12 and any(w in('simp','aesop','grind','rfl','decide','omega','norm_num','ring','positivity','fun_prop','simpa') for w in x[6])),rare=np.log2(1+min([df[w] for w in id_] or [0]))))
        f=pd.DataFrame(R);g=f[f['T']==d1];print(d1,'decls',len(A),'new thm',len(new),'eligible',len(g),'Y',(g.n_ext>0).mean().round(3),'any',(g.n_all>0).mean().round(3),'kept',g.kept.mean().round(3),flush=True)
    f['lP']=np.log2(f.P);f['lS']=np.log2(f.S.clip(1));f['I']=f.lP-f.lS;f['Y']=(f.n_ext>0).astype(int);f['Yf2']=(f.n_files>=2).astype(int);f['Yany']=(f.n_all>0).astype(int)
    f.to_csv('../results/e6_mathlib.csv.gz',index=False)
    a=lambda g,c,y='Y':np.mean([roc_auc_score(q[y],q[c]) for _,q in g.groupby('T') if 0<q[y].sum()<len(q)])
    sub={'all':f,'kept':f[f.kept==1],'non-simp':f[f.simp==0],'non-auto':f[f.auto==0],'P>=8 tokens':f[f.P>=8],'non-simp & non-auto & kept':f[(f.simp==0)&(f.auto==0)&(f.kept==1)]}
    r=pd.DataFrame({k:dict(N=len(g),base=g.Y.mean(),**{c:a(g,c) for c in('I','lP','lS','rare')}) for k,g in sub.items()}).T;print(r.round(3).to_string());r.to_csv('../results/e6_subsets.csv')
    print(f.groupby('T').apply(lambda q:pd.Series({c:roc_auc_score(q.Y,q[c]) for c in('I','lP','lS')})).round(3))
    print('outcomes',{y:{c:round(a(f,c,y),3) for c in('I','lP','lS')} for y in('Y','Yf2','Yany')})
    f.to_pickle('../data/ml.pkl')
