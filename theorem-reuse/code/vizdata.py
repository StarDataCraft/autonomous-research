"""Per-theorem points used by the explainer figures and the interactive page."""
import pickle,re,json,numpy as np,pandas as pd
from collections import Counter
from scipy.stats import spearmanr
from build import bad
last=lambda n:n.split('.')[-1]
A=pickle.load(open('../data/pk/ml_2026-12-24.pkl','rb'))
c=Counter(last(x[0]) for x in A);L={last(x[0]):(x[0],len(x[5]),max(1,len(x[6]))) for x in A if x[1] and c[last(x[0])]==1 and '_' in last(x[0]) and len(last(x[0]))>=10}
n=Counter()
for u in A:
    for w in {q for tk in u[5]+u[6] for q in tk.split('.')}:
        if w in L and last(u[0])!=w: n[w]+=1
del A
m=pd.DataFrame([(v[0],n[k],v[2],v[1]) for k,v in L.items()],columns=['name','n','P','S']);m=m[m.n>0]
print(len(m),spearmanr(m.n*m.P,m.P/m.S)[0]);m.to_csv('../results/viz_mathlib.csv.gz',index=False)
A=pickle.load(open('../data/pk/2026.pkl','rb'));txt=open('../data/setmm/snap/set_2026.mm',encoding='latin-1').read()
cel={}
for q in re.finditer(r'\$\(((?:(?!\$\)).)*?Metamath\s+100(?:(?!\$\)).)*?)\$\)\s+(\S+)\s+\$p',txt,re.S): cel[q.group(2)]=re.sub(r'\s+',' ',q.group(1))[:150]
n=Counter(x for u in A if u['kind']=='p' for x in u['refs'])
s=pd.DataFrame([(d['label'],n[d['label']],d['P'],d['S'],round(d['lU']-np.log2(d['Su']),2),int(d['label'] in cel)) for d in A if d['kind']=='p' and d['P']>0 and not bad(d)],columns=['name','n','P','S','I0','celebrated'])
s.to_csv('../results/viz_setmm.csv.gz',index=False)
s['pct']=s.I0.rank(pct=True);print(len(s),s.celebrated.sum())
print(s.sort_values('n',ascending=False).head(12).to_string())
q=s[s.celebrated==1].sort_values('n',ascending=False);print(q.head(8).to_string())
for k in ['sbth','pwm1geoser','2sq','efexple','canth2','ruc','sqrt2irr','infpn','infpn2','dirith','pnt','fta','qnnen','bpos','isprm','birthday','konigsberg','ballotth','eulerth','pythag','4sq','nnind','lagsubg','isosctr','cayley','ftc1','ftc2','taylth','areacirc','heron','bezout','divalg']:
    if k in s.name.values: print(k,k in cel,s[s.name==k][['n','P','S','I0','pct']].round(2).values.tolist()[0],cel.get(k,'')[:90])
