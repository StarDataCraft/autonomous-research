"""Build ../interactive.html: one offline bilingual page (shuffle lab + theorem explorer)."""
import json,numpy as np,pandas as pd
r=np.random.default_rng(0);m=pd.read_csv('../results/viz_mathlib.csv.gz').sample(3000,random_state=1);s=pd.read_csv('../results/viz_setmm.csv.gz')
k=s.n.quantile(.98);s['g']=np.where(s.celebrated==1,2,np.where(s.n>=k,1,0));q=pd.concat([s[s.g==2],s[s.g==1],s[s.g==0].sample(6000,random_state=1)])
D=dict(m=[[int(a),int(b),int(c)] for a,b,c in m[['n','P','S']].values],s=[[a,int(b),int(c),int(d),float(e),int(g)] for a,b,c,d,e,g in q[['name','n','P','S','I0','g']].values])
open('../interactive.html','w').write(open('page_template.html').read().replace('/*DATA*/null',json.dumps(D,separators=(',',':'))))
