import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score
f=pd.read_pickle('../data/cohorts.pkl')
a=lambda g,c,y='Y':np.mean([roc_auc_score(q[y],q[c]) for _,q in g.groupby('T') if 0<q[y].sum()<len(q)])
f['Ysec']=(f.n_all-0>0).astype(int)
r={}
for k,g in {'all':f,'P>=3':f[f.P>=3],'P>=5':f[f.P>=5],'P>=9':f[f.P>=9],'P>=17':f[f.P>=17],'S>=20':f[f.S>=20],'S>=20&P>=5':f[(f.S>=20)&(f.P>=5)],'rare<8 (new concepts)':f[f.rare<8],'rare>=11 (common symbols)':f[f.rare>=11]}.items():
    r[k]=dict(N=len(g),base=g.Y.mean(),I=a(g,'I'),lP=a(g,'lP'),lS=a(g,'lS'))
r=pd.DataFrame(r).T;print(r.round(3).to_string());r.to_csv('../results/diag_ranges.csv')
