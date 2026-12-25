import pickle,json,datetime,warnings,re
import numpy as np,pandas as pd,lightgbm as lgb
from collections import defaultdict
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
warnings.filterwarnings('ignore')
rng=np.random.default_rng(0);R={}
f=pd.read_pickle('../data/cohorts.pkl').reset_index(drop=True)
comp=['I','I0','T0'];st=['lS','lSu','bits','bpt','nhyp','nv','ncon','newpair','npair','rare','common','ded','eq','bi','imp']
pr=['lP','lU','depth','nref'];cx=['mathbox','pos','au_rate','au_n','se_rate','se_new','se_old','grow_max','grow_mean']
ea=['e_ext','e_own']
S={'compression':comp,'P only':['lP'],'S only':['lS'],'P+S':['lP','lS'],'statement':st,'proof':pr,'context':cx,'intrinsic (stmt+proof)':st+pr,
   'context+intrinsic':cx+st+pr,'early use':ea,'all+early':cx+st+pr+ea}
out=defaultdict(dict);pred={}
def model(name,cols,tr,te):
    if name=='text': 
        v=TfidfVectorizer(token_pattern=r'\S+',ngram_range=(1,3),min_df=3,sublinear_tf=True);X=v.fit_transform(tr.stmt)
        return LogisticRegression(C=3,max_iter=2000).fit(X,tr.Y).predict_proba(v.transform(te.stmt))[:,1]
    if len(cols)<=2 and name!='early use':
        return make_pipeline(StandardScaler(),LogisticRegression()).fit(tr[cols],tr.Y).predict_proba(te[cols])[:,1]
    p=0
    for s in range(5):
        p=p+lgb.LGBMClassifier(n_estimators=150,learning_rate=.04,num_leaves=12,min_child_samples=40,subsample=.8,subsample_freq=1,colsample_bytree=.7,reg_lambda=5,random_state=s,verbose=-1,n_jobs=2).fit(tr[cols],tr.Y).predict_proba(te[cols])[:,1]
    return p/5
S['text']=[]
for T in range(2019,2024):
    tr=f[f['T']<=T-3];te=f[f['T']==T]
    for k,c in S.items():
        p=model(k,c,tr,te);pred[k,T]=pd.Series(p,index=te.index)
        out[k][T]=roc_auc_score(te.Y,p);out[k+' AP'][T]=average_precision_score(te.Y,p)
t=pd.DataFrame(out).T;t['mean']=t.mean(axis=1);print(t.round(3).to_string());t.to_csv('../results/e3_forward_auc.csv')
P=pd.DataFrame({k:pd.concat([pred[k,T] for T in range(2019,2024)]) for k in S});P['T']=f.loc[P.index,'T'];P['Y']=f.loc[P.index,'Y'];P['who']=f.loc[P.index,'who']
# paired cluster bootstrap over cohort x contributor
cl=(P['T'].astype(str)+P.who).astype('category').cat.codes.values;K=cl.max()+1
groups=[np.where(cl==i)[0] for i in range(K)]
def mauc(ix,k):
    q=P.iloc[ix];r=[]
    for _,g in q.groupby('T'):
        if 0<g.Y.sum()<len(g): r.append(roc_auc_score(g.Y,g[k]))
    return np.mean(r)
B=defaultdict(list)
for b in range(300):
    ix=np.concatenate([groups[i] for i in rng.integers(0,K,K)])
    for k in S: B[k].append(mauc(ix,k))
B=pd.DataFrame(B)
R['E3_ci']={k:np.percentile(B[k],[2.5,97.5]).round(3).tolist() for k in S}
for a,b in(('context+intrinsic','context'),('context+intrinsic','intrinsic (stmt+proof)'),('intrinsic (stmt+proof)','P only'),('context+intrinsic','P only'),('all+early','context+intrinsic'),('context+intrinsic','early use'),('P only','early use')):
    d=B[a]-B[b];R['E3_diff '+a+' - '+b]=[t.loc[a,'mean']-t.loc[b,'mean'],*np.percentile(d,[2.5,97.5])]
print(json.dumps(R,indent=0,default=float))
P.to_pickle('../data/pred.pkl')
# ---- A7 / E4 scaling
f['val']=f.n_ext*(f.P-1).clip(0)
bins=[0,1,2,4,8,16,32,64,128,1e9];f['b']=pd.cut(f.P,bins,labels=['1','2','3-4','5-8','9-16','17-32','33-64','65-128','>128'])
def ci(g,c,n=1000): 
    x=g[c].values;w=(g['T'].astype(str)+g.who).astype('category').cat.codes.values;k=w.max()+1
    s=np.bincount(w,x,k);m=np.bincount(w,minlength=k);i=rng.integers(0,k,(n,k));return np.percentile(s[i].sum(1)/m[i].sum(1),[2.5,97.5])
r=[]
for b,g in f.groupby('b'): r.append(dict(P=b,N=len(g),reused=g.Y.mean(),n=g.n_ext.mean(),n_lo=ci(g,'n_ext')[0],n_hi=ci(g,'n_ext')[1],value=g.val.mean(),v_lo=ci(g,'val')[0],v_hi=ci(g,'val')[1],share_val=g.val.sum()/f.val.sum(),share_N=len(g)/len(f)))
r=pd.DataFrame(r);print(r.round(3).to_string());r.to_csv('../results/e4_scaling.csv',index=False)
# capped value (robust to a few hubs)
f['nc']=f.n_ext.clip(upper=20);f['vc']=f.nc*(f.P-1).clip(0);print(f.groupby('b')[['nc','vc']].mean().round(2).T.to_string())
# ---- A2-A4
a=lambda g,c,y='Y':np.mean([roc_auc_score(q[y],q[c]) for _,q in g.groupby('T') if 0<q[y].sum()<len(q)])
sub={'full':f,'key-matched only':f[f.match=='key'],'not missing':f[f.match!='missing'],'P>=2':f[f.P>=2],'main (no mathbox)':f[f.mathbox==0],'mathbox':f[f.mathbox==1],
 'textbook-cited':f[f.textbook==1],'not *lem*':f[~f.label.str.contains('lem')],'no own use before T':f[f.e_own==0],'excl. two largest contributors':f[~f.who.isin(['Mario Carneiro','AV'])]}
r=pd.DataFrame({k:dict(N=len(g),base=g.Y.mean(),I=a(g,'I'),I0=a(g,'I0'),lP=a(g,'lP'),lS=a(g,'lS')) for k,g in sub.items()}).T;print(r.round(3).to_string());r.to_csv('../results/a2_subsets.csv')
r=[]
for w,g in f.groupby('who'):
    if g.Y.sum()>=10 and len(g)>=100: r.append((w,len(g),g.Y.mean(),a(g,'I'),a(g,'lP')))
r=pd.DataFrame(r,columns=['who','N','base','AUC_I','AUC_lP']);print(r.round(3).to_string());r.to_csv('../results/a3_per_contributor.csv',index=False)
f['Yu2']=(f.n_ext_users>=2).astype(int);f['Yany']=(f.n_all>0).astype(int)
f['top']=0
for T,g in f.groupby('T'): f.loc[g.sort_values('n_ext',ascending=False).index[:max(10,len(g)//50)],'top']=1
r={y:{c:a(f,c,y) for c in('I','I0','lP','lS')} for y in('Y','Yu2','Yany','top')};print('outcomes',pd.DataFrame(r).round(3).to_string());R['A_outcomes']=r
json.dump(R,open('../results/e3_e4.json','w'),indent=1,default=float)
