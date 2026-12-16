"""Run from blend/ with Python, numpy, scikit-learn and Node."""
import numpy as np, json, subprocess, sklearn
from sklearn.datasets import load_diabetes
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
X,y=load_diabetes(scaled=False,return_X_y=True)
models=[make_pipeline(StandardScaler(),Ridge(alpha=20)), ExtraTreesRegressor(n_estimators=64,random_state=7,n_jobs=2)]
def save(path,fold,target,preds):
    np.savetxt(path,np.column_stack([fold,target,*preds]),delimiter=',',header='fold,y,a,b',comments='',fmt=['%d','%.16g','%.16g','%.16g'])
def weight(a,b,t):
    d=a-b
    return np.clip(d@(t-b)/(d@d),0,1)
print('sklearn',sklearn.__version__,'numpy',np.__version__)
results=[]
for seed in [7,17,27]:
    out=np.zeros((4,len(y)))
    for k,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=seed).split(X)):
        inner=KFold(4,shuffle=True,random_state=seed)
        p=[cross_val_predict(m,X[tr],y[tr],cv=inner) for m in models]
        w=weight(*p,y[tr])
        a,b=[m.fit(X[tr],y[tr]).predict(X[te]) for m in models]
        out[0,te]=k
        out[1:,te]=a,b,w*a+(1-w)*b
    f,a,b,c=out
    if seed==7:
        save('sample.csv',f,y,[a,b])
        app=json.loads(subprocess.check_output(['node','check.cjs','sample.csv']))
        for row in app['folds']:
            mask=f!=row['fold']
            assert abs(row['w']-weight(a[mask],b[mask],y[mask]))<1e-10
        print('5 app weights match NumPy',app['scores'])
    scores=np.sqrt(np.mean((np.array([a,b,(a+b)/2,c])-y)**2,axis=1))
    results.append(scores)
    print(seed,scores)
print('mean A B equal nested',np.mean(results,axis=0))
