import numpy as np
def glm(X,y,w=None,fam='pois',it=60,ridge=1e-6):
    """weighted logistic / Poisson regression by IRLS (light on memory)"""
    n,k=X.shape;w=np.ones(n) if w is None else w;b=np.zeros(k);m=(w@y)/w.sum();b[0]=np.log(m/(1-m)) if fam=='bin' else np.log(m)
    for _ in range(it):
        e=np.clip(X@b,-30,30);mu=1/(1+np.exp(-e)) if fam=='bin' else np.exp(e);v=mu*(1-mu) if fam=='bin' else mu
        h=(X*(w*v)[:,None]).T@X+ridge*np.eye(k);d=np.linalg.solve(h,X.T@(w*(y-mu)));s=min(1,2/np.abs(d).max());b=b+s*d
        if np.abs(d).max()<1e-7: break
    return b
