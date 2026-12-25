"""Metrics computed from stored runs only, so every figure can be rebuilt without simulating."""
import glob, json, os
import numpy as np
from .engine import ASSAY_NAMES
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","results")
def load(kind,cond):
    out=[]
    for p in sorted(glob.glob(f"{R}/{kind}/{cond}__s*.npz"),key=lambda p:int(p.split("__s")[1][:-4])):
        z=dict(np.load(p)); z["meta"]=json.loads(str(z["meta"])); out.append(z)
    return out
def stat(z,name): return z["stats"][:,z["meta"]["stat_names"].index(name)]
def hill1(row): c=np.unique(row,return_counts=True)[1]/len(row); return float(np.exp(-(c*np.log(c)).sum()))
def freq_table(X):
    u,inv=np.unique(X,return_inverse=True); inv=inv.reshape(X.shape); F=np.zeros((len(X),len(u)))
    for i in range(len(X)): F[i]=np.bincount(inv[i],minlength=len(u))/X.shape[1]
    return u,F
def established(X,thr=.05,run=2):
    """ESTABLISHED = a phenotype sampled at >=thr in `run` consecutive records. Returns index of first establishment per phenotype."""
    u,F=freq_table(X); ok=F>=thr; k=ok[:-1]&ok[1:] if run==2 else ok
    return {u[j]:int(np.argmax(k[:,j])) for j in np.where(k.any(0))[0]}
def new_per_window(X,window,**k):
    f=np.array(list(established(X,**k).values()),int); n=len(X)//window
    return np.array([((f>=i*window)&(f<(i+1)*window)).sum() for i in range(n)],float)
def turnover(X,lag=10):
    """Jensen-Shannon distance between phenotype distributions `lag` records apart"""
    _,F=freq_table(X); a,b=F[:-lag],F[lag:]; m=(a+b)/2
    kl=lambda p,q:np.where(p>0,p*np.log2(np.where(p>0,p,1)/np.where(q>0,q,1)),0).sum(1)
    return np.sqrt(np.clip((kl(a,m)+kl(b,m))/2,0,1))
def signal_mi(z,frac=.5):
    """mutual information (bits) between the received signal level and the action taken, second half of the run"""
    J=z["jh"][int(len(z["jh"])*(1-frac)):].sum(0); P=J/J.sum(); e=P.sum(1,keepdims=True)*P.sum(0,keepdims=True)
    return float(np.where(P>0,P*np.log2(np.where(P>0,P,1)/np.where(e>0,e,1)),0).sum())
def trait(z,name,sh=False): return z["sq" if sh else "q"][:,:,ASSAY_NAMES.index(name)].astype(float).mean(1)
def boot(x,f=np.mean,n=5000,seed=0):
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    if len(x)==0: return (np.nan,)*3
    r=np.random.default_rng(seed); b=f(x[r.integers(0,len(x),(n,len(x)))],axis=1); return float(f(x)),*map(float,np.percentile(b,[2.5,97.5]))
def perm_p(a,b,n=20000,seed=0):
    """two-sided permutation test on the difference of means; runs (seeds) are the unit of replication"""
    a,b=np.asarray(a,float),np.asarray(b,float); a,b=a[np.isfinite(a)],b[np.isfinite(b)]
    r=np.random.default_rng(seed); x=np.r_[a,b]; d=abs(a.mean()-b.mean()); I=np.argsort(r.random((n,len(x))),1)
    q=x[I]; return float((1+(abs(q[:,:len(a)].mean(1)-q[:,len(a):].mean(1))>=d-1e-12).sum())/(n+1))
def summary(z):
    n=len(z["t"]); h=slice(n//2,None); w=max(n//10,1); s=lambda k:stat(z,k)[h].sum()
    inn=s("inA")+s("inB")+s("inC")+s("meat"); mv=dict(
      pop=z["n"][h].mean(), generations=z["gen"][-1],
      strat_div=np.mean([hill1(r) for r in z["code"][h]]), strat_div_shadow=np.mean([hill1(r) for r in z["scode"][h]]),
      gen_div=z["gdiv"][h].mean(), gen_div_shadow=z["sgdiv"][h].mean(),
      new_pol=new_per_window(z["pol"],w)[-3:].mean(), new_pol_shadow=new_per_window(z["spol"],w)[-3:].mean(),
      new_code=new_per_window(z["code"],w)[-3:].mean(), new_code_shadow=new_per_window(z["scode"],w)[-3:].mean(),
      turnover=turnover(z["code"])[h.start:].mean(), turnover_shadow=turnover(z["scode"])[h.start:].mean(),
      units_eff=8*trait(z,"units_effective")[h].mean(), units_eff_shadow=8*trait(z,"units_effective",True)[h].mean(),
      meat=s("meat")/inn, byproduct=s("inC")/inn, attack_rate=s("a_attack")/max(sum(s("a_"+a) for a in("forward","left","right","eat","attack","share","build")),1),
      build_rate=s("a_build")/max(sum(s("a_"+a) for a in("forward","left","right","eat","attack","share","build")),1),
      share_rate=s("shares")/max(s("faced"),1), share_ham=s("share_ham")/max(s("shares"),1) if s("shares")>200 else np.nan,
      face_ham=s("faced_ham")/max(s("faced"),1), pop_ham=z["ham"][h].mean(), signal_mi=signal_mi(z), refound=z["meta"].get("refound",0))
    return {k:float(v) for k,v in mv.items()}
