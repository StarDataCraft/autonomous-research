"""Competition assays: the only place where 'adaptive' is decided.
Two genome pools share one fresh world (new map seed), mutation off; result = final share of team 1."""
import numpy as np
from .engine import *
from .engine import NTR,NH
NI,NO=18,10; GW1=NTR+NH; GW2=GW1+NI*NH; GB=GW2+NH*NO
def compete(cfg,g0,g1,seed,T=4000,n=300):
    c=dict(cfg); c.update(n0=0,mut=0.0,shadow=0); w=World(Config(**c),seed); rng=np.random.default_rng(seed)
    i0=rng.integers(0,len(g0),n); i1=rng.integers(0,len(g1),n)
    for k in range(n): w.place(g0[i0[k]],1.5,0); w.place(g1[i1[k]],1.5,1)
    w.step(T)
    if w.n==0: return np.nan
    return float((w.orgs()["team"]==1).mean())
def knockout(G,kind):
    """Remove one capacity from every genome, leave everything else untouched."""
    G=np.array(G,copy=True); W1=G[:,GW1:GW2].reshape(-1,NH,NI)
    act=dict(attack=4,share=5,build=6)
    if kind in act: G[:,GB+act[kind]]=-1000.0
    elif kind=="memory": W1[:,:,15:17]=0; G[:,12]=0
    elif kind=="memory_input": W1[:,:,15:17]=0
    elif kind=="signal": W1[:,:,10]=0
    elif kind=="kin": W1[:,:,8]=0
    elif kind=="neighbor": W1[:,:,7:12]=0
    elif kind=="food_sense": W1[:,:,4:7]=0
    elif kind=="noise": W1[:,:,17]=0
    elif kind=="none": pass
    else: raise KeyError(kind)
    G[:,GW1:GW2]=W1.reshape(-1,NH*NI); return G
