"""Do finalists of the generational algorithms survive in the ecological world, and can they compete with a population that evolved there?"""
import json, multiprocessing as mp, os, sys
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); sys.path[:0]=[ROOT,os.path.dirname(os.path.abspath(__file__))]
import numpy as np
from emlab.engine import *; from emlab.compete import compete; from emlab.analysis import load,hill1; from conditions import *
def one(a):
    alg,i=a; z=load("algos",alg)[i]; s=z["meta"]["seed"]; nat=N[i%len(N)]["fossil_100000"]; cfg=Config(**MAIN["A_base"])
    win=np.nanmean([compete(cfg,nat,z["final"],1000*s+r,T=3000) if r%2 else 1-compete(cfg,z["final"],nat,1000*s+r,T=3000) for r in range(4)])
    # Objection: solo evaluation never tests breeding genes. Graft those two genes from the ecological population and retry,
    # also against younger ecological populations (25,000 steps = about the same number of organism-steps as the algorithms used).
    fin=z["final"]; rng=np.random.default_rng(s); gr=fin.copy(); gr[:,5:7]=nat[rng.integers(0,len(nat),len(fin))][:,5:7]
    fight=lambda G,f:float(np.nanmean([1-compete(cfg,G,N[i%len(N)][f"fossil_{f}"],5000*s+r+f,T=3000) for r in range(4)]))
    extra=dict(graft_100k=fight(gr,100000),graft_25k=fight(gr,25000),graft_10k=fight(gr,10000),plain_10k=fight(fin,10000))
    c=dict(cfg,n0=0,mut=0.0,shadow=0); w=World(Config(**c),77+s)
    for k in range(600): w.place(z["final"][k%len(z["final"])],1.5)
    w.step(5000); n=w.n; d=hill1(w.assay()[2].astype(np.uint8)) if n>1 else 0
    return dict(alg=alg,seed=s,win=float(win),alone_n=n,alone_div=float(d),**extra)
if __name__=="__main__":
    N=load("main","A_base"); jobs=[(a,i) for a in ALGS for i in range(len(load("algos",a)))]
    with mp.Pool(2) as p: json.dump(p.map(one,jobs,chunksize=3),open(ROOT+"/results/transplant.json","w"))
