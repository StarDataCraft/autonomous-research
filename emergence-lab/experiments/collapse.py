"""Verification of the unexpected collapse of gift economies (sharing x8, offspring scattered).
1. replicate on 16 fresh seeds. 2. In every gift economy, take the moment giving first drops below 25% and branch the SAME state:
   as is / mutation off / all genomes replaced by the most generous quarter / by a random quarter (arm 'random_half'). If non-givers cause the collapse, removing them should prevent it."""
import json, multiprocessing as mp, os, sys
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); sys.path[:0]=[ROOT,os.path.dirname(os.path.abspath(__file__))]
import numpy as np
from emlab.engine import *; from emlab.record import found; from conditions import COOP
def trace(w,T,every=100):
    t=[];n=[];r=[]
    while w.t<T and w.n: w.step(every); s,_=w.stats(); t.append(w.t); n.append(w.n); r.append(s["shares"]/max(s["faced"],1))
    return t,n,r
def one(a):
    seed,cond=a; cfg=Config(**dict(COOP[cond],shadow=0)); w,_=found(cfg,seed); T=20000; peak=0; snap=None; t=[];n=[];r=[]
    while w.t<T and w.n:
        w.step(100); s,_=w.stats(); x=s["shares"]/max(s["faced"],1); t.append(w.t); n.append(w.n); r.append(x); peak=max(peak,x if w.n>3000 else 0)
        if snap is None and w.n>3000 and peak>.35 and x<.25: snap=(w.t,w.save())
    out=dict(seed=seed,cond=cond,t=t,n=n,r=r,peak=peak,extinct=w.n==0,at=w.t,arms={})
    if snap:
        for arm in ("same","no_mutation","givers_only","random_half"):
            w.load(snap[1]); 
            if arm=="no_mutation": w.lib.cfg_ptr().contents.mut=0.0
            if arm in("givers_only","random_half"):
                q=w.assay()[0][:,6:8].mean(1); G=w.genomes(); rng=np.random.default_rng(seed)
                if arm=="random_half": q=rng.permutation(q)
                keep=G[np.argsort(-q)[:len(G)//4]]; b=dict(w.cfg,n0=0,mut=0.0); o=w.orgs(); F=[w.field(k) for k in range(2)]
                src=keep[rng.integers(0,len(keep),len(G))]; w._arr(w.lib.gen_ptr(),"f4",(w.n,NG))[:]=src; w.lib.cfg_ptr().contents.mut=0.0   # same bodies, places and energy; only genomes differ
            tt,nn,rr=trace(w,snap[0]+15000); out["arms"][arm]=dict(at=snap[0],extinct=w.n==0,n=nn[-1],share=rr[-1] if w.n else None,died=w.t if w.n==0 else None)
    return out
if __name__=="__main__":
    with mp.Pool(2) as p: 
      f=ROOT+'/results/collapse.json'; R=json.load(open(f)) if os.path.exists(f) else []; have={(r['seed'],r['cond']) for r in R}   # resumable
      for r in p.imap_unordered(one,[j for j in [(s,"b8_global") for s in range(1,25)]+[(s,"b8_local") for s in range(1,9)] if j not in have]):
        R.append(r); json.dump(R,open(f+".tmp","w")); os.replace(f+".tmp",f)
        print(r["cond"],r["seed"],"peak %.2f"%r["peak"],"extinct" if r["extinct"] else "alive",r["at"],r["n"][-2:],{k:(v["extinct"],v["n"],v["share"] and round(v["share"],2)) for k,v in r["arms"].items()},flush=True)
