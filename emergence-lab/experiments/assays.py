"""Competition assays on stored genomes.
fossil:   later vs earlier population of the same run (does adaptation continue?)
knockout: intact population vs itself with one capacity removed (is the capacity doing anything useful?)"""
import argparse, itertools, json, multiprocessing as mp, os, sys, zlib
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); sys.path[:0]=[ROOT,os.path.dirname(os.path.abspath(__file__))]
import numpy as np
from emlab.engine import Config; from emlab.compete import *; from emlab.analysis import load
def one(a):
    kind,cond,tag,x,rep=a[0],a[1],a[2],a[3],a[4]; z=X[(kind,cond)][x]; cfg=z["meta"]["cfg"]; T=z["meta"]["T"]
    seed=zlib.crc32(f"{kind}{cond}{tag}{x}{rep}".encode())%10**9
    fos=lambda f:z[f"fossil_{round(T*f/1000)*1000}"]
    if tag[0]=="fossil": g0,g1=fos(tag[1]),fos(tag[2]); steps=3000
    else: g1=fos(1.0); g0=knockout(g1,tag[1]); steps=5000
    if rep%2: v=1-compete(cfg,g1,g0,seed,T=steps)       # swap placement order
    else: v=compete(cfg,g0,g1,seed,T=steps)
    return dict(kind=kind,cond=cond,test=list(map(str,tag)),seed=z["meta"]["seed"],rep=rep,win=v)
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("kind"); ap.add_argument("--conds"); ap.add_argument("--reps",type=int,default=4); ap.add_argument("--ko",default=""); ap.add_argument("--fossil",type=int,default=1); ap.add_argument("--out"); a=ap.parse_args()
    import conditions; cs=a.conds.split(",") if a.conds else list(dict(main=conditions.MAIN,coop=conditions.COOP,follow=conditions.FOLLOW,long=dict(A_base=0,ALL=0))[a.kind])
    X={(a.kind,c):load(a.kind,c) for c in cs}
    tags=([("fossil",.1,.25),("fossil",.25,.5),("fossil",.5,.75),("fossil",.75,1.0),("fossil",.1,1.0)] if a.fossil else [])+[("ko",k) for k in a.ko.split(",") if k]
    jobs=[(a.kind,c,t,i,r) for c in cs for t in tags for i in range(len(X[(a.kind,c)])) if len(X[(a.kind,c)][i]["t"])==X[(a.kind,c)][i]["meta"]["T"]//X[(a.kind,c)][i]["meta"]["every"] and X[(a.kind,c)][i]["n"][-1]>=2 for r in range(a.reps)]
    with mp.Pool(2) as p: out=p.map(one,jobs,chunksize=4)
    f=a.out or f"{ROOT}/results/assay_{a.kind}.json"; json.dump(out,open(f,"w")); print(len(out),"->",f)
