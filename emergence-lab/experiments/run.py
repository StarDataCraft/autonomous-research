"""Resumable experiment runner:  python experiments/run.py main|coop|algos|long [--seeds N] [--procs P]"""
import argparse, json, multiprocessing as mp, os, sys, time
import numpy as np
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); sys.path[:0]=[ROOT,os.path.dirname(os.path.abspath(__file__))]
from emlab.engine import Config; from emlab.record import record, code_version
from emlab.algos import run as run_alg; from conditions import *
def job(a):
    kind,name,seed,T,cfg=a; d=f"{ROOT}/results/{kind}"; p=f"{d}/{name}__s{seed}.npz"
    if os.path.exists(p): return p,"cached"
    t=time.time()
    if kind=="algos":
        r=run_alg(name,seed,T); r["meta"]=json.dumps(dict(alg=name,seed=seed,budget=T,code=code_version()))
    else:
        f=[T//10,T//4,T//2,3*T//4,T]
        r=record(Config(**cfg),seed,T,fossil_at=[round(x/1000)*1000 for x in f],ckpt=p+".ckpt" if T>200000 else None)
    np.savez_compressed(p+".tmp.npz",**r); os.replace(p+".tmp.npz",p)
    with open(f"{ROOT}/results/log.jsonl","a") as fh: fh.write(json.dumps(dict(kind=kind,cond=name,seed=seed,T=T,wall=round(time.time()-t,1),code=code_version(),at=time.strftime("%FT%T")))+"\n")
    return p,round(time.time()-t,1)
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("kind"); ap.add_argument("--seeds",type=int,default=8); ap.add_argument("--T",type=int); ap.add_argument("--procs",type=int,default=2); ap.add_argument("--only")
    a=ap.parse_args(); os.makedirs(f"{ROOT}/results/{a.kind}",exist_ok=True)
    conds={"main":MAIN,"coop":COOP,"follow":FOLLOW,"memory":MEMORY,"algos":{k:None for k in ALGS},"long":{k:MAIN[k] for k in ("A_base","ALL")}}[a.kind]
    if a.only: conds={k:v for k,v in conds.items() if k in a.only.split(",")}
    T=a.T or dict(main=100000,coop=40000,follow=100000,memory=100000,algos=50000,long=1000000)[a.kind]
    jobs=[(a.kind,n,s,T,c) for s in range(1,a.seeds+1) for n,c in conds.items()]   # seed-major: partial results stay balanced
    with mp.Pool(a.procs,maxtasksperchild=8) as pool:
        for p,s in pool.imap_unordered(job,jobs): print(os.path.basename(p),s,flush=True)
