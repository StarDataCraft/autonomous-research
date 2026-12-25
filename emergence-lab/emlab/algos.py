"""Generational algorithms under one budget. Every algorithm uses the same genome, the same mutation
operator, the same evaluation (one organism alone in the same two fixed worlds) and the same number of evaluations.
Only the rule that picks parents differs."""
import numpy as np
from .engine import *
from .engine import random_genome, mutate
EVAL_CFG=dict(L=32,blobs=6,n0=0,shadow=0,repro=0,crossfeed=0,build=0,share=0,attack=0,signal=0,hazard=0.0)
STEPS=400; POP=100; GRID=12; K=15
class Evaluator:
    def __init__(s,worlds=(101,202)): s.w=World(Config(**EVAL_CFG),1); s.worlds=worlds; s.count=0
    def __call__(s,g,worlds=None):
        f=0;b=np.zeros(6)
        ws=worlds or s.worlds
        for x in ws: fi,bi=s.w.eval_solo(g,x,STEPS); f+=fi/len(ws); b+=bi/len(ws)
        s.count+=1; return f,b
def cell(b,held=False):
    """search descriptor = (diet A share, forward fraction); held-out = (mean temperature lived at, exploration)"""
    u=(b[2],min(b[3]*1.6,1)) if held else (b[0],b[1])
    return int(min(max(u[0],0),.999)*GRID)*GRID+int(min(max(u[1],0),.999)*GRID)
def run(alg,seed,budget=30000,viable=0.0):
    ev=Evaluator(); rng=np.random.default_rng(seed); sd=lambda:int(rng.integers(1,2**31)); lib=ev.w.lib
    new=lambda:random_genome(lib,sd())
    pop=[new() for _ in range(POP)]; res=[ev(g) for g in pop]; F=np.array([r[0] for r in res]); B=np.array([r[1] for r in res])
    arch=[]; elites={}; seen,held={},{}; hist=[]; found=[]
    def note(g,f,b):
        if f>viable:
            c,h=cell(b),cell(b,True)
            if c not in seen: seen[c]=ev.count; 
            if h not in held: held[h]=ev.count
            if c not in elites or f>elites[c][0]: elites[c]=(f,g,b)      # bookkeeping for all; only 'mapelites' selects from it
    allel={}
    def me_add(g,f,b):
        c=cell(b)
        if c not in allel or f>allel[c][0]: allel[c]=(f,g,b)
    for g,f,b in zip(pop,F,B): note(g,f,b); me_add(g,f,b)
    best=F.max()
    while ev.count<budget:
        if alg=="mapelites": keys=list(allel); par=[allel[keys[rng.integers(len(keys))]][1] for _ in range(POP)]
        elif alg=="random": par=None
        elif alg=="drift": par=[pop[rng.integers(POP)] for _ in range(POP)]
        else:
            if alg=="fitness": S=F
            else:
                D=B[:,[0,1]]; ref=np.vstack([D]+([np.array(arch)] if arch else []))
                d=np.sqrt(((D[:,None]-ref[None])**2).sum(-1)); d.sort(1); S=d[:,1:K+1].mean(1)
                for i in rng.choice(POP,3,replace=False): arch.append(D[i])
                if alg=="novelty_mc": S=np.where(F>viable,S,-1+0.001*F)      # minimal criterion: must be viable first
            par=[]
            for _ in range(POP): t=rng.integers(0,POP,4); par.append(pop[t[np.argmax(S[t])]])
        kids=[new() for _ in range(POP)] if par is None else [mutate(lib,g,sd(),1.0) for g in par]
        res=[ev(g) for g in kids]; f=np.array([r[0] for r in res]); b=np.array([r[1] for r in res])
        for g,fi,bi in zip(kids,f,b): note(g,fi,bi); me_add(g,fi,bi)
        best=max(best,f.max()); pop,F,B=kids,f,b
        hist.append((ev.count,best,F.mean(),(F>viable).mean(),len(seen),len(held),sum(e[0] for e in elites.values())))
    ks=list(allel); final=np.array([allel[ks[rng.integers(len(ks))]][1] for _ in range(200)]) if alg=="mapelites" else np.array([pop[i] for i in rng.integers(0,POP,200)])
    # generalisation: do the discovered niches hold up in three worlds nobody trained on?
    el=list(elites.values()); gen=[ev(e[1],worlds=(303,404,505)) for e in el]
    keep=len({cell(b) for f,b in gen if f>viable})
    return dict(hist=np.array(hist),final=final,n_elite=len(el),gen_cells=keep,gen_viable=float(np.mean([g[0]>viable for g in gen])) if gen else 0.0,
        disc=np.array(sorted(seen.values())),disc_held=np.array(sorted(held.values())))
