"""Run a world and record everything later analysis needs. Measurement never feeds back into the dynamics."""
import hashlib, json, os, pickle, subprocess, time, zlib
import numpy as np
from .engine import *
from .engine import STATS, CONFIG_VERSION, HERE
def code_version():
    h=hashlib.sha256()
    for f in ("engine/engine.c","emlab/engine.py","emlab/record.py"): h.update(open(os.path.join(HERE,"..",f),"rb").read())
    return h.hexdigest()[:12]
def policy_hash(acts,codes):
    """phenotype id = the full 32-context decision table plus diet class"""
    h=(codes&3).astype(np.uint32)+17
    for j in range(acts.shape[1]): h=(h*np.uint32(16777619))^acts[:,j].astype(np.uint32)
    return h
def found(cfg,seed,need=1000,tries=50):
    """Founders are random genomes, so a world can die before evolution starts. Re-found with a derived seed until
    the population survives `need` steps; the number of failures is logged, and later extinctions are kept as results."""
    for k in range(tries):
        w=World(cfg,seed+100000*k); w.step(need)
        if w.n>=20: w=World(cfg,seed+100000*k); return w,k
    raise RuntimeError("no viable founders")
def record(cfg,seed,T,every=1000,sample=400,fossil_at=None,ckpt=None,ckpt_every=100000):
    w,refound=found(cfg,seed); fossil_at=set(fossil_at or []); rng=np.random.default_rng(seed)
    out=dict(t=[],n=[],stats=[],jh=[],ham=[],gen=[],code=[],pol=[],q=[],scode=[],spol=[],sq=[],gdiv=[],sgdiv=[]); fos={}
    if ckpt and os.path.exists(ckpt):
        d=pickle.load(open(ckpt,"rb")); w.load(zlib.decompress(d["world"])); out,fos,rng=d["out"],d["fos"],d["rng"]
    t0=time.time()
    while w.t<T:
        w.step(every); s,jh=w.stats()
        out["t"].append(w.t); out["n"].append(w.n); out["stats"].append([s[k] for k in s]); out["jh"].append(jh)
        if w.n<2: break
        o=w.orgs(); out["ham"].append(w.pop_ham()); out["gen"].append(o["gen"].mean())
        for sh,(kc,kp,kq,kd) in enumerate((("code","pol","q","gdiv"),("scode","spol","sq","sgdiv"))):
            if sh and not cfg["shadow"]: continue
            q,a,c=w.assay(sh); i=rng.integers(0,len(c),sample)
            out[kc].append(c[i].astype(np.uint8)); out[kp].append(policy_hash(a[i],c[i])); out[kq].append(q[i[:100]].astype(np.float16))
            G=w.shadow_genomes() if sh else w.genomes(); G=G[rng.integers(0,len(G),60)]
            out[kd].append(np.sqrt(((G[:30]-G[30:])**2).mean(1)).mean())
        if w.t in fossil_at:
            G=w.genomes(); fos[w.t]=G[rng.integers(0,len(G),300)]
        if ckpt and w.t%ckpt_every==0 and w.t<T:
            pickle.dump(dict(world=zlib.compress(w.save(),1),out=out,fos=fos,rng=rng),open(ckpt+".tmp","wb")); os.replace(ckpt+".tmp",ckpt)
    res={k:np.array(v) for k,v in out.items() if len(v)}
    for k,g in fos.items(): res[f"fossil_{k}"]=g
    res["meta"]=json.dumps(dict(cfg=cfg,seed=seed,T=T,every=every,sample=sample,code=code_version(),config_version=CONFIG_VERSION,hash=w.hash(),
        extinct_t=w.extinct_t,refound=refound,wall=round(time.time()-t0,1),stat_names=list(s)))
    if ckpt and os.path.exists(ckpt): os.remove(ckpt)
    return res
