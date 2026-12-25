"""results/*.npz + assay json -> results/summary.json, results/web_data.json. No simulation happens here."""
import json, os, sys
from collections import defaultdict
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); sys.path[:0]=[ROOT,os.path.dirname(os.path.abspath(__file__))]
import numpy as np
from emlab.analysis import *; from conditions import *
J=lambda f:json.load(open(f"{ROOT}/results/{f}")) if os.path.exists(f"{ROOT}/results/{f}") else []
out={}; web=dict(series={})
NAMES={"A_base":"Bare world","E_seasonal":"Seasons","E_shifting":"Shifting world","D_coevolution":"Attack, sharing, signals","F_crossfeed":"Byproducts","F_build":"Soil building","F_both":"Byproducts and soil","C_crossfeed_scrambled":"Control: byproducts scattered","C_build_scrambled":"Control: soil effect scattered","C_crossfeed_constant":"Control: third food from outside","ALL":"Everything on"}
MET={"div":"Strategy diversity","n":"Population","sdiv":"Strategy diversity, neutral shadow","units":"Brain units that matter","sunits":"Brain units that matter, neutral shadow","c":"Energy from byproducts, %","meat":"Energy from attacks, %","build":"Time spent building, %","share":"Gifts per 100 encounters","gen":"Generation","newp":"New behaviors established so far"}
def tot(z): return sum(stat(z,"a_"+a) for a in ("forward","left","right","eat","attack","share","build"))
def series(z,m):
    food=lambda:stat(z,"inA")+stat(z,"inB")+stat(z,"inC")+stat(z,"meat")
    if m=="n": return z["n"]
    if m=="div": return np.array([hill1(r) for r in z["code"]])
    if m=="sdiv": return np.array([hill1(r) for r in z["scode"]])
    if m=="units": return 8*trait(z,"units_effective")
    if m=="sunits": return 8*trait(z,"units_effective",True)
    if m=="c": return 100*stat(z,"inC")/food()
    if m=="meat": return 100*stat(z,"meat")/food()
    if m=="build": return 100*stat(z,"a_build")/tot(z)
    if m=="share": return 100*stat(z,"shares")/np.maximum(stat(z,"faced"),1)
    if m=="gen": return z["gen"]
    if m=="newp": f=np.sort(list(established(z["pol"]).values())); return np.searchsorted(f,np.arange(len(z["t"])),side="right").astype(float)
def band(X):
    r=np.random.default_rng(0); b=X[r.integers(0,len(X),(400,len(X)))].mean(1); return [np.round(v,3).tolist() for v in (X.mean(0),*np.percentile(b,[2.5,97.5],0))]
def exp(kind,conds,title,mets,names):
    S={}; web["series"][kind]=dict(title=title,metrics={m:MET[m] for m in mets},names=names,conds={},x=None); out[kind]={}
    for c in conds:
        Z=[z for z in load(kind,c)]; full=[z for z in Z if len(z["t"])==z["meta"]["T"]//z["meta"]["every"] and z["n"][-1]>1]
        if not full: continue
        S[c]=[summary(z) for z in full]; T=len(full[0]["t"]); k=max(T//50,1); x=full[0]["t"][k-1::k]
        web["series"][kind]["x"]=x.tolist(); web["series"][kind]["conds"][c]={m:band(np.array([series(z,m)[:T//k*k].reshape(-1,k).mean(1) for z in full])) for m in mets}
        out[kind][c]=dict(n_runs=len(full),n_extinct=len(Z)-len(full),metrics={m:boot([s[m] for s in S[c]]) for m in S[c][0]},per_seed={m:[s[m] for s in S[c]] for m in S[c][0]})
    return S
M=exp("main",MAIN,"One mechanism at a time (100,000 steps, 8 seeds)",list(MET),NAMES)
cn={}; 
for c in COOP: b,d=c.split("_"); cn[c]=(f"Benefit ×{b[1:]}" if b[0]=="b" else f"Benefit ×{b[4:]}, energy conserved" if b[:4]=="cons" else "Control: free empty gesture" if b=="free" else "Control: donor pays only")+(", kin nearby" if d=="local" else ", young scattered")
exp("coop",COOP,"Sharing (40,000 steps, 8 seeds)",["share","n","div","units","gen"],cn)
S_follow=exp("follow",FOLLOW,"Follow-ups (100,000 steps, 8 seeds)",["n","div","gen","units","meat"],{"R_rich_1480":"Bare world, fed to match byproducts","R_rich_1880":"Bare world, fed to match soil","R_rich_2080":"Bare world, fed to match both","D_attack_only":"Attack only"})
exp("long",("A_base","ALL"),"Long runs (1,000,000 steps, 4 seeds)",list(MET),NAMES)
# contrasts against the bare world
if M: out["contrasts"]={c:{m:dict(diff=float(np.nanmean([s[m] for s in M[c]])-np.nanmean([s[m] for s in M["A_base"]])),p=perm_p([s[m] for s in M[c]],[s[m] for s in M["A_base"]])) for m in ("strat_div","new_pol","new_code","turnover","units_eff","gen_div")} for c in M if c!="A_base"}
# innovation over time and threshold sensitivity
def inno(kind,conds):
    o={}
    for c in conds:
        Z=load(kind,c); 
        if not Z: continue
        o[c]={}
        for thr in (.02,.05,.1):
            w=len(Z[0]["t"])//10; Z=[z for z in Z if len(z["t"])==len(Z[0]["t"])]
            o[c][str(thr)]={lab:np.mean([new_per_window(z[k],w,thr=thr) for z in Z],0).round(3).tolist() for lab,k in (("pol","pol"),("pol_shadow","spol"),("code","code"),("code_shadow","scode"))}
    return o
out["innovation"]=inno("main",MAIN); out["innovation_long"]=inno("long",("A_base","ALL"))
def assays(rows):
    by=defaultdict(lambda:defaultdict(list))
    for r in rows: by[(r["cond"],"|".join(r["test"]))][r["seed"]].append(r["win"])
    o=defaultdict(dict)
    for (c,t),d in by.items(): v=[np.nanmean(x) for x in d.values() if np.isfinite(x).any()]; m=boot(v); o[c][t]=dict(mean=m[0],lo=m[1],hi=m[2],n=len(v),seeds_above=int(np.sum(np.array(v)>.5)))
    return o
for f in ("assay_main","assay_ko","assay_coop","assay_long","assay_follow"): out[f]=assays(J(f+".json"))
A={a:load("algos",a) for a in ALGS}
if all(A.values()):
    out["algos"]={}
    for a,Z in A.items():
        H=np.array([z["hist"] for z in Z]); q=len(H[0])//4
        out["algos"][a]=dict(niches=boot(H[:,-1,4]),held=boot(H[:,-1,5]),best=boot(H[:,-1,1]),qd=boot(H[:,-1,6]),late_new=boot(H[:,-1,4]-H[:,-q,4]),viable=boot(H[:,-q:,3].mean(1)),gen_cells=boot([z["gen_cells"] for z in Z]),gen_viable=boot([z["gen_viable"] for z in Z]),n=len(Z),per_seed=dict(niches=H[:,-1,4].tolist(),best=H[:,-1,1].tolist(),held=H[:,-1,5].tolist()))
    x=A["fitness"][0]["hist"][:,0]; k=slice(None,None,10); N2=dict(random="Random genomes",drift="Drift, no selection",fitness="Fitness",novelty="Novelty search",novelty_mc="Novelty, viable only",mapelites="MAP-Elites")
    web["series"]["algos"]=dict(title="Search algorithms (50,000 evaluations, 10 seeds)",names=N2,x=x[k].tolist(),metrics=dict(niches="Viable niches found",held="Viable niches, held-out descriptor",best="Best net energy",qd="Total quality over niches"),conds={a:{m:band(np.array([z["hist"][k,i] for z in Z])) for m,i in (("niches",4),("held",5),("best",1),("qd",6))} for a,Z in A.items()})
T=J("transplant.json")
if T: out["transplant"]={a:{m:boot([r[m] for r in T if r["alg"]==a]) for m in("win","alone_n","alone_div","graft_100k","graft_25k","graft_10k","plain_10k")} for a in ALGS}
# robustness: matched-population contrasts, and diversity with phenotype bits masked out
hd=lambda k,c,mask:[float(np.mean([hill1(r&mask) for r in z["code"][len(z["code"])//2:]])) for z in load(k,c)]
if S_follow:
    kd=lambda c:"follow" if c in FOLLOW else "main"; pairs=[("F_crossfeed","R_rich_1480"),("F_crossfeed","C_crossfeed_constant"),("F_crossfeed","C_crossfeed_scrambled"),("F_build","R_rich_1880"),("F_build","C_build_scrambled"),("F_both","R_rich_2080"),("D_coevolution","D_attack_only")]
    out["matched"]={f"{a}|{b}|{n}":dict(a=float(np.mean(hd(kd(a),a,m))),b=float(np.mean(hd(kd(b),b,m))),p=perm_p(hd(kd(a),a,m),hd(kd(b),b,m))) for a,b in pairs for n,m in (("all",255),("no_build_bit",223),("no_latent_bits",63))}
# kin-sparing attack: decisions in the common garden and realised victims
out["kin_attack"]={c:dict(kin=boot([trait(z,"attack_kin")[50:].mean() for z in load("main",c)]),stranger=boot([trait(z,"attack_nonkin")[50:].mean() for z in load("main",c)]),shadow_kin=boot([trait(z,"attack_kin",True)[50:].mean() for z in load("main",c)]),shadow_stranger=boot([trait(z,"attack_nonkin",True)[50:].mean() for z in load("main",c)]),
  runs_sparing_kin=int(sum(trait(z,"attack_kin")[50:].mean()<trait(z,"attack_nonkin")[50:].mean() for z in load("main",c))),victim_distance=boot([stat(z,"attack_ham")[50:].sum()/stat(z,"attacks")[50:].sum() for z in load("main",c)]),faced_distance=boot([stat(z,"faced_ham")[50:].sum()/stat(z,"faced")[50:].sum() for z in load("main",c)])) for c in ("D_coevolution","ALL")}
out["traits"]={c:{t:boot([trait(z,t)[50:].mean() for z in load("main",c)]) for t in ("range","speed","weapon","armor","memory_gain","repro_threshold")} for c in ("A_base","D_coevolution","ALL")}
out["traits"]["shadow_A_base"]={t:boot([trait(z,t,True)[50:].mean() for z in load("main","A_base")]) for t in ("range","speed","weapon","armor","memory_gain","repro_threshold")}
C=J("collapse.json")
if C:
    g=[r for r in C if r["cond"]=="b8_global"]; w=[r for r in g if r["arms"]]; brk=lambda v:v["extinct"] or v["n"]<3000      # breakdown = the crowded gift economy (>3,000) is gone 15,000 steps later
    from math import comb
    def fisher(a,b,n): 
        N=2*n; K=a+b; pr=lambda x:comb(n,x)*comb(n,K-x)/comb(N,K); p0=pr(a); return sum(pr(x) for x in range(max(0,K-n),min(n,K)+1) if pr(x)<=p0*(1+1e-9))
    cnt={a:sum(brk(r["arms"][a]) for r in w) for a in ("same","no_mutation","givers_only","random_half")}
    out["collapse"]=dict(seeds=len(g),extinct=sum(r["extinct"] for r in g),economies_branched=len(w),breakdown=cnt,p_givers_vs_same=fisher(cnt["givers_only"],cnt["same"],len(w)),p_givers_vs_random=fisher(cnt["givers_only"],cnt["random_half"],len(w)),local_extinct=sum(r["extinct"] for r in C if r["cond"]=="b8_local"),local_seeds=sum(r["cond"]=="b8_local" for r in C))
m=J("memory_test.json")
if m: out["memory_test"]={e:boot([np.mean([r["win"] for r in m if r["env"]==e and r["i"]==i]) for i in range(8)]) for e in ("static","seasonal","shifting")}
json.dump(out,open(ROOT+"/results/summary.json","w"),indent=1); json.dump(web,open(ROOT+"/results/web_data.json","w"),separators=(",",":")); print({k:len(v) for k,v in out.items()}, os.path.getsize(ROOT+"/results/web_data.json")//1024,"KB")
