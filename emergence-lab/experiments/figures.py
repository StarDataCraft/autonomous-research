"""Rebuild every report figure from results/summary.json and results/web_data.json."""
import json, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); S=json.load(open(ROOT+"/results/summary.json")); W=json.load(open(ROOT+"/results/web_data.json"))["series"]
B,O,A,G="#257de0","#f47230","#00b894","#8a8a8a"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#999","axes.grid":True,"grid.color":"#eee","axes.axisbelow":True,"savefig.dpi":150,"axes.titlesize":11,"axes.titleweight":"bold","axes.titlelocation":"left","legend.frameon":False})
NM={"A_base":"Bare world","E_seasonal":"Seasons","E_shifting":"Shifting world","D_coevolution":"Attack + sharing + signals","F_crossfeed":"Byproducts","F_build":"Soil building","F_both":"Byproducts + soil","C_crossfeed_scrambled":"  control: byproducts scattered","C_build_scrambled":"  control: soil effect scattered","C_crossfeed_constant":"  control: third food from outside","ALL":"Everything on","R_rich_1480":"  control: more food, no byproducts","R_rich_1880":"  control: more food, no soil","R_rich_2080":"  control: more food, neither","D_attack_only":"Attack only"}
def save(f,n): f.tight_layout(); f.savefig(f"{ROOT}/figures/{n}.png"); plt.close(f); print(n)
def line(ax,D,c,m,col,lab,ls="-"): x=D["x"]; y,lo,hi=D["conds"][c][m]; ax.fill_between(x,lo,hi,color=col,alpha=.15,lw=0); ax.plot(x,y,color=col,lw=2,label=lab,ls=ls)
def forest(ax,rows,ref=None,cols=None):
    for i,(l,(m,lo,hi)) in enumerate(rows): c=cols[i] if cols else B; ax.plot([lo,hi],[-i,-i],color=c,lw=2); ax.plot(m,-i,"o",color=c,ms=7,mec="white")
    ax.set_yticks([-i for i in range(len(rows))],[r[0] for r in rows]); ax.grid(axis="y",visible=False)
    if ref is not None: ax.axvline(ref,color="#555",lw=1,ls="--")
# 1 drift versus selection
f,ax=plt.subplots(1,2,figsize=(9.5,3.4)); D=W["main"]
for a,(m,s,t) in zip(ax,(("div","sdiv","Effective number of strategies"),("units","sunits","Brain units that affect decisions"))): line(a,D,"A_base",m,B,"Evolving (bare world)"); line(a,D,"ALL",m,O,"Evolving (everything on)"); line(a,D,"A_base",s,G,"Neutral shadow (bare world)","--"); a.set_title(t); a.set_xlabel("Step"); a.set_ylim(0)
ax[0].set_ylim(0,42); ax[0].legend(loc="upper left"); save(f,"fig1_shadow")
# 2 fossils
iv=[("0.1|0.25","10→25k"),("0.25|0.5","25→50k"),("0.5|0.75","50→75k"),("0.75|1.0","75→100k")]; cs=[c for c in NM if c in S["assay_main"]]
f,ax=plt.subplots(1,4,figsize=(11,4),sharey=True,sharex=True)
for a,(k,t) in zip(ax,iv): forest(a,[(NM[c],[S["assay_main"][c]["fossil|"+k][q] for q in("mean","lo","hi")]) for c in cs],.5); a.set_title(t); a.set_xlim(0,1)
f.supxlabel("Share of the world held by the later population after competing (0.5 = no better)",fontsize=10); save(f,"fig2_fossils")
# 3 algorithms
D=W["algos"]; f,ax=plt.subplots(1,3,figsize=(11,3.5))
for a,m,t in zip(ax,("niches","best","held"),("Viable niches found (of 144)","Best net energy","Viable niches, held-out measure")):
    for c,col,ls in (("mapelites",A,"-"),("novelty_mc",O,"-"),("fitness",B,"-"),("novelty",O,":"),("random",G,"-"),("drift",G,":")): line(a,D,c,m,col,D["names"][c],ls)
    a.set_title(t); a.set_xlabel("Evaluations"); a.set_ylim(0)
ax[1].legend(fontsize=8,ncol=2,loc="upper left",bbox_to_anchor=(0,1)); ax[1].set_ylim(0,165); save(f,"fig3_algorithms")
# 4 cooperation
f,ax=plt.subplots(1,2,figsize=(9.5,3.6),sharey=True)
for a,d,t in zip(ax,("local","global"),("Offspring stay near parent","Offspring land anywhere")):
    for p,col,l,xs in (("b",B,"Benefit creates energy",(1,2,4,8)),("cons",O,"Benefit must come from local food",(2,4,8))):
        v=np.array([S["coop"][f"{p}{b}_{d}"]["metrics"]["share_rate"] for b in xs])*100; a.errorbar(xs,v[:,0],[v[:,0]-v[:,1],v[:,2]-v[:,0]],color=col,marker="o",lw=2,ms=7,label=l)
    q=S["coop"][f"free_{d}"]["metrics"]["share_rate"][0]*100; a.axhline(q,color=G,ls="--",label="Control: free, empty gesture"); a.set_xticks((1,2,4,8)); a.set_title(t); a.set_xlabel("Energy received per unit given")
ax[0].set_ylabel("Gifts per 100 encounters"); ax[1].legend(loc="upper left"); save(f,"fig4_cooperation")
# 5 niche construction with controls
P={**S["main"],**S.get("follow",{})}; order=[c for c in ("A_base","F_crossfeed","C_crossfeed_scrambled","C_crossfeed_constant","R_rich_1480","F_build","C_build_scrambled","R_rich_1880","F_both","R_rich_2080") if c in P]
f,ax=plt.subplots(1,2,figsize=(10,3.9),sharey=True)
for a,m,t in zip(ax,("strat_div","pop"),("Effective number of strategies","Population")): forest(a,[(NM[c],P[c]["metrics"][m]) for c in order],P["A_base"]["metrics"][m][0],[G if c[0] in "CR" else B for c in order]); a.set_title(t)
save(f,"fig5_niche")
# 6 knockouts
K=S.get("assay_ko")
if K:
    ks=[("none","Nothing (null)"),("noise","Internal noise"),("memory","Memory"),("signal","Hearing signals"),("kin","Telling kin apart"),("neighbor","Sensing neighbors"),("food_sense","Seeing food at a distance"),("attack","Attacking"),("build","Building")]; cs=[c for c in ("A_base","E_seasonal","E_shifting","D_coevolution","F_build","ALL") if c in K]
    f,ax=plt.subplots(2,3,figsize=(11,6),sharex=True,sharey=True)
    for a,c in zip(ax.flat,cs): forest(a,[(l,[K[c]["ko|"+k][q] for q in("mean","lo","hi")]) for k,l in ks],.5); a.set_title(NM[c]); a.set_xlim(0,1)
    f.supxlabel("Share of the world held by intact organisms against the same organisms with one capacity removed",fontsize=10); save(f,"fig6_knockouts")
# 7 long runs
if W.get("long",{}).get("x"):
    D=W["long"]; f,ax=plt.subplots(1,3,figsize=(11,3.4))
    for a,m,t in zip(ax[:2],("div","newp"),("Effective number of strategies","New behaviors established so far")):
        for c,col in (("A_base",B),("ALL",O)): line(a,D,c,m,col,NM[c])
        a.set_title(t); a.set_xlabel("Step"); a.set_ylim(0); a.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax[0].legend()
    for c,col,dx in (("A_base",B,-.06),("ALL",O,.06)):
        v=[S["assay_long"][c]["fossil|"+k] for k,_ in iv]; ax[2].errorbar(np.arange(4)+dx,[q["mean"] for q in v],[[q["mean"]-q["lo"] for q in v],[q["hi"]-q["mean"] for q in v]],color=col,marker="o",lw=2)
    ax[2].axhline(.5,color="#555",lw=1,ls="--"); ax[2].set_xticks(range(4),["100→250k","250→500k","500→750k","750k→1M"],fontsize=8); ax[2].set_ylim(0,1); ax[2].set_title("Later population's share vs earlier"); save(f,"fig7_long")
