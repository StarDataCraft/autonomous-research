import os, sys, json, subprocess, shutil
import numpy as np, pytest
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); sys.path[:0]=[R,os.path.join(R,"experiments")]
from emlab.engine import *; from emlab.engine import random_genome, mutate, NTR, NH
from emlab.compete import compete, knockout
from emlab.record import record
from conditions import MAIN, COOP
def test_same_seed_same_world():
    h=[]
    for s in (5,5,6): w=World(Config(),s); w.step(1500); h.append(w.hash())
    assert h[0]==h[1]!=h[2]
def test_measurement_does_not_touch_dynamics():
    a=World(Config(),3); a.step(1000); h=a.hash()
    b=World(Config(shadow=0),3)
    for _ in range(10): b.step(100); b.assay(); b.pop_ham(); b.stats()
    assert b.hash()==h
def test_checkpoint_resume_is_exact():
    w=World(Config(env=3),4); w.step(700); s=w.save(); w.step(900); h=w.hash(); t=w.t
    w=World(Config(),99); w.load(s); assert w.t==700; w.step(900); assert (w.hash(),w.t)==(h,t)
def test_occupancy_and_energy_invariants():
    w=World(Config(),2)
    for _ in range(20):
        w.step(100); o=w.orgs(); assert len(set(o["cell"]))==len(o); assert (o["e"]>0).all(); assert np.isfinite(o["e"]).all()
        assert (w.field(0)>=0).all() and w.field(0).max()<=1.0001 and w.field(3).max()<=1
def test_no_mutation_means_clones():
    w=World(Config(mut=0.0,n0=0),2); g=random_genome(w.lib,3); 
    for _ in range(50): w.place(g)
    w.step(50); assert w.n==0 or (w.genomes()==g).all()
def test_mutation_is_heritable_and_bounded():
    w=World(Config(),1); g=random_genome(w.lib,3); m=mutate(w.lib,g,4); assert (g!=m).any()
    for i in range(300): m=mutate(w.lib,m,i,5.0)
    assert m[:NTR].min()>=0 and m[:NTR].max()<=1 and set(np.unique(m[NTR:NTR+NH]))<={0,1} and np.abs(m[NTR+NH:]).max()<=4.25
def test_disabled_mechanisms_do_nothing():
    w=World(Config(**MAIN["A_base"]),1); w.step(3000); s,_=w.stats()
    assert s["attacks"]==s["shares"]==s["builds"]==s["waste"]==0 and w.field(2).max()==0 and w.field(3).max()==0
def _pair(share,b):
    """two adjacent organisms forced to always share"""
    w=World(Config(n0=0,repro=0,share=share,share_b=b,share_c=.1,hazard=0.0,shadow=0,crossfeed=0,regrow=0.0),1)
    g=np.zeros(NG,"f4"); g[:3]=.3; g[-10+5]=5   # bias on SHARE
    for i in range(1200): w.place(g,2.0)
    e0=w.orgs()["e"].sum()+0; f0=(w.field(0)+w.field(1)).sum(); w.step(1); s,_=w.stats()
    cost=w.n*0; return w,e0,f0,s
def test_sharing_energy_accounts():
    base=_pair(2,1.0); E=lambda r:float(r[0].orgs()["e"].astype("f8").sum()); n=base[3]["shares"]; assert n>100
    lost=E(base)                                   # donor pays, nobody gains
    assert E(_pair(1,1.0))==pytest.approx(lost+.1*n,rel=1e-4)
    assert E(_pair(1,4.0))==pytest.approx(lost+.4*n,rel=1e-4)      # pump: creates energy
    r=_pair(4,4.0); f1=(r[0].field(0)+r[0].field(1)).sum()
    assert E(r)-lost-.1*n==pytest.approx(r[2]-f1,rel=2e-2)          # conserving: bonus equals food removed
def test_mean_productivity_equal_across_environments():
    for e in (0,2,3):
        w=World(Config(env=e),7); w.step(2100); assert w.field(4).mean()==pytest.approx(1,abs=1e-3) and w.field(5).mean()==pytest.approx(1,abs=1e-3)
def test_selection_changes_behavior_relative_to_shadow():
    """evolved genomes beat genomes that drifted for exactly the same number of births and deaths"""
    w=World(Config(**MAIN["A_base"]),1); w.step(12000); real,sh=w.genomes(),w.shadow_genomes(); assert w.ns==w.n
    assert compete(Config(**MAIN["A_base"]),sh,real,5,T=1000)>.9
def test_null_competition_is_fair_and_viable_beats_random():
    w=World(Config(**MAIN["A_base"]),1); w.step(8000); G=w.genomes(); c=Config(**MAIN["A_base"])
    f=[compete(c,G,G,s,T=1000) for s in range(6)]; assert abs(np.mean(f)-.5)<.1
    lib=w.lib; bad=np.array([random_genome(lib,i) for i in range(200)]); assert compete(c,bad,G,1,T=1500)>.9
def test_knockout_only_touches_its_target():
    w=World(Config(),1); G=np.array([random_genome(w.lib,i) for i in range(20)]); inp=np.random.default_rng(0).normal(size=18).astype("f4"); out=np.zeros(11,"f4")
    inp[15:17]=0
    for g,k in zip(G,knockout(G,"memory_input")):
        a=out.copy(); b=out.copy(); w.lib.think_ext(g.copy(),inp,a); w.lib.think_ext(k.copy(),inp,b); assert np.array_equal(a,b)
def test_record_schema_and_reproducibility():
    r=[record(Config(),1,3000,fossil_at=[2000]) for _ in range(2)]
    assert json.loads(str(r[0]["meta"]))["hash"]==json.loads(str(r[1]["meta"]))["hash"]; assert r[0]["fossil_2000"].shape==(300,NG) and r[0]["code"].shape==(3,400)
def test_all_conditions_are_valid_configs():
    for c in list(MAIN.values())+list(COOP.values()): Config(**c)
@pytest.mark.skipif(not shutil.which("node") or not os.path.exists(R+"/build/engine.wasm"),reason="needs node and wasm build")
def test_browser_build_is_bit_identical_to_native():
    cfgs=[(Config(env=2,shadow=0),11,3000),(Config(env=1,crossfeed=2,share=4,share_b=4.0),12,2000)]
    js=subprocess.run(["node",R+"/tests/wasm_hash.mjs",json.dumps([[list(map(float,c.values())),s,t] for c,s,t in cfgs])],capture_output=True,text=True,check=True).stdout.split()
    for (c,s,t),h in zip(cfgs,js): w=World(c,s); w.step(t); assert w.hash()==int(h)
def test_founding_failure_is_retried_and_logged():
    m=json.loads(str(record(Config(**MAIN["D_coevolution"]),1,2000)["meta"])); assert m["refound"]>=1 and m["extinct_t"]==-1
