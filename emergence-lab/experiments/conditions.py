"""Every experimental condition, declared in one place. BASE = resource competition only; each condition adds one mechanism."""
BASE=dict(env=0,crossfeed=0,build=0,share=0,attack=0,signal=0)
BIO=dict(share=1,attack=1,signal=1)
MAIN={
 "A_base":{},
 "E_seasonal":dict(env=1), "E_shifting":dict(env=2),
 "D_coevolution":BIO,
 "F_crossfeed":dict(crossfeed=1), "F_build":dict(build=1), "F_both":dict(crossfeed=1,build=1),
 "C_crossfeed_scrambled":dict(crossfeed=2), "C_build_scrambled":dict(build=2),
 "C_crossfeed_constant":dict(crossfeed=3,waste_supply=0.0053),   # same flux as F_crossfeed (measured on seeds 901-903), not made by organisms
 "ALL":dict(env=2,crossfeed=1,build=1,**BIO),
}
MAIN={k:dict(BASE,**v) for k,v in MAIN.items()}
COOP={}
for disp,dn in ((0,"local"),(1,"global")):
    for b in (1,2,4,8): COOP[f"b{b}_{dn}"]=dict(BASE,share=1,share_b=float(b),dispersal=disp)
    for b in (2,4,8): COOP[f"cons{b}_{dn}"]=dict(BASE,share=4,share_b=float(b),dispersal=disp)   # same benefit, but no free energy
    COOP[f"free_{dn}"]=dict(BASE,share=3,dispersal=disp)      # act costs nothing, does nothing
    COOP[f"waste_{dn}"]=dict(BASE,share=2,dispersal=disp)     # donor pays, nobody receives
ALGS=["random","drift","fitness","novelty","novelty_mc","mapelites"]
# Follow-ups prompted by the adversarial review
FOLLOW={
 "R_rich_1480":dict(BASE,regrow=0.0077),   # bare world fed until its population matches F_crossfeed
 "R_rich_1880":dict(BASE,regrow=0.0098),   # ... matches F_build
 "R_rich_2080":dict(BASE,regrow=0.0108),   # ... matches F_both
 "D_attack_only":dict(BASE,attack=1),      # which part of the biotic package matters?
}
MEMORY={"M_static_none":dict(BASE,memory=0),"M_seasonal_none":dict(BASE,env=1,memory=0),"M_shifting_none":dict(BASE,env=2,memory=0)}   # evolve without memory, then compete against A_base / E_*
