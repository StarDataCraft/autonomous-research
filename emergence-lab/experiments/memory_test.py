"""Populations that evolved WITH memory against populations that evolved WITHOUT it for the same number of steps, in the same kind of world.
Every seed pair is independent, so unlike a knockout this does not penalise the loser for losing a co-adapted part."""
import json, multiprocessing as mp, os, sys
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); sys.path[:0]=[ROOT,os.path.dirname(os.path.abspath(__file__))]
import numpy as np
from emlab.compete import compete,knockout; from emlab.analysis import load
P={"static":("A_base","M_static_none"),"seasonal":("E_seasonal","M_seasonal_none"),"shifting":("E_shifting","M_shifting_none")}
def one(a):
    e,i,j=a; m,n=D[e][0][i],D[e][1][j]; cfg=m["meta"]["cfg"]; g,h=m["fossil_100000"],knockout(n["fossil_100000"],"memory"); s=1000*i+j
    return dict(env=e,i=i,j=j,win=float(np.nanmean([compete(cfg,h,g,s,T=3000),1-compete(cfg,g,h,s+7,T=3000)])))
if __name__=="__main__":
    D={e:(load("main",a),load("memory",b)) for e,(a,b) in P.items()}
    with mp.Pool(2) as p: json.dump(p.map(one,[(e,i,(i+k)%8) for e in P for i in range(8) for k in range(4)]),open(ROOT+"/results/memory_test.json","w"))
