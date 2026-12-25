"""Record, frame by frame, what the film shows. Nothing is staged: this is the stored extinct world (sharing x8, young scattered, seed 5)
and the branch from experiments/collapse.py that keeps only its most generous quarter.   python film/capture.py OUT.npz"""
import os, sys
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); sys.path[:0]=[ROOT,os.path.join(ROOT,"experiments")]
import ctypes as C, numpy as np
from emlab.engine import *; from emlab.record import found; from conditions import COOP
L=64; DX,DY=[0,1,0,-1],[-1,0,1,0]
class Cam:
    """accumulates one video frame: who stands where, how generous they are, and which neighbours exchanged gifts"""
    def __init__(s,w): s.w=w; s.gen={}; s.q=np.zeros(NASSAY,"f4"); s.a=np.zeros(NPROBE,"i4"); s.out=dict(t=[],n=[],who=[],h=[],v=[],gifts=[],rate=[]); s.recent=[]
    def generosity(s,ids):
        base=s.w.lib.gen_ptr()
        for k,i in enumerate(ids):
            if i not in s.gen: s.w.lib.do_assay(np.frombuffer((C.c_char*(NG*4)).from_address(base+k*NG*4),"f4"),s.q,s.a); s.gen[i]=float(s.q[6:8].mean())
        return np.array([s.gen[i] for i in ids],"f4")
    def frame(s,steps):
        h=np.zeros((L,L),"f4"); v=np.zeros((L,L),"f4"); g=0
        for _ in range(steps):
            if not s.w.n: break
            s.w.step(1); st,_j=s.w.stats(); s.recent=(s.recent+[(st["shares"],st["faced"])])[-100:]
            if not s.w.n: break
            o=s.w.orgs(); m=(o["act"]==5)&(o["target"]>=0); c,d=o["cell"][m],o["dir"][m]; x,y=c%L,c//L; g+=m.sum()
            for k,(X,Y,A) in enumerate(((x,y,v),(x,y,h),(x,y,v),(x,y,h))):
                q=d==k; xx=X[q]-(k==3); yy=Y[q]-(k==0); ok=(xx>=0)&(yy>=0)&~((k==1)&(xx==L-1))&~((k==2)&(yy==L-1)); np.add.at(A,(yy[ok],xx[ok]),1)
        who=np.full((L,L),-1,"f4")
        if s.w.n: o=s.w.orgs(); who.ravel()[o["cell"]]=s.generosity(o["id"].tolist())
        r=np.array(s.recent); k=max(steps,1); O=s.out
        for key,val in dict(t=s.w.t,n=s.w.n,who=who.astype("f2"),h=(h/k).astype("f2"),v=(v/k).astype("f2"),gifts=g/k,rate=r[:,0].sum()/max(r[:,1].sum(),1)).items(): O[key].append(val)
def schedule(marks):
    """(seconds, step) pairs -> steps to advance on each of the 30 frames per second"""
    t=np.arange(0,int(marks[-1][0]*30)+1)/30; s=np.round(np.interp(t,[m[0] for m in marks],[m[1] for m in marks])).astype(int); return np.diff(s)
MAIN=[(0,0),(4,120),(9,700),(14,1400),(48,9650),(52,9880),(58,10040),(63,10324),(63.2,10324)]
if __name__=="__main__":
    w,_=found(Config(**dict(COOP["b8_global"],shadow=0)),5); cam=Cam(w); res={}
    for k in schedule(MAIN): cam.frame(int(k))
    assert w.t==10324 and w.n==0; res.update({"main_"+k:np.array(v) for k,v in cam.out.items()})
    w,_=found(Config(**dict(COOP["b8_global"],shadow=0)),5); peak=0      # same branching rule as experiments/collapse.py
    while True:
        w.step(100); s,_j=w.stats(); x=s["shares"]/max(s["faced"],1); peak=max(peak,x if w.n>3000 else 0)
        if w.n>3000 and peak>.35 and x<.25: break
    snap,t0=w.save(),w.t; res["branch_t"]=t0
    for arm in ("same","givers"):
        w.load(snap)
        if arm=="givers":
            q=w.assay()[0][:,6:8].mean(1); G=w.genomes(); rng=np.random.default_rng(5); keep=G[np.argsort(-q)[:len(G)//4]]
            w._arr(w.lib.gen_ptr(),"f4",(w.n,NG))[:]=keep[rng.integers(0,len(keep),len(G))]; w.lib.cfg_ptr().contents.mut=0.0
        cam=Cam(w)
        for k in schedule([(0,0),(11,10324-t0),(13,10324-t0+300)]): cam.frame(int(k))
        res.update({f"{arm}_"+k:np.array(v) for k,v in cam.out.items()}); print(arm,w.t,w.n)
    np.savez_compressed(sys.argv[1],**res)
