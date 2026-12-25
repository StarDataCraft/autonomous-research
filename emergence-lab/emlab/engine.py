"""Python binding to the C engine. One World per process (the engine holds a single static world)."""
import ctypes as C, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.join(HERE, "..", "build", "engine.so")
NG, NACT, NPROBE, NASSAY, NTR, NH = 258, 7, 32, 24, 16, 8
ACTIONS = ["forward", "left", "right", "eat", "attack", "share", "build"]
ASSAY_NAMES = ["dietA","dietB","dietC","move_when_empty","attack_kin","attack_nonkin","share_kin","share_nonkin","build","memory_use",
 "signal_use","units_active","units_effective","range","speed","weapon","armor","topt","repro_threshold","offspring_fraction",
 "eat_on_food","food_tropism","repertoire","memory_gain"]
_I = "L n0 env crossfeed build share attack signal memory dispersal shadow repro blobs shift_every period reserved".split()
_F = ("regrow rmax season_amp temp_amp mut share_b share_c build_gain build_cost build_decay waste waste_decay waste_supply c_base c_move "
      "c_range c_hidden c_weapon c_attack c_signal c_temp c_repro hazard meat_eff steal max_age gamma_generalist c_mem").split()
class CConfig(C.Structure):
    _fields_ = [(k, C.c_int32) for k in _I] + [(k, C.c_float) for k in _F]
ORG_DTYPE = np.dtype([("cell","i4"),("dir","i4"),("e","f4"),("m0","f4"),("m1","f4"),("sig","f4"),("hurt","f4"),("id","u4"),("parent","u4"),
 ("founder","u4"),("birth","u4"),("mk0","u4"),("mk1","u4"),("code","u4"),("act","i4"),("target","i4"),("team","i4"),("gen","i4"),
 ("inA","f4"),("inB","f4"),("inC","f4"),("inMeat","f4"),("given","f4"),("got","f4"),("nact","i4",(7,)),("noff","i4"),("dist","f4"),("tsum","f4")])
STATS = ["births","d_starve","d_age","d_kill"]+["a_"+a for a in ACTIONS]+["inA","inB","inC","meat","shares","share_ham","faced","faced_ham",
 "attacks","attack_ham","hits","steps","popsum","waste","gensum","share_low","lifesum","builds","_x","blocked"]
CONFIG_VERSION = 1
DEFAULT = dict(L=64, n0=1500, env=0, crossfeed=1, build=1, share=1, attack=1, signal=1, memory=1, dispersal=0, shadow=1, repro=1,
 blobs=10, shift_every=500, period=4000, reserved=0,
 regrow=0.006, rmax=1.0, season_amp=0.8, temp_amp=0.25, mut=1.0, share_b=1.0, share_c=0.1, build_gain=2.0, build_cost=0.05, build_decay=0.002,
 waste=0.5, waste_decay=0.01, waste_supply=0.0, c_base=0.02, c_move=0.02, c_range=0.002, c_hidden=0.002, c_weapon=0.02, c_attack=0.03,
 c_signal=0.004, c_temp=4.0, c_repro=0.1, hazard=0.002, meat_eff=0.7, steal=0.5, max_age=1000.0, gamma_generalist=1.0, c_mem=0.002)
class Config(dict):
    def __init__(self, **kw):
        bad = set(kw) - set(DEFAULT)
        if bad: raise KeyError(f"unknown config keys {bad}")
        super().__init__(DEFAULT, **kw)
_f = np.ctypeslib.ndpointer(np.float32, flags="C"); _i = np.ctypeslib.ndpointer(np.int32, flags="C"); _u = np.ctypeslib.ndpointer(np.uint32, flags="C")
def _load():
    l = C.CDLL(SO)
    l.init.argtypes=[C.c_uint32]; l.step.argtypes=[C.c_int32]; l.cfg_ptr.restype=C.POINTER(CConfig)
    for n in ("org_ptr","gen_ptr","sgen_ptr","field_ptr","stat_ptr","jh_ptr"): getattr(l,n).restype=C.c_void_p
    l.place.argtypes=[_f,C.c_float,C.c_int32]; l.eval_solo.argtypes=[_f,C.c_uint32,C.c_int32,_f]; l.eval_solo.restype=C.c_float
    l.pop_ham.restype=C.c_float; l.do_assay.argtypes=[_f,_f,_i]; l.do_assay.restype=C.c_uint32
    l.assay_pop.argtypes=[C.c_int32,_f,_i,_u]; l.rand_genome.argtypes=[_f,C.c_uint32]; l.mut_genome.argtypes=[_f,C.c_uint32,C.c_float]
    l.save.argtypes=[C.c_char_p]; l.load.argtypes=[C.c_char_p]; l.hash.restype=C.c_uint32; l.get_toff.restype=C.c_float
    l.perturb.argtypes=[C.c_int32,C.c_float]; l.think_ext.argtypes=[_f,_f,_f]
    assert l.get(4)==ORG_DTYPE.itemsize and l.get(5)==NG and l.get(7)==C.sizeof(CConfig)
    return l
class World:
    def __init__(self, cfg=None, seed=1, start=True):
        self.lib=_load(); self.set_config(cfg or Config()); self.seed=seed
        if start: self.lib.init(seed)
    def set_config(self, cfg):
        self.cfg=dict(cfg); c=self.lib.cfg_ptr().contents
        for k,v in cfg.items(): setattr(c,k,v)
    def step(self,n=1): self.lib.step(n)
    n=property(lambda s:s.lib.get(0)); t=property(lambda s:s.lib.get(1)); ns=property(lambda s:s.lib.get(2)); extinct_t=property(lambda s:s.lib.get(3))
    def _arr(self,p,dt,shape):
        nb=int(np.prod(shape))*np.dtype(dt).itemsize
        return np.frombuffer((C.c_char*max(nb,1)).from_address(p),dtype=dt,count=int(np.prod(shape))).reshape(shape)
    def orgs(self): return self._arr(self.lib.org_ptr(),ORG_DTYPE,(self.n,)).copy()
    def genomes(self): return self._arr(self.lib.gen_ptr(),"f4",(self.n,NG)).copy()
    def shadow_genomes(self): return self._arr(self.lib.sgen_ptr(),"f4",(self.ns,NG)).copy()
    def field(self,k): L=self.cfg["L"]; return self._arr(self.lib.field_ptr(k),"f4",(L,L)).copy()
    def stats(self,reset=True):
        s=dict(zip(STATS,self._arr(self.lib.stat_ptr(),"f8",(len(STATS),)).tolist())); s.pop("_x")
        jh=self._arr(self.lib.jh_ptr(),"f8",(4,NACT)).copy()
        if reset: self.lib.reset_stats()
        return s,jh
    def assay(self,which=0):
        n=self.ns if which else self.n
        q=np.zeros((n,NASSAY),"f4"); a=np.zeros((n,NPROBE),"i4"); c=np.zeros(n,"u4")
        if n: self.lib.assay_pop(which,q,a,c)
        return q,a,c
    def place(self,g,e=1.5,team=0): return self.lib.place(np.ascontiguousarray(g,"f4"),e,team)
    def eval_solo(self,g,seed,steps):
        bd=np.zeros(6,"f4"); return self.lib.eval_solo(np.ascontiguousarray(g,"f4"),seed,steps,bd),bd
    def save(self): b=C.create_string_buffer(self.lib.save_size()); self.lib.save(b); return b.raw
    def load(self,b): self.lib.load(b); c=self.lib.cfg_ptr().contents; self.cfg={k:getattr(c,k) for k,_ in CConfig._fields_}
    def hash(self): return self.lib.hash()
    def pop_ham(self,k=2000): return self.lib.pop_ham(k)
def random_genome(lib,seed): g=np.zeros(NG,"f4"); lib.rand_genome(g,seed); return g
def mutate(lib,g,seed,m=1.0): g=np.array(g,"f4"); lib.mut_genome(g,seed,m); return g
def decode_code(c):
    c=int(c); return ["A","B","C","G"][c&3]+"".join(ch if c>>b&1 else "-" for b,ch in ((2,"m"),(3,"k"),(4,"s"),(5,"b"),(6,"M"),(7,"S")))
