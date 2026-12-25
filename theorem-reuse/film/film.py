"""The Shuffle / 洗牌: a film in which every dot is a real theorem and the correlation is a pitch.
python3 film.py sheet OUT          contact sheets (both languages)
python3 film.py sound OUT          soundtrack only
python3 film.py render OUT         1080p30 films, sound and subtitles for both languages"""
import sys,os,subprocess,ctypes,json,math
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,cv2
from PIL import Image,ImageDraw,ImageFont
from scipy.stats import rankdata
from scipy.signal import fftconvolve
cv2.setNumThreads(1)
HERE=os.path.dirname(os.path.abspath(__file__));RES=HERE+'/../results/';W,H,FPS,DUR=1920,1080,30,92
BL,OR,GY,WH,MU=(66,150,255),(255,128,56),(96,108,128),(240,242,246),(158,168,184)
so='/tmp/splat_film.so';subprocess.run(['gcc','-O3','-march=native','-ffast-math','-shared','-fPIC',HERE+'/splat.c','-o',so,'-lm'],check=True);LIB=ctypes.CDLL(so)
F=lambda a:np.ascontiguousarray(a,np.float32)
def splat(im,x,y,a,r,c):
    n=len(x);x,y=F(x),F(y);a=F(np.broadcast_to(a,n));r=F(np.broadcast_to(r,n));c=np.ascontiguousarray(np.broadcast_to(np.asarray(c,np.uint8)[...,::-1],(n,3)))
    p=lambda v:v.ctypes.data_as(ctypes.c_void_p);LIB.splat(p(im),W,H,n,p(x),p(y),p(a),p(r),p(c))
sm=lambda t,a,b:(lambda k:k*k*(3-2*k))(np.clip((t-a)/(b-a),0,1))
win=lambda t,a,b,f=.5:float(sm(t,a,a+f)*(1-sm(t,b-f,b)))
rng=np.random.default_rng(7)
# ---------------- data
S=pd.read_csv(RES+'viz_setmm.csv.gz');M=pd.read_csv(RES+'viz_mathlib.csv.gz');CI=json.load(open(RES+'ci_extra.json'))
S['g']=np.where(S.celebrated==1,2,np.where(S.n>=S.n.quantile(.98),1,0));S=S.sort_values('g',kind='stable').reset_index(drop=True)
lx=lambda v:170+(np.asarray(v)+25)/150*1580;ly=lambda n:800-(np.log10(np.where(np.asarray(n)==0,.4,n))+.4)/4.6*660
SX=lx(S.I0.values);SY=ly(S.n.values)+np.where(S.g==0,rng.uniform(-12,12,len(S)),0);SG=S.g.values
SC=np.array([GY,BL,OR])[SG];SA=np.array([.32,.8,1.])[SG];SR=np.array([1.1,1.9,5.5])[SG]
SWEEP=(16.5,21.5);ST=SWEEP[0]+(SX-SX.min())/(SX.max()-SX.min())*(SWEEP[1]-SWEEP[0])
i_syl=S.index[S.name=='syl'][0];i_pnt=S.index[S.name=='pnt'][0]
NC=int(S.n[i_syl]);gk=np.arange(NC);gr=np.sqrt((gk+.5)/NC)*330;ga=gk*2.399963;BX,BY=960+gr*np.cos(ga),440+gr*np.sin(ga)
BT=7.6+3.6*(gk/NC)**.45
n0=np.log2(M.n.values.astype(float));lp=np.log2(M.P.values.astype(float));cx=np.log2(M.P.values/M.S.values)
sh=[n0,rng.permutation(n0),rng.permutation(n0)];mj=rng.uniform(-.06,.06,(2,len(M)));MX=620+(cx+mj[0]*2+7)/13.5*1160;my=lambda v:800-(v+mj[1]+.4)/16.5*690
rx=rankdata(cx);rx=(rx-rx.mean())/rx.std()
def rho(v): r=rankdata(v);return float((rx*(r-r.mean())).mean()/r.std())
T1,T2,T3=(44.5,49.5),(54.2,57.4),(65.2,68.4);off=rng.uniform(0,1,len(M))
def mlstate(t):
    def mv(T,o=off): k=np.clip((t-T[0]-o*(T[1]-T[0])*.72)/((T[1]-T[0])*.28),0,1);return k*k*(3-2*k)
    if t<T1[0]: return n0+lp
    if t<T2[0]: k=mv(T1);return sh[0]*(1-k)+sh[1]*k+lp
    if t<T3[0]: k=mv(T2);return sh[1]*(1-k)+sh[2]*k+lp
    k=mv(T3);return (sh[2]+lp)*(1-k)+n0*k
A=pd.read_csv(RES+'cohorts.csv.gz',usecols=['T','I','n_ext']);B=pd.read_csv(RES+'e6_mathlib.csv.gz',usecols=['T','I','n_ext']);Q=[]
for d,x0,seed in((A,200,1),(B,1030,2)):
    q=d.I.round(12).groupby(d['T']).transform(lambda v:pd.qcut(v.rank(method='first'),5,labels=False)).values.astype(int);r=np.random.default_rng(seed);hit=d.n_ext.values>0
    rank=np.zeros(len(d))
    for k in range(5): ix=np.where(q==k)[0];rank[ix]=r.permutation(len(ix))/len(ix)
    # reused theorems settle at the bottom of each column, so the lit height is the share
    key=np.where(hit,rank-2,rank);h=np.zeros(len(d))
    for k in range(5): ix=np.where(q==k)[0];h[ix[np.argsort(key[ix])]]=np.arange(len(ix))/len(ix)
    Q.append(dict(x=x0+q*142+r.uniform(0,108,len(d)),y=790-h*560,x0=x0,hit=hit,q=q,t=74.2+r.uniform(0,2.6,len(d)),share=[100*hit[q==k].mean() for k in range(5)]))
assert all(abs(Q[0]['share'][k]-100*CI['setmm_quintiles_of_I'][str(k)]['reused'])<.06 for k in range(5))
LIT=lambda j,k:78.2+k*.42+(3 if j else 0)
# ---------------- text
FT={}
def font(sz,b): 
    if (sz,b) not in FT: FT[sz,b]=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-%s.ttc'%('Bold' if b else 'Regular'),sz,index=2)
    return FT[sz,b]
TC={}
def patch(s,sz,b):
    if (s,sz,b) not in TC:
        f=font(sz,b);bb=f.getbbox(s,anchor='ls');w,h=bb[2]-bb[0]+4,int(sz*1.5);im=Image.new('L',(w,h));ImageDraw.Draw(im).text((2-bb[0],int(sz*1.1)),s,font=f,fill=255,anchor='ls');TC[s,sz,b]=np.asarray(im)
    return TC[s,sz,b]
def put(im,s,x,y,sz,col,al=1,b=False,anc='m'):
    if al<=.004: return
    p=patch(s,sz,b);h,w=p.shape;x=int(x-(w/2 if anc=='m' else w if anc=='r' else 0));y=int(y-sz*1.1);x0,y0,x1,y1=max(x,0),max(y,0),min(x+w,W),min(y+h,H)
    if x1<=x0 or y1<=y0: return
    a=(p[y0-y:y1-y,x0-x:x1-x,None].astype(np.float32)*(al/255));r=im[y0:y1,x0:x1];r[:]=(r*(1-a)+np.array(col[::-1],np.float32)*a).astype(np.uint8)
CAP=[ # start, end, zh, en
(.6,5.6,'素数定理，数学里最著名的定理之一。','The Prime Number Theorem, one of the most famous in mathematics.'),
(6.2,12.9,'这条不起眼的小规则，却有 15,366 个证明用到它。','This humble little rule is used by 15,366 proofs.'),
(14.4,19.6,'一个证明库里的 43,600 个定理。越高，用到它的证明越多。','43,600 theorems in one proof library. Higher means more proofs use it.'),
(20,26.2,'橙色是 83 个著名定理。没有一个进入引用最多的 2%。','Orange: 83 celebrated theorems. None is in the 2% most cited.'),
(27.2,32.2,'那么，能不能在诞生时就认出重要的定理？','So can we recognise an important theorem at birth?'),
(32.6,37.4,'近来的一个提议：看压缩度。陈述越短、证明越长，分越高。','One recent proposal: compression. A short statement with a long proof scores high.'),
(37.8,41,'论文报告：它与“效用”的相关系数是 0.756。看起来很强。','A paper reports a 0.756 correlation with "utility". That looks strong.'),
(41.4,44.3,'我们重算了 77,405 个 Mathlib 定理。请记住这个音。','We recomputed it for 77,405 Mathlib theorems. Remember this note.'),
(44.6,49.4,'现在把引用数全部洗牌，让每个定理拿到别人的引用数。','Now shuffle the citations. Every theorem gets someone else\'s count.'),
(49.8,54,'数据已经乱了，音却几乎没变。','The data are scrambled. The note has hardly moved.'),
(54.3,57.9,'再洗一次。','Shuffle again.'),
(58.4,64.8,'原因很简单：证明长度同时出现在两边。','The reason is simple: proof length is on both sides.'),
(65.2,71,'拿掉它，换回真实引用数。音掉下去了。','Remove it and restore the real citations. The note falls.'),
(72,77.9,'真正的检验：诞生时按压缩度分五组，等两三年，看谁被别人用到。','A fair test: sort newborn theorems by compression, wait 2–3 years, see who gets used.'),
(78.2,81,'第一个库：压缩度越高，越少被别人用到。','First library: the more compressed, the less often others use it.'),
(81.2,84.6,'第二个库：几乎没有差别。','Second library: almost no difference.'),
(85.4,91.6,'受人景仰，和被人使用，是两种不同的重要。','Being admired and being used are two kinds of importance.')]
RHO={}
def rh(t):
    t=float(t) # numpy booleans add as OR, which would freeze the stage counter
    k=round(t*FPS)
    if k not in RHO: RHO[k]=rho(mlstate(t)) if any(a<=t<=b for a,b in(T1,T2,T3)) else rho(mlstate(t)) if t<T1[0] else RHO.setdefault('c%d'%((t>T1[1])+(t>T2[1])+(t>T3[1])),rho(mlstate(t)))
    return RHO[k]
fmt=lambda v:('%.3f'%v).replace('-','−')
def box(im,x,y,w,h,col,al,fill=.18):
    if al<=.004: return
    r=im[y-4:y+h+4,x-4:x+w+4];o=r.copy();c=tuple(int(v) for v in col[::-1]);cv2.rectangle(o,(4,4),(4+w,4+h),tuple(int(v*fill) for v in c),-1);cv2.rectangle(o,(4,4),(4+w,4+h),c,3,cv2.LINE_AA);cv2.addWeighted(o,al,r,1-al,0,r)
def land(im,t,al,reveal=False,pulse=0):
    k=np.clip((t-ST)/.5,0,1) if reveal else 1.
    a=SA*al*k;r=SR*(1+(2.2*np.clip(1-(t-ST)/.9,0,1)*(t>ST)*(SG==2) if reveal else pulse*(SG==2)))
    splat(im,SX,SY,a,r,SC)
def base(t):
    """returns the shared picture and the text drawn on top: (zh,en,x,y,size,color,alpha,bold,anchor)"""
    im=np.empty((H,W,3),np.uint8);im[:]=(20,14,11);L=[];tx=lambda z,e,x,y,s,c=WH,a=1,b=False,n='m':L.append((z,e,x,y,s,c,a,b,n))
    if t<6: # the famous theorem
        a=win(t,.3,5.9,.6);splat(im,[960],[400],a,9+1.5*math.sin(t*2.5),OR);tx('素数定理','Prime Number Theorem',960,250,64,WH,a,True);b=a*float(sm(t,2.3,3));tx('0','0',960,600,150,OR,b,True);tx('个证明用到它（Metamath 证明库）','proofs in the Metamath library use it',960,680,38,MU,b)
    if 5.8<t<16.4: # the tool
        a=win(t,6,13.2,.5);c=sm(t,13,14.8);k=np.clip((t-BT)/.35,0,1);zx,zy=SX[i_syl],SY[i_syl]
        splat(im,BX*(1-c)+zx*c,BY*(1-c)+zy*c,k*(.85-.8*c)*(1-sm(t,15.6,16.4)),1.9+2.2*(1-k),BL);splat(im,[960*(1-c)+zx*c],[440*(1-c)+zy*c],float(sm(t,6,6.5))*(1-sm(t,16,16.4)),7,WH)
        tx('“A 推出 B，B 推出 C，所以 A 推出 C”','A gives B, B gives C, so A gives C',960,72,42,WH,a,True);tx(f'{int((t>BT).sum()):,}',f'{int((t>BT).sum()):,}',960,852,72,BL,a,True)
    if 14.4<t<33:
        d=1-.8*float(sm(t,26.4,27.6));al=d*(1-float(sm(t,32,33)));land(im,t,al,reveal=t<SWEEP[1]+1.5)
        g=float(sm(t,15,16))*(1-float(sm(t,26.2,27)))
        for v in(0,1,10,100,1000,10000): tx(f'{v:,}',f'{v:,}',150,float(ly(np.array(v)))+9,24,MU,g*.9,False,'r')
        tx('压缩度更高 →','more compressed →',1750,862,26,MU,g,False,'r');q=float(sm(t,20.4,21))*(1-float(sm(t,26.2,27)));p=lambda n:(SX[S.index[S.name==n][0]],SY[S.index[S.name==n][0]])
        x,y=p('pnt');tx('素数定理','Prime Number Theorem',x+16,y-22,28,OR,q,True);x,y=p('nnind');tx('数学归纳法','Mathematical induction',x+16,y+8,28,OR,q,True,'l');tx('syl','syl',SX[i_syl]-14,SY[i_syl]+8,28,BL,q,True,'r')
    f=win(t,32.6,41.2,.5)
    if f>0: # the proposal
        s=float(sm(t,37.8,38.6));y=380
        tx('压缩度','Compression',585,y+12,54,WH,f,True);tx('=','=',835,y+12,54,MU,f);box(im,915,y-100,420,92,OR,f);tx('证明长度','proof length',1125,y-38,44,WH,f);cv2.line(im,(915,y+6),(1335,y+6),tuple(int(20+(v-20)*f) for v in WH),3,cv2.LINE_AA);box(im,915,y+20,420,92,GY,f);tx('陈述长度','statement length',1125,y+82,44,WH,f)
        tx('与“效用”的相关系数','correlation with "utility"',800,690,42,MU,f*s,False);tx('arXiv:2609.28603','arXiv:2609.28603',1330,770,26,MU,f*s);tx('0.756','0.756',1330,712,110,WH,f*s,True)
    m=float(sm(t,41,42.2))*(1-float(sm(t,71,72)))
    if m>0:
        dim=1-.86*float(sm(t,58.2,59)*(1-sm(t,64.4,65.2)));v=mlstate(t);u=np.zeros(len(M))
        for T in(T1,T2,T3): u=np.maximum(u,np.clip(1-np.abs((t-T[0]-(off*.72+.14)*(T[1]-T[0]))/((T[1]-T[0])*.16)),0,1))
        col=np.array(BL)*(1-u[:,None])+np.array(OR)*u[:,None] if u.any() else BL
        splat(im,MX,my(v),(.16-.03*u)*m*dim,1.25+.5*u,col);r=rh(t);g=m*(dim-.14)/.86
        tx('相关系数 ρ','correlation ρ',110,330,38,MU,g,False,'l');tx(fmt(r),fmt(r),100,460,118,WH,g,True,'l')
        yb=lambda q:760-(q+.1)*230;cv2.line(im,(118,int(yb(-.1))),(118,int(yb(1)-0)),tuple(int(20+(q-20)*g*.5) for q in MU),2,cv2.LINE_AA);splat(im,[118],[yb(r)],g,11,OR);tx('音高','pitch',146,yb(r)+11,30,MU,g,False,'l')
        z=t>66.8;tx('压缩度 →','compression →',1770,862,26,MU,g,False,'r');tx('↑ 只看引用数' if z else '↑ 效用','↑ citations only' if z else '↑ utility',620,92,26,MU,g*(1 if not 65.6<t<68 else abs(t-66.8)/1.2),False,'l')
    e=win(t,58.6,64.8,.5)
    if e>0:
        g=.5+.5*math.sin((t-60)*5) if 60<t<63.6 else 0
        for y,z,en,parts in((330,'压缩度','Compression',(('证明长度','proof length',OR),('÷','÷',None),('陈述长度','statement length',GY))),(560,'效用','Utility',(('引用数','citations',BL),('×','×',None),('证明长度','proof length',OR)))):
            tx(z,en,410,y+18,50,WH,e,True);tx('=','=',640,y+18,50,MU,e);x=700
            for a,b,c in parts:
                if c is None: tx(a,b,x+35,y+18,50,MU,e);x+=70
                else: box(im,x,y-54,400,108,c,e,.18+(.32*g if c is OR else 0));tx(a,b,x+200,y+16,44,WH,e,c is OR);x+=400
    d=float(sm(t,72.4,73.2))*(1-float(sm(t,84.4,85.4)))
    if d>0:
        for j,q in enumerate(Q):
            fall=np.clip((t-q['t'])/1.0,0,1);fall=1-(1-fall)**3;lit=np.array([np.clip((t-LIT(j,k))/.4,0,1) for k in range(5)])[q['q']]*q['hit'];c=np.array([BL,(0,200,160)][j])
            splat(im,q['x'],q['y']-(1-fall)*(q['y']+40),(np.where(q['hit'],.3+.6*lit,.3))*d*(fall>0),1.5+.5*lit,np.array(GY)*(1-lit[:,None])+c*lit[:,None])
            x=q['x0'];tx(['Metamath · 15,276 个新定理','Mathlib · 31,677 个新定理'][j],['Metamath · 15,276 new theorems','Mathlib · 31,677 new theorems'][j],x+338,170,34,WH,d,True)
            tx('压缩度低','less compressed',x,846,26,MU,d,False,'l');tx('压缩度高','more compressed',x+676,846,26,MU,d,False,'r')
            for k in range(5): tx('%.1f%%'%q['share'][k],'%.1f%%'%q['share'][k],x+k*142+54,790-q['share'][k]*5.6-16,32,WH,d*float(sm(t,LIT(j,k),LIT(j,k)+.4)),True)
    if t>84.6:
        a=float(sm(t,84.8,86.2))*(1-float(sm(t,91.2,91.95)));land(im,t,a*.8,pulse=.18*math.sin(t*2.2));q=float(sm(t,87.4,88.2))*(1-float(sm(t,91.2,91.95)))
        tx('洗牌','The Shuffle',1280,210,92,WH,q,True);tx('独立研究，未经同行评审','Independent study, not peer reviewed',1280,280,30,MU,q);tx('github.com/StarDataCraft/autonomous-research','github.com/StarDataCraft/autonomous-research',1280,326,30,MU,q)
    # soft glow at quarter size
    s=cv2.resize(im,(W//4,H//4),interpolation=cv2.INTER_AREA);s=cv2.GaussianBlur(s,(0,0),5);s=cv2.subtract(s,(20,14,11,0));cv2.add(im,cv2.convertScaleAbs(cv2.resize(s,(W,H)),alpha=.55),im)
    return im,L
def finish(im,L,t,z):
    im=im.copy()
    for a,b,x,y,s,c,al,bo,n in L: put(im,a if z else b,x,y,s,c,al,bo,n)
    for a,b,zh,en in CAP:
        if a<=t<=b: put(im,zh if z else en,960,975,46 if z else 42,WH,win(t,a,b,.35))
    return im
def sound():
    sr=44100;N=int(DUR*sr);o=np.zeros((N+sr*4,2));r=np.random.default_rng(2)
    def add(t,s,p=.5,g=1): i=int(t*sr);o[i:i+len(s),0]+=s*g*math.cos(p*math.pi/2);o[i:i+len(s),1]+=s*g*math.sin(p*math.pi/2)
    def bell(f,d=1.6): k=np.arange(int(d*sr))/sr;return (np.sin(2*np.pi*f*k)+.4*np.sin(2*np.pi*2.76*f*k)*np.exp(-5*k)+.2*np.sin(2*np.pi*5.4*f*k)*np.exp(-9*k))*np.exp(-3.2*k/d*1.6)*np.minimum(1,k*400)
    k=np.arange(int(.03*sr))/sr;tick=[np.sin(2*np.pi*f*k)*np.exp(-k*170) for f in 880*2**(np.array([0,2,4,7,9,12,14,16])/12)]
    pent=lambda v:220*2**((np.array([0,2,4,7,9])[int(v)%5]+12*(int(v)//5))/12)
    add(2.3,bell(110,3.5),.5,.55);add(6.2,bell(440),.5,.22)
    for q,b in zip(BT,BX): add(q,tick[r.integers(8)],.5+(b-960)/760,.02)
    for i in np.where(SG==1)[0]: add(ST[i],tick[r.integers(8)],(SX[i]-170)/1580,.05)
    for i in np.where(SG==2)[0]: add(ST[i]+.02,bell(pent(2+3.4*np.log2(S.n[i]+1)/1.4),1.3),(SX[i]-170)/1580,.05)
    for x in(32.8,37.9): add(x,bell(330 if x<35 else 495),.5,.16)
    # the correlation as a pitch, two octaves per unit of rho
    ts=np.arange(41.4,71.4,1/FPS);rr=np.array([rh(x) for x in ts]);tt=np.arange(int(30*sr))/sr+41.4;f=110*2**(2*np.interp(tt,ts,rr));ph=2*np.pi*np.cumsum(f)/sr;env=np.interp(tt,[41.4,42,58.2,59,64.6,65.2,70.2,71.4],[0,1,1,.35,.35,1,1,0]);s=(np.sin(ph)+.35*np.sin(2*ph)+.18*np.sin(3*ph)+.08*np.sin(4*ph))*env*(1+.06*np.sin(2*np.pi*4.6*tt));add(41.4,s,.5,.13)
    ix=r.choice(len(M),7000,replace=False)
    for T,g in((T1,.022),(T2,.022),(T3,.016)):
        for i in ix: add(T[0]+off[i]*(T[1]-T[0])*.72,tick[r.integers(8)],(MX[i]-620)/1160,g)
    for x in(60.0,61.26,62.5): add(x,bell(220),.3,.12);add(x+.12,bell(220),.7,.12)
    for q in Q:
        for x in q['t'][::14]: add(x+.9,tick[r.integers(3)],.25 if q['x0']<900 else .75,.012)
    for j in(0,1):
        for c in range(5): add(LIT(j,c),bell(165*2**(Q[j]['share'][c]/12),1.5),.25 if j==0 else .75,.2)
    for fz in(110,165,220,277.2): add(85.6,bell(fz,5),.5,.14)
    tt=np.arange(N)/sr;dr=sum(np.sin(2*np.pi*q*tt+i)*(.6+.4*np.sin(2*np.pi*.05*tt+i)) for i,q in enumerate((55,82.4,110.3)))*np.interp(tt,[0,3,41,42,71,73,88,92],[0,1,1,.4,.4,1,1,0]);o[:N]+=dr[:,None]*.018
    ir=r.normal(size=(int(1.8*sr),2))*np.exp(-np.arange(int(1.8*sr))/sr*3.4)[:,None];ir/=np.sqrt((ir**2).sum(0));wet=np.stack([fftconvolve(o[:,c],ir[:,c])[:len(o)] for c in(0,1)],1);o=(o+.22*wet)[:N];fd=int(.8*sr);o[-fd:]*=np.linspace(1,0,fd)[:,None];o=np.tanh(o/np.percentile(np.abs(o),99.9)*.75)*.85
    return (o*32767).astype('<i2')
def srt(p,z):
    q=lambda x:'%02d:%02d:%06.3f'%(x//3600,x%3600//60,x%60);open(p,'w').write('\n'.join(f'{i+1}\n{q(a)} --> {q(b)}\n{zh if z else en}\n'.replace('.',',',0) for i,(a,b,zh,en) in enumerate(CAP)).replace('.000 -->',',000 -->') if False else ''.join('%d\n%s --> %s\n%s\n\n'%(i+1,q(a).replace('.',','),q(b).replace('.',','),zh if z else en) for i,(a,b,zh,en) in enumerate(CAP)))
def seg(a):
    i,f0,f1,out=a;P=[subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:v','libx264','-preset','veryfast','-crf','21','-threads','1',f'{out}/{l}_{i:02d}.tmp.mp4'],stdin=subprocess.PIPE) for l in('zh','en')]
    for f in range(f0,f1):
        im,L=base(f/FPS)
        for p,z in zip(P,(True,False)): p.stdin.write(finish(im,L,f/FPS,z).data)
    for p,l in zip(P,('zh','en')):
        p.stdin.close();assert p.wait()==0;os.replace(f'{out}/{l}_{i:02d}.tmp.mp4',f'{out}/{l}_{i:02d}.mp4')
if __name__=='__main__':
    mode,out=sys.argv[1:3];os.makedirs(out,exist_ok=True)
    if mode=='sound':
        from scipy.io import wavfile;wavfile.write(f'{out}/sound.wav',44100,sound())
    elif mode=='sheet':
        ts=[float(x) for x in sys.argv[3].split(',')] if len(sys.argv)>3 else [3.6,9.5,13.9,18.5,24,29.5,35,39.5,43.5,47,52,61.5,67,69.5,75.5,80,83,89.5];im=[(base(t),t) for t in ts]
        for z,l in((True,'zh'),(False,'en')):
            c=[cv2.resize(finish(*b,t,z),(640,360),interpolation=cv2.INTER_AREA) for b,t in im];c+=[np.zeros_like(c[0])]*(-len(c)%3);cv2.imwrite(f'{out}/sheet_{l}.jpg',np.vstack([np.hstack(c[i:i+3]) for i in range(0,len(c),3)]))
    elif mode=='still': 
        t=float(sys.argv[3]);b=base(t)
        for z,l in((True,'zh'),(False,'en')): cv2.imwrite(f'{out}/still_{l}.png',finish(*b,t,z))
    else:
        import multiprocessing as mp
        only=[int(x) for x in sys.argv[3].split(',')] if len(sys.argv)>3 else None
        n=DUR*FPS;b=list(range(0,n,12*FPS))+[n];J=[(i,b[i],b[i+1],out) for i in range(len(b)-1) if only is None or i in only]
        with mp.Pool(os.cpu_count()) as p: p.map(seg,J,1)
        from scipy.io import wavfile;wavfile.write(f'{out}/sound.wav',44100,sound())
        for l in('zh','en'):
            open(f'{out}/{l}.txt','w').write(''.join(f"file '{os.path.abspath(out)}/{l}_{i:02d}.mp4'\n" for i in range(len(b)-1)))
            subprocess.run(['ffmpeg','-y','-v','error','-f','concat','-safe','0','-i',f'{out}/{l}.txt','-i',f'{out}/sound.wav','-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','192k','-movflags','+faststart',f'{out}/the_shuffle.{l}.mp4'],check=True);srt(f'{out}/the_shuffle.{l}.srt',l=='zh')
