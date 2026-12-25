"""Draws the film 'Full House' from captured data.
python film/render.py DATA.npz OUTDIR sheet          contact sheet for a quick look
python film/render.py DATA.npz OUTDIR film           full_house.zh.mp4 and full_house.en.mp4 (1080p, 30 fps, with sound)"""
import json, math, multiprocessing as mp, os, subprocess, sys
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); Z=dict(np.load(sys.argv[1])); OUT=sys.argv[2]; os.makedirs(OUT,exist_ok=True)
W,H,FPS,L,S=1920,1080,30,64,16; BG=(16,14,8)  # BGR
GOLD,BLUE,INK,DIM,RED=(96,205,255),(235,140,62),(240,244,238),(168,176,160),(99,98,235)
FT={b:f"/usr/share/fonts/opentype/noto/NotoSansCJK-{b}.ttc" for b in ("Bold","Regular")}
COL=[r for r in json.load(open(ROOT+"/results/collapse.json")) if r["cond"]=="b8_global"]; BR=json.load(open(ROOT+"/results/summary.json"))["collapse"]
T=dict(
zh=dict(hook=["这个世界，满员。","看上去，一切正常。","其实它正在走向灭绝。"],rule=["它们只会做很小的事：|走、吃、生孩子。","也可以把能量送给别人。|送出 1 份，对方收到 8 份。","孩子遗传父母的慷慨，|偶尔会抄错。"],key=["慷慨","吝啬"],
 cap=[(0,6,"铃声越密，送礼越多。|低音越响，活着的越多。"),(6.6,13.4,"很快，世界住满了。"),(14.2,21,"有的孩子，|天生送得少一点。"),(21.6,29.4,"它们照样收礼，|却留下更多后代。"),(30,38.4,"金色慢慢变蓝。|礼物越来越少。"),(39,48,"可是数一数，|还是满员。")],
 live="活着",give="每 100 次相遇，送礼",step="第 {:,} 步",dead="第 10,324 步。|一只不剩。",w24="同样的规则，24 个随机开局。",w24b="有 7 个世界彻底灭绝。",rew="倒带，回到第 7,000 步。",arm=["什么都不改","只留最慷慨的四分之一"],res="这样试了 14 个世界。什么都不改，瓦解 8 个；只留慷慨的，瓦解 1 个。",end=["数字一直在说：满员。","先变少的，|是彼此的给予。"],
 title="满员",cred="画面与声音由真实的模拟记录逐步生成|涌现实验室 · 计算机模拟，未经同行评审|github.com/StarDataCraft/autonomous-research"),
en=dict(hook=["This world is full.","Everything looks fine.","It is already dying."],rule=["They can do only small things:|move, eat, have children.","Or give energy away.|Give 1, and the other gets 8.","Children inherit generosity,|with an occasional mistake."],key=["generous","stingy"],
 cap=[(0,6,"More bells, more gifts.|A louder bass, more alive."),(6.6,13.4,"Soon the world is full."),(14.2,21,"Some children are born|giving a little less."),(21.6,29.4,"They still receive gifts,|and leave more children."),(30,38.4,"Gold slowly turns blue.|Gifts grow rare."),(39,48,"Count them, though:|still full.")],
 live="Alive",give="Gifts per 100 encounters",step="Step {:,}",dead="Step 10,324.|No one is left.",w24="Same rules, 24 random starts.",w24b="7 of the worlds died out.",rew="Rewind to step 7,000.",arm=["Change nothing","Keep the most generous quarter"],res="We tried this in 14 worlds. Unchanged, 8 broke down. With only the generous, 1 did.",end=["The count kept saying: full.","What faded first|was the giving."],
 title="Full House",cred="Pictures and sound are generated from the recorded simulation|Emergence Lab · simulation only, not peer reviewed|github.com/StarDataCraft/autonomous-research"))
_tc={}
def text(img,s,x,y,size=46,col=INK,a=1.0,bold=True,anchor="l",lh=1.42):
    """alpha text; '|' breaks lines; y is the top of the first line"""
    if a<=.003 or not s: return
    for i,ln in enumerate(s.split("|")):
        k=(ln,size,bold)
        if k not in _tc:
            f=ImageFont.truetype(FT["Bold" if bold else "Regular"],size,index=2); w=int(f.getlength(ln))+8; m=Image.new("L",(w,int(size*1.5))); ImageDraw.Draw(m).text((4,0),ln,font=f,fill=255); _tc[k]=np.asarray(m,"f4")[...,None]/255
        m=_tc[k]; xx=int(x-(m.shape[1]/2 if anchor=="c" else m.shape[1] if anchor=="r" else 4)); yy=int(y+i*size*lh); h=min(m.shape[0],H-yy); w=min(m.shape[1],W-xx); p=img[yy:yy+h,xx:xx+w]; mm=m[:h,:w]*a
        p[:]=(p*(1-mm)+np.array(col,"f4")*mm).astype("u1")
def ease(t,a,b,f=.5): return float(np.clip(min((t-a)/f,(b-t)/f),0,1))   # fade in at a, out by b
def sprite(s):
    yy,xx=np.mgrid[0:s,0:s]+.5; d=np.hypot(xx-s/2,yy-s/2); return np.clip(s*.36-d+.5,0,1).astype("f4")
def dish(arm,i,s=S,cache={}):
    """smooths the last frames so that flicker reads as a glow; pure function of (arm,i)"""
    k=(arm,s)
    st=cache.get(k)
    if st is not None and st[0]==i: return st[5]
    if st is None or st[0]>i or st[0]<i-40: st=[max(-1,i-25),np.zeros((L,L),"f4"),np.zeros((L,L),"f4"),np.zeros((L,L),"f4"),np.full((L,L),.3,"f4")]
    w0,h0,v0,g0=st[1:5]
    for j in range(st[0]+1,i+1):
        who=Z[arm+"_who"][j].astype("f4"); on=(who>=0).astype("f4"); w0=w0+.35*(on-w0); g0=np.where(on>0,g0+.35*(np.maximum(who,0)-g0),g0); h0=h0+.3*(Z[arm+"_h"][j].astype("f4")-h0); v0=v0+.3*(Z[arm+"_v"][j].astype("f4")-v0)
    cache[k]=[max(i,st[0]),w0,h0,v0,g0]; up=lambda a:np.repeat(np.repeat(a,s,0),s,1)
    m=np.clip(g0/.65,0,1)[...,None]; c=(np.array(BLUE,"f4")*(1-m)+np.array(GOLD,"f4")*m)*w0[...,None]; sp=np.tile(sprite(s),(L,L))[...,None]
    im=np.array(BG,"f4")*1.0+up(c)*sp*.86
    q=max(1,round(s*.09)); ho=np.zeros((L*s,L*s),"f4"); a,b=s//2,s//2+s          # gift lines between neighbours
    e=up(np.clip(h0*1.5,0,1)); r=np.arange(L*s)%s; band=(np.abs(r-s//2)<=q).astype("f4"); ho=np.maximum(ho,np.roll(e,s//2,1)*band[:,None]); e=up(np.clip(v0*1.5,0,1)); ho=np.maximum(ho,np.roll(e,s//2,0)*band[None,:])
    gl=cv2.GaussianBlur(cv2.resize(ho,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA),(0,0),s*.28); gl=cv2.resize(gl,(L*s,L*s))
    im+=ho[...,None]*np.array((150,225,255),"f4")*.62+gl[...,None]*np.array((40,150,235),"f4")*.62
    cache[k].append(np.clip(im,0,255).astype("u1")); return cache[k][5]
def put(img,d,x,y,a=1.0): h,w=d.shape[:2]; p=img[y:y+h,x:x+w]; p[:]=d if a>=1 else (p*(1-a)+d*a).astype("u1")
def blank(): return np.full((H,W,3),BG,"u1")
def curve(img,arm,i,key,mx,x,y,w,h,col,a=1,th=3,total=None):
    t=Z[arm+"_t"][:i+1]; v=np.asarray(Z[arm+"_"+key][:i+1],"f4"); ok=Z[arm+"_n"][:i+1]>300 if key=="rate" else np.ones(len(t),bool)
    if key=="rate": ok&=t>100
    pts=np.stack([x+t[ok]/10324*w,y+h-np.clip(v[ok]/mx,0,1)*h],1); lay=img.copy(); cv2.line(lay,(x,y+h+4),(x+w,y+h+4),(70,72,58),2,cv2.LINE_AA)
    if len(pts)>1: cv2.polylines(lay,[np.round(pts*8).astype("i4")],False,col,th,cv2.LINE_AA,3); p=pts[-1]; cv2.circle(lay,(int(p[0]*8),int(p[1]*8)),7*8,col,-1,cv2.LINE_AA,3)
    if a<1: img[:]=(img*(1-a)+lay*a).astype("u1")
    else: img[:]=lay
def bug(img,x,y,r,col,ang=0.0,a=1.0):
    lay=img.copy() if a<1 else img; tx,ty=x-math.cos(ang)*r*1.9,y-math.sin(ang)*r*1.9; cv2.line(lay,(int(x*8),int(y*8)),(int(tx*8),int(ty*8)),col,int(r*.55),cv2.LINE_AA,3); cv2.circle(lay,(int(x*8),int(y*8)),int(r*8),col,-1,cv2.LINE_AA,3)
    if a<1: img[:]=(img*(1-a)+lay*a).astype("u1")
def key(img,X,a,x=1130,y=990):
    for k,(c,dx) in enumerate(((GOLD,0),(BLUE,190))): bug(img,x+dx+34,y+17,11,tuple(int(q*a+b*(1-a)) for q,b in zip(c,BG))); text(img,X["key"][k],x+dx+56,y-2,28,DIM,a,False)
RX=1130
# ---- scenes: (name, seconds, draw(img,t,X)) ----
def s_hook(img,t,X):
    a=ease(t,-.1,8.2,.9); put(img,dish("main",420+int(t*30)),56,28,a)
    text(img,X["hook"][0],RX,330,64,INK,ease(t,.6,8,.6)); text(img,X["hook"][1],RX,440,46,DIM,ease(t,2.5,8,.6)); text(img,X["hook"][2],RX,560,52,GOLD,ease(t,4.6,8,.8))
def s_rule(img,t,X):
    e=lambda x:1/(1+math.exp(-10*(x-.5))) if 0<x<1 else float(x>=1)
    if t<4.6: a=ease(t,0,4.6); x=660+e((t-.6)/2.6)*600; cv2.rectangle(img,(1300,430),(1390,520),tuple(int(c*.55*a+b*(1-a*.55)) for c,b in zip((235,150,60),BG)),-1,cv2.LINE_AA) if t<3.3 else None; bug(img,x,475,46,GOLD,0,a); text(img,X["rule"][0],W/2,700,50,INK,a,anchor="c")
    elif t<10.4:
        u=t-4.6; a=ease(u,0,5.8); bug(img,560,460,46-3*e((u-1.2)/.4),GOLD,0,a); g=e((u-2.0)/.5); bug(img,1360,460,40+22*g,GOLD,math.pi,a)
        if 1.1<u<2.3: p=e((u-1.1)/1.0); cv2.circle(img,(int(630+p*650),460),13,(190,240,255),-1,cv2.LINE_AA)
        if u>2.0:
            for k in range(8): q=min(1,(u-2.0)/.5); an=(k+.5)*math.pi/4; cv2.circle(img,(int(1360+math.cos(an)*(70+50*q)),int(460+math.sin(an)*(70+50*q))),int(11*a),(190,240,255),-1,cv2.LINE_AA)
        text(img,X["rule"][1],W/2,700,50,INK,a,anchor="c")
    else:
        u=t-10.4; a=ease(u,0,5.6); bug(img,960,400,46,GOLD,0,a)
        for k,(x,y,c) in enumerate(((380,250,GOLD),(1560,230,GOLD),(1420,560,GOLD),(520,560,BLUE))): p=e((u-.7-k*.45)/.9); (p>0.01) and bug(img,960+(x-960)*p,400+(y-400)*p-120*math.sin(p*math.pi),18+14*p,c,math.pi*k/2,a)
        text(img,X["rule"][2],W/2,700,50,INK,a,anchor="c"); key(img,X,a,790,900)
def s_main(img,t,X):
    i=min(int(round(t*30)),len(Z["main_t"])-1); a=ease(t,-.1,99,.8); put(img,dish("main",i),56,28,a); n=int(Z["main_n"][i]); r=float(Z["main_rate"][i]); out=ease(t,-1,63.1,.6)
    for q0,q1,s in X["cap"]: text(img,s,RX,96,54,INK,ease(t,q0+.2,q1))
    text(img,X["live"],RX,400,32,DIM,out,False); text(img,f"{n:,}",RX,440,84,BLUE if False else INK,out); curve(img,"main",i,"n",4000,RX+330,420,400,120,INK,out)
    text(img,X["give"],RX,650,32,DIM,out,False); text(img,f"{r*100:.0f}" if n>300 and Z["main_t"][i]>100 else "–",RX,690,84,GOLD,out); curve(img,"main",i,"rate",.8,RX+330,700,400,120,GOLD,out)
    text(img,X["step"].format(int(Z["main_t"][i])),RX+730,990,30,DIM,out,False,"r"); key(img,X,out)
def s_dead(img,t,X): text(img,X["dead"],W/2,430,64,INK,ease(t,.5,4.2,.6),anchor="c")
def s_many(img,t,X):
    a=ease(t,0,7.2); ks=sorted(COL,key=lambda r:r["seed"]); d=0
    for k,r in enumerate(ks):
        x=470+(k%8)*140; y=250+(k//8)*140; dead=r["extinct"]; dd=0
        if dead: d+=1; dd=np.clip((t-1.9-d*.32)/.4,0,1)
        c=tuple(int(g*(1-dd)+b*dd) for g,b in zip(GOLD if False else (150,190,170),(40,38,28))); q=min(1,max(0,(t-.1-k*.03)/.3))*a
        cv2.circle(img,(x,y),int(50*q),tuple(int(u*a+b*(1-a)) for u,b in zip(c,BG)),-1,cv2.LINE_AA)
        if dd>0: s=int(20*dd); cc=tuple(int(u*a+b*(1-a)) for u,b in zip(RED,BG)); cv2.line(img,(x-s,y-s),(x+s,y+s),cc,6,cv2.LINE_AA); cv2.line(img,(x-s,y+s),(x+s,y-s),cc,6,cv2.LINE_AA)
    text(img,X["w24"],W/2,700,50,DIM,a,anchor="c"); text(img,X["w24b"],W/2,780,60,INK,a*ease(t,2.0,9),anchor="c")
def s_branch(img,t,X):
    a=ease(t,0,15.4,.7); i=int(np.clip((t-2.2)*30,0,len(Z["same_t"])-1)); s=12; y=150
    for k,(arm,x) in enumerate((("same",140),("givers",1012))): put(img,dish(arm,i,s),x,y,a); text(img,X["arm"][k],x+384,y+L*s-(-14),36,INK if k==0 else GOLD,a,anchor="c")
    text(img,X["rew"],W/2,54,46,INK,ease(t,.2,4.6),anchor="c"); text(img,X["step"].format(int(Z["same_t"][i] if Z["same_n"][i] else Z["givers_t"][i])),W/2,58,40,DIM,ease(t,4.8,15.3),False,"c"); text(img,X["res"],W/2,1000,36,INK,ease(t,9.2,15.4),anchor="c")
def s_end(img,t,X):
    a=ease(t,0,8.2,.7); n=len(Z["main_t"])-1; i=int(np.clip((t-.2)/3.2,0,1)*n)
    curve(img,"main",i,"n",4000,300,200,1320,260,INK,a,5); text(img,X["end"][0],300,110,46,INK,a)
    if t>2.6: j=int(np.clip((t-2.8)/3,0,1)*n); b=ease(t,2.6,8.2,.6); curve(img,"main",j,"rate",.8,300,600,1320,260,GOLD,b,5); text(img,X["end"][1].replace("|","" if X is T["zh"] else " "),300,520,46,GOLD,b)
    if t>8.2: b=ease(t,8.6,14.2,.8); text(img,X["title"],W/2,350,120,INK,b,anchor="c"); text(img,X["cred"],W/2,600,30,DIM,b,False,"c",1.7)
SC=[("hook",8.2,s_hook),("rule",16.0,s_rule),("main",63.2,s_main),("dead",4.4,s_dead),("many",7.2,s_many),("branch",15.4,s_branch),("end",14.4,s_end)]
START={}; _t=0
for n,d,_ in SC: START[n]=_t; _t+=d
TOTAL=_t
def frame(name,t,lang): img=blank(); dict((n,f) for n,d,f in SC)[name](img,t,T[lang]); return img
def render(job):
    name,d,f0,f1,part=job; pr={}
    for l in T:
        p=f"{OUT}/{part}_{l}.tmp.mp4"; pr[l]=(p,subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","bgr24","-s",f"{W}x{H}","-r","30","-i","-","-c:v","libx264","-preset","medium","-crf","24","-pix_fmt","yuv420p","-x264-params","keyint=60:scenecut=0","-movflags","+faststart",p],stdin=subprocess.PIPE))
    for k in range(f0,f1):
        for l in T: pr[l][1].stdin.write(frame(name,k/FPS,l).tobytes())
    for l,(p,q) in pr.items(): q.stdin.close(); assert q.wait()==0; os.replace(p,p.replace(".tmp",""))
    return part
def audio():
    SR=44100; N=int((TOTAL+1.5)*SR); mix=np.zeros((N,2),"f4"); rng=np.random.default_rng(5); PENT=[0,2,4,7,9]
    bells={}
    def bell(m,v,t,pan):
        if m not in bells: f=440*2**((m-69)/12); x=np.arange(int(SR*1.5))/SR; bells[m]=((np.sin(2*np.pi*f*x)*np.exp(-x*4.2)+.35*np.sin(2*np.pi*f*2.756*x)*np.exp(-x*9)+.12*np.sin(2*np.pi*f*5.4*x)*np.exp(-x*18))*np.minimum(x/.003,1)).astype("f4")
        b=bells[m]; i=int(t*SR); e=min(N,i+len(b)); mix[i:e,0]+=b[:e-i]*v*math.sqrt(1-pan); mix[i:e,1]+=b[:e-i]*v*math.sqrt(pan)
    drone=np.zeros((N,2),"f4")
    def world(arm,at,i0,i1,pan=None,gain=1.0,pad=0.0):
        n=np.asarray(Z[arm+"_n"][i0:i1],"f4"); g=np.asarray(Z[arm+"_gifts"][i0:i1],"f4"); x=np.arange(int(len(n)/FPS*SR))/SR; amp=np.interp(x,np.arange(len(n))/FPS,n/3700)*gain; k=int(at*SR); fade=np.minimum(1,np.minimum(x/.6,(x[-1]-x)/.4)); amp=np.convolve(amp*fade,np.ones(2000)/2000,"same")
        s=sum(a*np.sin(2*np.pi*f*(x+at)+p) for f,a,p in ((55,1,0),(82.6,.7,1),(110.3,.5,2),(164.8,.3,.5),(220.4,.26,.9),(329.9,.13,1.7),(440.7,.07,2.6)))*(1+.12*np.sin(2*np.pi*.13*x)); L_,R_=(1,1) if pan is None else (math.sqrt(2)*math.sqrt(1-pan),math.sqrt(2)*math.sqrt(pan)); m=min(len(s),N-k); drone[k:k+m,0]+=(s*amp*L_)[:m]*.066; drone[k:k+m,1]+=(s*amp*R_)[:m]*.066
        acc=0.0
        for j in range(len(n)):
            acc+=g[j]/2236*24/FPS*gain
            while acc>=1:                                     # bell density is proportional to gifts; place comes from a real gift
                acc-=1; e=Z[arm+"_h"][i0+j].astype("f4"); p=e.ravel(); c=int(rng.choice(L*L,p=p/p.sum())) if p.sum()>0 else 2080; y,xx=divmod(c,L); d=int((1-y/L)*14.99); bell(60+12*(d//5)+PENT[d%5],.052*rng.uniform(.6,1.2),at+(j+rng.random())/FPS,(.15+.7*xx/L) if pan is None else pan)
    world("main",START["hook"],420,420+int(8.2*30)); world("main",START["main"],0,len(Z["main_t"])); world("same",START["branch"]+2.2,0,len(Z["same_t"]),.12,.85); world("givers",START["branch"]+2.2,0,len(Z["givers_t"]),.88,.85)
    r=START["rule"]; bell(72,.12,r+6.75,.5); [bell(m,.07,r+6.75+.05*k,.75) for k,m in enumerate((76,79,84,88))]; [bell(m,.09,r+11.8+.45*k,p) for k,(m,p) in enumerate(((72,.2),(76,.85),(79,.75),(63,.25)))]
    e=START["end"]; [bell(m,.10*q,e+2.8+dt,.5) for dt,m,q in ((0,84,1),(.35,79,1),(.75,76,.9),(1.3,72,.8),(2.1,67,.7),(3.2,60,.6))]; [bell(m,.10,e+8.7+.09*k,.5) for k,m in enumerate((60,67,72,76))]
    m0=START["many"]+1.9
    for d in range(1,8):                                       # one dull thud per extinct world
        x=np.arange(int(SR*.7))/SR; b=(np.sin(2*np.pi*(150*x-40*x*x))*np.exp(-x*7)+.4*np.sin(2*np.pi*300*x)*np.exp(-x*16))*np.minimum(x/.004,1)*.2; i=int((m0+d*.32)*SR); mix[i:i+len(b)]+=b[:,None].astype("f4")
    ir=rng.normal(size=(int(SR*1.6),2)).astype("f4")*np.exp(-np.arange(int(SR*1.6))/SR*3.6)[:,None]; ir/=np.sqrt((ir**2).sum(0)); F=2**int(np.ceil(np.log2(N+len(ir)))); wet=np.fft.irfft(np.fft.rfft(mix,F,0)*np.fft.rfft(ir,F,0),F,0)[:N]
    y=mix*.8+wet*.33+drone; pk=np.abs(y).max(); y=np.tanh(y/pk*1.15)*.88; import wave
    w=wave.open(OUT+"/sound.wav","wb"); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((y[:int(TOTAL*SR)]*32767).astype("<i2").tobytes()); w.close(); return y[:int(TOTAL*SR)]
def write_srt():
    f=lambda t:f"{int(t//3600):02d}:{int(t//60%60):02d}:{int(t%60):02d},{int(t%1*1000):03d}"
    for l,X in T.items():
        s=START; c=[(s["hook"]+.6,s["hook"]+2.4,X["hook"][0]),(s["hook"]+2.5,s["hook"]+4.5,X["hook"][1]),(s["hook"]+4.6,s["hook"]+8,X["hook"][2])]+[(s["rule"]+a,s["rule"]+b,X["rule"][k]) for k,(a,b) in enumerate(((0,4.6),(4.6,10.4),(10.4,16)))]+[(s["main"]+a,s["main"]+b,q) for a,b,q in X["cap"]]+[(s["dead"]+.5,s["dead"]+4.2,X["dead"]),(s["many"],s["many"]+7,X["w24"]+"|"+X["w24b"]),(s["branch"]+.2,s["branch"]+9,X["rew"]+"|"+" / ".join(X["arm"])),(s["branch"]+9.2,s["branch"]+15.2,X["res"]),(s["end"],s["end"]+2.6,X["end"][0]),(s["end"]+2.6,s["end"]+8.2,X["end"][1])]
        open(f"{OUT}/full_house.{l}.srt","w",encoding="utf8").write("".join(f"{i}\n{f(a)} --> {f(b)}\n{q.replace('|',chr(10))}\n\n" for i,(a,b,q) in enumerate(c,1)))
if __name__=="__main__":
    assert (BR["seeds"],BR["extinct"],BR["economies_branched"],BR["breakdown"]["same"],BR["breakdown"]["givers_only"])==(24,7,14,8,1)      # the captions quote these
    if sys.argv[3]=="sound":                      # new sound on finished pictures
        audio(); write_srt()
        for l in T: q=f"{OUT}/full_house.{l}.mp4"; subprocess.run(["ffmpeg","-y","-loglevel","error","-i",q,"-i",OUT+"/sound.wav","-map","0:v","-map","1:a","-c:v","copy","-c:a","aac","-b:a","160k","-shortest","-movflags","+faststart",q+".new.mp4"],check=True); os.replace(q+".new.mp4",q)
    elif sys.argv[3]=="sheet":
        P=[("hook",6.5),("rule",2),("rule",7.6),("rule",13.8),("main",3),("main",10),("main",18),("main",26),("main",35),("main",45),("main",53),("main",57),("dead",2),("many",5.5),("branch",3.5),("branch",11),("end",6.5),("end",11)]
        for l in T:
            c=np.zeros((6*360,3*640,3),"u1")
            for k,(n,t) in enumerate(P): c[k//3*360:k//3*360+360,k%3*640:k%3*640+640]=cv2.resize(frame(n,t,l),(640,360),interpolation=cv2.INTER_AREA)
            cv2.imwrite(f"{OUT}/sheet_{l}.png",c)
    else:
        jobs=[]
        for k,(n,d,_f) in enumerate(SC):
            q=round(d*30); cut=[0,480,960,1440,q] if n=="main" else [0,q]; jobs+=[(n,d,a,b,f"p{k}{chr(97+j)}") for j,(a,b) in enumerate(zip(cut,cut[1:]))]
        with mp.Pool(2) as p:
            for x in p.imap_unordered(render,sorted(jobs,key=lambda j:j[2]-j[3])): print(x,flush=True)
        audio(); write_srt()
        for l in T:
            open(f"{OUT}/list.txt","w").write("".join(f"file '{j[4]}_{l}.mp4'\n" for j in jobs))
            subprocess.run(["ffmpeg","-y","-loglevel","error","-f","concat","-safe","0","-i",f"{OUT}/list.txt","-i",OUT+"/sound.wav","-c:v","copy","-c:a","aac","-b:a","160k","-shortest","-movflags","+faststart",f"{OUT}/full_house.{l}.mp4"],check=True)
        print("seconds",TOTAL)
