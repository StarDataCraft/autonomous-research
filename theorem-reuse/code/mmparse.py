"""Minimal Metamath parser: statements, proofs (essential steps, references), contributor, date, section."""
import re, sys, pickle, math, datetime
from collections import Counter
MON={m:i+1 for i,m in enumerate('Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split())}
ALIAS={'Alexander van der Vekens':'AV','Norm Megill':'NM','Steven Nguyen':'SN','Benoit Jubin':'BJ','Richard Penner':'RP',
       'Frederic Line':'FL','Stefan O\'Rear':"Stefan O'Rear",'Mario Carnerio':'Mario Carneiro'}
RC=re.compile(r"\(Contributed\s+by\s+(.*?),\s*(\d{1,2})-([A-Z][a-z]{2})-(\d{4})\.?\)",re.S)
STEP=re.compile(r'([U-Y]*)([A-T])|(Z)')
def parse(path):
    txt=open(path,encoding='latin-1').read()
    toks=re.compile(r'\S+')
    out=[];idx={}
    scope=[];ehyps=[];fhyps=[]     # active hyps
    var=set();typ={}
    lastc='';mathbox=None;sec=0;chap=0
    it=toks.finditer(txt);lab=None
    fr={}
    def nxt(): return next(it).group()
    def until(e):
        r=[]
        for m in it:
            t=m.group()
            if t==e: return r
            if t=='$(':
                for m2 in it:
                    if m2.group()=='$)': break
                continue
            r.append(t)
        return r
    for m in it:
        t=m.group()
        if t=='$(':
            s=m.end();j=txt.index('$)',s);c=txt[s:j]
            for m2 in it:
                if m2.start()>=j: break
            lastc=c
            if '#*#*' in c or '####' in c or '=-=-' in c or '-.-.' in c:
                sec+=1
                if '####' in c: chap+=1
                mb=re.search(r'Mathbox for ([^\n]+)',c)
                if mb and '####' not in c: mathbox=mb.group(1).strip()
                elif '####' in c: mathbox=None
            continue
        if t=='${': scope.append((len(ehyps),len(fhyps)));continue
        if t=='$}':
            a,b=scope.pop();del ehyps[a:];del fhyps[b:];continue
        if t=='$c': until('$.');continue
        if t=='$v': var.update(until('$.'));continue
        if t=='$d': until('$.');continue
        if t=='$[': until('$]');continue
        if t=='$f':
            r=until('$.');fhyps.append((lab,r[1]));typ[r[1]]=r[0];continue
        if t=='$e':
            r=until('$.');ehyps.append((lab,r));lastc='';continue
        if t in('$a','$p'):
            st=[];pf=None
            if t=='$a': st=until('$.')
            else:
                st=until('$=');pf=until('$.')
            vs={x for x in st if x in var}
            for _,e in ehyps: vs.update(x for x in e if x in var)
            m_=sum(1 for _,v in fhyps if v in vs)+len(ehyps)
            cm=RC.search(lastc)
            who=date=None
            if cm:
                who=re.sub(r'\s+',' ',cm.group(1)).strip();who=ALIAS.get(who,who)
                try: date=datetime.date(int(cm.group(4)),MON[cm.group(3)],int(cm.group(2)))
                except Exception: date=None
            d=dict(label=lab,kind=t[1],st=st,hyps=[e for _,e in ehyps],nv=len(vs),who=who,date=date,
                   mathbox=mathbox,sec=sec,chap=chap,pos=len(out),disc='usage is discouraged' in re.sub(r'\s+',' ',lastc),
                   textbook=('Theorem' in lastc or 'Exercise' in lastc or 'Proposition' in lastc or 'Lemma' in lastc) and ' of [' in re.sub(r'\s+',' ',lastc),
                   clen=len(lastc.split()))
            if pf is not None:
                c=Counter()
                if pf and pf[0]=='(':
                    k=pf.index(')');L=pf[1:k];s=''.join(pf[k+1:])
                    for u,a,z in STEP.findall(s):
                        if z: continue
                        n=0
                        for ch in u: n=n*5+ord(ch)-84
                        n=n*20+ord(a)-64
                        if m_<n<=m_+len(L): c[L[n-m_-1]]+=1
                else:
                    c=Counter(pf)
                d['refs']={x:k for x,k in c.items() if x in idx and out[idx[x]]['st'][0]=='|-'}
            idx[lab]=len(out);out.append(d);lastc='';continue
        lab=t
    # unfolded length, depth
    U={};D={}
    for d in out:
        if d['st'][0]!='|-': continue
        if d['kind']=='a': U[d['label']]=1;D[d['label']]=0;d['P']=0;d['U']=1;d['depth']=0
        else:
            d['P']=sum(d['refs'].values())
            d['U']=max(1,sum(k*U[x] for x,k in d['refs'].items()))
            d['depth']=1+max([D[x] for x in d['refs']],default=0)
            U[d['label']]=d['U'];D[d['label']]=d['depth']
        d['lU']=math.log2(d['U']);del d['U']
    # definition weights of constants (token-level unfolding)
    W={}
    for d in out:
        if d['st'][0]=='|-' and d['label'].startswith('df-'):
            cs=[x for x in d['st'][1:] if x not in var]
            new=[x for x in cs if x not in W and x not in '()']
            # the defined symbol is the first constant never used in any previous |- statement
            for x in dict.fromkeys(new):
                W[x]=None
            und=[x for x in dict.fromkeys(new)]
            tot=sum((W[x] if W.get(x) else 1) for x in d['st'][1:] if x not in und)
            for x in und: W[x]=max(1,tot)
        elif d['st'][0]=='|-':
            for x in d['st'][1:]:
                if x not in var and x not in W: W[x]=1
    for d in out:
        if d['st'][0]!='|-': continue
        T=[x for h in d['hyps'] for x in h[1:]]+d['st'][1:]
        d['S']=len(T);d['Su']=sum((W.get(x) or 1) for x in T)
        d['consts']=[x for x in T if x not in var and x not in ('(',')',',')]
        d['norm']=[typ.get(x,'v') if x in var else x for x in T]
        # alpha-normalised statement key
        mp={};d['key']=' '.join(mp.setdefault(x,'v%d%s'%(len(mp),typ.get(x,''))) if x in var else x for h in d['hyps']+[d['st']] for x in h+[';'])
    return [d for d in out if d['st'][0]=='|-']
if __name__=='__main__':
    src,dst=sys.argv[1:]
    r=parse(src);pickle.dump(r,open(dst,'wb'))
    p=[d for d in r if d['kind']=='p']
    print(dst,len(r),len(p),'dated',sum(d['date'] is not None for d in p),'maxdepth',max(d['depth'] for d in p),'maxlog2U',max(d['lU'] for d in p),'mathbox',sum(d['mathbox'] is not None for d in p),flush=True)
