#!/usr/bin/env python3
"""Is your correlation real, or built into the formula? / 你的相关是真的，还是公式自带的？

When a score and an outcome share an ingredient (score = proof/statement, outcome = citations*proof),
they correlate even if the part you care about is random. This tool shuffles that part and shows what is left.

  python shuffle_check.py data.csv --score "proof/statement" --outcome "citations*proof" --shuffle citations

Expressions may use column names, numbers, + - * / **, parentheses and log().  Needs only numpy.
"""
import argparse,ast,csv,gzip,html,io,json,math,sys
import numpy as np

def evaluate(expr,cols):
    """arithmetic on columns only; anything else is refused"""
    ops={ast.Add:np.add,ast.Sub:np.subtract,ast.Mult:np.multiply,ast.Div:np.divide,ast.Pow:np.power}
    def go(n):
        if isinstance(n,ast.Constant) and type(n.value) in(int,float): return float(n.value)
        if isinstance(n,ast.Name):
            if n.id not in cols: raise ValueError(f'no column "{n.id}"')
            return cols[n.id]
        if isinstance(n,ast.BinOp) and type(n.op) in ops: return ops[type(n.op)](go(n.left),go(n.right))
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub): return -go(n.operand)
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='log' and len(n.args)==1 and not n.keywords: return np.log(go(n.args[0]))
        raise ValueError(f'not allowed in an expression: {ast.unparse(n)}')
    with np.errstate(all='ignore'): return go(ast.parse(expr,mode='eval').body)

def names(expr): return {n.id for n in ast.walk(ast.parse(expr,mode='eval')) if isinstance(n,ast.Name)}-{'log'}

def ranks(a):
    _,inv,cnt=np.unique(a,return_inverse=True,return_counts=True);e=np.cumsum(cnt);return ((e-cnt+e-1)/2)[inv]

def corr(a,b,method='spearman'):
    if method=='spearman': a,b=ranks(a),ranks(b)
    a,b=a-a.mean(),b-b.mean();d=math.sqrt((a@a)*(b@b));return float(a@b/d) if d else float('nan')

def check(cols,score,outcome,shuffle,trials=500,seed=0,method='spearman'):
    used=names(score)|names(outcome)
    if shuffle not in names(outcome): raise ValueError(f'"{shuffle}" must appear in the outcome')
    if shuffle in names(score): raise ValueError(f'"{shuffle}" is also in the score, so shuffling it would break the score too')
    for u in used:
        if u not in cols: raise ValueError(f'no column "{u}"')
    n=len(next(iter(cols.values())));ok=np.isfinite(np.broadcast_to(evaluate(score,cols),n))&np.isfinite(np.broadcast_to(evaluate(outcome,cols),n))
    for u in used: ok&=np.isfinite(cols[u])
    c={k:cols[k][ok] for k in used};m=int(ok.sum())
    if m<10: raise ValueError(f'only {m} usable rows')
    s=evaluate(score,c);obs=corr(s,evaluate(outcome,c),method);rng=np.random.default_rng(seed)
    null=np.array([corr(s,evaluate(outcome,{**c,shuffle:rng.permutation(c[shuffle])}),method) for _ in range(trials)])
    if not (math.isfinite(obs) and np.isfinite(null).all()): raise ValueError('score or outcome is constant')
    mid=float(null.mean());p=float((1+(np.abs(null-mid)>=abs(obs-mid)).sum())/(trials+1));lo,hi=np.percentile(null,[2.5,97.5])
    return dict(rows=m,dropped=n-m,method=method,shared=sorted(names(score)&names(outcome)),observed=obs,shuffled_mean=mid,shuffled_low=float(lo),shuffled_high=float(hi),
                excess=obs-mid,p=p,direct=corr(s,c[shuffle],method),trials=trials,seed=seed,score=score,outcome=outcome,shuffle=shuffle,null=null.tolist())

def verdict(r,zh=False):
    f=lambda v:f'{v:.3f}'
    if r['p']>=.05: a=('打乱后也能得到同样的相关：这些数据没有显示公式之外的关系。' if zh else 'Shuffled data give the same correlation: no sign of a relation beyond the formula.')
    elif r['excess']*r['direct']<0 : a=('有超出公式的部分，但它与直接相关方向相反，请逐项检查。' if zh else 'Something differs from the formula alone, but it disagrees in sign with the direct correlation. Look closer.')
    elif r['excess']<0: a=('真实关系是反向的：相关低于打乱后的水平。' if zh else 'The real relation is negative: the correlation is below what shuffling gives.')
    else: a=('有超出公式的正向关系，大小看“超出部分”，不要看原始相关。' if zh else 'There is a positive relation beyond the formula. Judge its size by the excess, not by the raw correlation.')
    return a

def report(r,zh=False):
    L=[('原始相关','observed correlation','observed'),('打乱后平均','after shuffling, mean','shuffled_mean'),('超出部分','excess over shuffling','excess'),(f'得分与 {r["shuffle"]} 的直接相关',f'score vs {r["shuffle"]} directly','direct')]
    o=[('行数' if zh else 'rows')+f': {r["rows"]:,}'+(f' ({"剔除" if zh else "dropped"} {r["dropped"]:,})' if r['dropped'] else ''),('两边共有' if zh else 'on both sides')+': '+(', '.join(r['shared']) or ('无' if zh else 'nothing'))]
    for z,e,k in L: o.append(f'{z if zh else e}: {r[k]:+.3f}'+(f'  [{r["shuffled_low"]:+.3f}, {r["shuffled_high"]:+.3f}]' if k=='shuffled_mean' else ''))
    return '\n'.join(o+[f'p = {r["p"]:.3g}  ({r["trials"]} {"次打乱" if zh else "shuffles"})','→ '+verdict(r,zh)])

def svg(r,zh=False):
    a=np.array(r['null']);v=[*a,r['observed'],r['direct'],0];lo,hi=min(v)-.06,max(v)+.14*(max(v)-min(v))+.02;X=lambda q:60+(q-lo)/(hi-lo)*780;h,e=np.histogram(a,bins=max(8,min(40,int((a.max()-a.min())/(hi-lo)*200)+1)));t=[]
    T=lambda x,y,s,z=15,c='#1a1a1a',an='start',b='':t.append(f'<text x="{x:.1f}" y="{y}" font-size="{z}" fill="{c}" text-anchor="{an}"{" font-weight=\'700\'" if b else ""}>{html.escape(s)}</text>')
    T(30,38,verdict(r,zh),17,b=1);T(30,62,f'{r["score"]}   vs   {r["outcome"]}   ·   n = {r["rows"]:,}',13,'#5c5c5c');Y=300
    for c,x0,x1 in zip(h,e,e[1:]): t.append(f'<rect x="{X(x0):.1f}" y="{Y-c/h.max()*110:.1f}" width="{max(1.5,X(x1)-X(x0)-.6):.1f}" height="{c/h.max()*110:.1f}" fill="#f47230"/>')
    t.append(f'<line x1="60" x2="840" y1="{Y}" y2="{Y}" stroke="#9c9c9c"/>');s=.1 if hi-lo<.8 else .2
    for k in range(math.ceil(lo/s),math.floor(hi/s)+1): T(X(k*s),Y+20,f'{k*s:.1f}'.replace('-','−'),12,'#5c5c5c','middle')
    for q,y,c,z,en in((r['observed'],112,'#257de0','真实数据','real data'),(r['direct'],150,'#00936f','去掉共有部分','without the shared part')):
        t.append(f'<line x1="{X(q):.1f}" x2="{X(q):.1f}" y1="{y+6}" y2="{Y}" stroke="{c}" stroke-width="3"/>');an='end' if X(q)>450 else 'start';T(X(q)+(6 if an=='start' else -6),y+12,f'{z if zh else en}: {q:+.3f}'.replace('-','−'),14,an=an,b=1)
    q=r['shuffled_mean'];an='end' if r['observed']>=q else 'start';T(X(q)+(-14 if an=='end' else 14)*(1+(a.max()-a.min())/(hi-lo)*8),Y-60,f'{"打乱后" if zh else "shuffled"}: {q:+.3f}'.replace('-','−'),14,an=an,b=1)
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 340" font-family="system-ui,\'Noto Sans CJK SC\',\'PingFang SC\',\'Microsoft YaHei\',sans-serif"><rect width="900" height="340" fill="#fff"/>{"".join(t)}</svg>'

def load(path,want):
    f=gzip.open(path,'rt',encoding='utf-8-sig') if path.endswith('.gz') else open(path,encoding='utf-8-sig')
    with f:
        d=csv.DictReader(f);miss=want-set(d.fieldnames or [])
        if miss: raise ValueError(f'no column {sorted(miss)}; the file has {d.fieldnames}')
        c={k:[] for k in want}
        for row in d:
            for k in want:
                try: c[k].append(float(row[k]))
                except (TypeError,ValueError): c[k].append(math.nan)
    return {k:np.array(v) for k,v in c.items()}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter);p.add_argument('csv');p.add_argument('--score',required=True);p.add_argument('--outcome',required=True);p.add_argument('--shuffle',required=True,help='the column whose link to the score you want to test')
    p.add_argument('--trials',type=int,default=500);p.add_argument('--seed',type=int,default=0);p.add_argument('--method',choices=['spearman','pearson'],default='spearman');p.add_argument('--lang',choices=['en','zh'],default='en');p.add_argument('--svg');p.add_argument('--json');a=p.parse_args(argv)
    try:
        if a.trials<20: raise ValueError('use at least 20 trials')
        r=check(load(a.csv,names(a.score)|names(a.outcome)|{a.shuffle}),a.score,a.outcome,a.shuffle,a.trials,a.seed,a.method)
    except (ValueError,SyntaxError,OSError) as e: sys.exit(f'error: {e}')
    print(report(r,a.lang=='zh'))
    if a.svg: open(a.svg,'w',encoding='utf-8').write(svg(r,a.lang=='zh'))
    if a.json: json.dump(r,open(a.json,'w'),indent=1)
if __name__=='__main__': main()
