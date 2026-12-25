import numpy as np,pytest
from scipy.stats import spearmanr
from shuffle_check import check,corr,evaluate,verdict,main
def data(seed,link=0,n=1500):
    r=np.random.default_rng(seed);size=r.lognormal(3,1,n);area=r.lognormal(2,.5,n);count=np.exp(r.normal(0,1,n)+link*np.log(size/area));return dict(size=size,area=area,count=count)
run=lambda d,**k:check(d,'size/area','count*size','count',trials=k.pop('trials',200),**k)
def test_built_in_correlation_is_flagged():
    r=run(data(1));assert r['observed']>.4 and abs(r['excess'])<.06 and r['p']>.05 and r['shared']==['size']
def test_false_alarm_rate():
    hits=sum(run(data(s,n=300),trials=99,seed=s)['p']<.05 for s in range(200));assert 2<=hits<=20      # expected 10
def test_real_links_found_with_sign():
    a,b=run(data(2,.4)),run(data(2,-.4));assert a['p']<.02 and a['excess']>0 and a['direct']>0 and b['p']<.02 and b['excess']<0 and b['direct']<0
def test_matches_scipy_with_ties():
    r=np.random.default_rng(0);a,b=r.integers(0,9,400).astype(float),r.integers(0,9,400).astype(float);assert abs(corr(a,b)-spearmanr(a,b)[0])<1e-12
def test_only_arithmetic():
    for e in('__import__("os")','size.real','[1]','size if 1 else 2','log(size,2)','"a"'):
        with pytest.raises(ValueError): evaluate(e,dict(size=np.ones(3)))
def test_refuses_shuffling_part_of_score():
    with pytest.raises(ValueError): check(data(0),'count/size','count*size','count')
def test_bad_rows_dropped():
    d=data(3);d['size'][:7]=np.nan;d['area'][7:9]=0;assert run(d)['dropped']==9
def test_cli(tmp_path,capsys):
    p=tmp_path/'d.csv';d=data(4,n=50);p.write_text('size,area,count\n'+'\n'.join(f'{a},{b},{c}' for a,b,c in zip(d['size'],d['area'],d['count'])));main([str(p),'--score','size/area','--outcome','count*size','--shuffle','count','--trials','50','--svg',str(tmp_path/'o.svg')]);assert 'rows: 50' in capsys.readouterr().out and '<svg' in (tmp_path/'o.svg').read_text()
    with pytest.raises(SystemExit): main([str(p),'--score','nope','--outcome','count*size','--shuffle','count'])
