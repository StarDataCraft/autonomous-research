"""Pin CHARLIE public activation ranges, labels and final-state targets."""
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from tokenizers import Tokenizer
from collect_data import CACHE,SOURCE,fetch,header,partition,previous,group

ROOT=Path(__file__).resolve().parent
DOMAINS={
    'arithmetic':'wsbfull_arith wsbfull_chain'.split(),
    'facts':'htl_bridge hop_product hop_city hop_person2 wsbfull_multihop_st wsbfull_model_mh'.split(),
    'multilingual':'ml_seq wsbfull_ml_st wsbfull_ml'.split(),
    'reference':'chain_capital oneword2 couplet couplet1 scene wsbfull_dm'.split()}
FAMILIES=sum(DOMAINS.values(),[])
VISITS=[12,24,36]
ALIGNED=[9,13,17,21,25,29,33,37,41]
KEEP=sorted(set(ALIGNED+VISITS+[0,6,18,30]))
WIDTH=2304*2


def dump(file,obj):
    file.write_text(json.dumps(obj,indent=2)+'\n')


def lines(path):
    return (json.loads(l) for l in path.open())


def prepare(cache):
    path=cache/'passes'
    path.mkdir(exist_ok=True)
    tok=Tokenizer.from_file(str(cache/'tokenizer.json'))
    prior=previous(cache)
    prior.update(q['text'] for s in partition(cache)[0].values() for q in s)
    lookup={}
    for r in lines(cache/'index.jsonl'):
        if r['part']=='alpha' and r['public'] and r['license'].startswith('MIT') and r['split']=='train':
            lookup[r['family'],r['id']]=r
    def locate(q):
        r=lookup[q['family'],q['id']]
        assert r['model_input']==q['model_input'] and r['ids']==tok.encode(q['model_input'],add_special_tokens=False).ids
        assert r['read_position']==len(r['ids'])-1
        return r
    teacher={}
    previous_groups=set()
    for split in ['fit','dev','audit','transfer','reserve']:
        qs=json.loads((cache/'residual'/(split+'.json')).read_text())
        prior.update(q['model_input'] for q in qs)
        previous_groups.update(map(group,qs))
        if split in ('fit','dev','audit'):
            qs.sort(key=lambda q:sha256(('pass/'+q['id']).encode()).digest())
            teacher[split]=[locate(q) for q in qs[:768 if split=='fit' else 192]]
    jobs=defaultdict(list)
    fresh=[]
    excluded=Counter()
    for f in FAMILIES:
        name=f+'.jsonl'
        fetch(SOURCE.replace('/eval/','/train/')+name,path/name)
        for q in lines(path/name):
            assert q['family']==f and q['split']=='train'
            if not q['license'].startswith('MIT') or (f,q['id']) not in lookup:
                excluded['license_or_cache']+=1
                continue
            if q['model_input'] in prior or group(q) in previous_groups:
                excluded['overlap']+=1
                continue
            r=locate(q)
            assert q['intermediate'] and q['answer'] is not None
            assert Path(q['id']).name==q['id']
            prior.add(q['model_input'])
            fresh.append(q)
            jobs[r['shard']].append(r)
    assert len(set(q['id'] for q in fresh))==len(fresh)
    assert set(q['family'] for q in fresh)==set(FAMILIES)
    for k,items in [('fresh',fresh),*teacher.items()]:
        (path/(k+'.json')).write_text(json.dumps(items,sort_keys=True))
    meta=dict(rows=len(fresh),families=dict(Counter(q['family'] for q in fresh)),excluded=dict(excluded),
              visits=KEEP,manifests={k:sha256((path/(k+'.json')).read_bytes()).hexdigest() for k in ['fresh',*teacher]})
    print(meta,flush=True)
    dump(ROOT/'data.json',meta)
    work=[]
    for shard in sorted(set(jobs)|{r['shard'] for qs in teacher.values() for r in qs}):
        assert shard in {f'alpha/w{i}-000.safetensors' for i in range(8)}
        url=CACHE+'shards/'+shard
        base,desc=header(url,cache/Path(shard).with_suffix('.head').name)
        keys=json.loads(desc['__metadata__']['keys'])
        for r in jobs[shard]+[r for qs in teacher.values() for r in qs if r['shard']==shard]:
            assert keys[r['row']]==r['key']
        for name in ['final','top_ids']:
            a,b=desc[name]['data_offsets']
            fetch(url,path/(Path(shard).stem+'.'+name+'.bin'),base+a,base+b)
        assert desc['raw']['dtype']=='BF16' and desc['raw']['shape']==[len(keys),48,2304]
        parts=[]
        for r in sorted(jobs[shard],key=lambda x:x['row']):
            out=path/(r['id']+'.raw')
            if out.exists() and out.stat().st_size==len(KEEP)*WIDTH:
                continue
            i=r['row']
            if not parts or i-parts[-1][-1][0]>3 or i-parts[-1][0][0]>=80:
                parts.append([])
            parts[-1].append((i,out))
        for part in parts:
            work.append((url,base+desc['raw']['data_offsets'][0],part))
    (path/'teachers.ready').write_text('ready')
    def run(job):
        url,start,items=job
        lo,hi=items[0][0],items[-1][0]+1
        tmp=items[0][1].with_suffix('.range')
        fetch(url,tmp,start+lo*48*WIDTH,start+hi*48*WIDTH)
        buf=tmp.read_bytes()
        for idx,out in items:
            offsets=[(48*(idx-lo)+v)*WIDTH for v in KEEP]
            partial=out.with_suffix('.tmp')
            partial.write_bytes(b''.join(buf[i:i+WIDTH] for i in offsets))
            partial.replace(out)
        tmp.unlink()
    print(len(work),'ranges',flush=True)
    with ThreadPoolExecutor(4) as pool:
        for i,_ in enumerate(pool.map(run,work)):
            if i%50==0:print(i+1,len(work),flush=True)


def records(cache,name):
    payload=(cache/'passes'/(name+'.json')).read_bytes()
    assert sha256(payload).hexdigest()==json.loads((ROOT/'data.json').read_text())['manifests'][name]
    return json.loads(payload)


if __name__=='__main__':
    prepare(Path(sys.argv[1]))
