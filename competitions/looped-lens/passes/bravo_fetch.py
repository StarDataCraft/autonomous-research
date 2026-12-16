"""Read a second source from pinned, publicly accessible byte ranges."""
from pathlib import Path
from collections import Counter,defaultdict
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
import json,re,sys
from tokenizers import Tokenizer
from data import CACHE,ROOT,WIDTH,records,lines,previous,partition,fetch,dump
from collect_data import VISITS

URL='https://huggingface.co/datasets/garipovroma/inkling2-mini-public-bridges-bravo/resolve/65671f92475e151bb503385b10bd7249c44d8ddd/data/eval/'
FAMILIES=['rel_onehop','rel_twohop','cf_onehop','cf_twohop']


def collect(cache):
    dest=cache/'passes'
    tok=Tokenizer.from_file(str(cache/'tokenizer.json'))
    prior=previous(cache)
    prior.update(q['text'] for part in partition(cache)[0].values() for q in part)
    prior.update(q['model_input'] for q in records(cache,'fresh'))
    for key in ['fit','dev','audit','transfer','reserve']:
        prior.update(q['model_input'] for q in json.loads((cache/'residual'/(key+'.json')).read_text()))
    index={r['id']:r for r in lines(cache/'index.jsonl') if r['part']=='bravo' and r['public']
           and r['family'] in FAMILIES and r['split'] in ['val','test'] and r['license']=='MIT'}
    shards=defaultdict(list)
    groups=set()
    out={}
    skips=Counter()
    for part in ['val','test']:
        data=[]
        for f in FAMILIES:
            name=f+'.'+part+'.jsonl'
            fetch(URL+name,dest/name)
            for q in sorted(lines(dest/name),key=lambda q:q['id']):
                r=index[q['id']]
                assert q['family']==r['family']==f and q['license']=='MIT'
                assert r['split']==q['split']==part and r['model_input']==q['model_input']
                assert len(q['options'])==5 and q['intermediate'] in q['options']
                if r['gid'] in groups or r['model_input'] in prior:
                    skips['duplicate_or_earlier']+=1
                    continue
                assert tok.encode(q['model_input'],add_special_tokens=False).ids==r['ids']
                assert r['read_position']==len(r['ids'])-1 and re.fullmatch('g[0-9]+',r['gid'])
                data.append(dict(q,gid=r['gid']))
                shards[r['shard']].append(r)
                groups.add(r['gid'])
                prior.add(r['model_input'])
        payload=json.dumps(data,sort_keys=True).encode()
        (dest/f'bravo-{part}.json').write_bytes(payload)
        out[part]=dict(n=len(data),families=dict(Counter(q['family'] for q in data)),sha256=sha256(payload).hexdigest())
    assert sum(p['n'] for p in out.values())+sum(skips.values())==len(index)
    out['excluded']=dict(skips)
    dump(ROOT/'bravo_data.json',out)
    print(out,len(shards),flush=True)
    def shard(item):
        name,rs=item
        assert re.fullmatch(r'bravo/bravo-s\d+-\d+\.safetensors',name)
        url=CACHE+'shards/'+name
        info=dest/(Path(name).stem+'.head')
        fetch(url,info,0,16384)
        raw=info.read_bytes()
        base=8+int.from_bytes(raw[:8],'little')
        assert base<=len(raw)
        meta=json.loads(raw[8:base])
        keys=json.loads(meta['__metadata__']['keys'])
        d=meta['raw']
        assert d['shape']==[len(keys),48,2304] and d['dtype']=='BF16'
        for r in rs:
            i=r['row']
            assert keys[i]==r['gid']
            target=dest/(r['gid']+'.bravo')
            if target.exists() and target.stat().st_size==10*WIDTH:
                continue
            start=base+d['data_offsets'][0]+i*WIDTH*48
            tmp=target.with_suffix('.range')
            fetch(url,tmp,start,start+48*WIDTH)
            blob=tmp.read_bytes()
            assert blob[6*WIDTH:7*WIDTH]==blob[18*WIDTH:19*WIDTH]==blob[30*WIDTH:31*WIDTH]
            partial=target.with_suffix('.tmp')
            partial.write_bytes(b''.join(blob[v*WIDTH:(v+1)*WIDTH] for v in VISITS))
            partial.replace(target)
            tmp.unlink()
    with ThreadPoolExecutor(4) as pool:
        for i,_ in enumerate(pool.map(shard,sorted(shards.items()))):
            if i%25==0:print(i+1,len(shards),flush=True)


if __name__=='__main__':
    collect(Path(sys.argv[1]))
