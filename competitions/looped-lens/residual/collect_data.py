"""Fetch disjoint public CHARLIE rows. Retain only ten states per prompt."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from tokenizers import Tokenizer
from fetch_transfer import SOURCE
from fetch_public import CACHE, fetch, header
from partitions import previous, partition

HERE = Path(__file__).resolve().parent
SEEN = 'calendar math_one mind math_steps typo hop_person hop_landmark'.split()
NEW = 'htl_bridge hop_person2 chain_capital couplet1 ml_seq scene hop_city couplet oneword2 wsbfull_arith wsbfull_basic'.split()
VISITS = [12,24,34,35,36,43,44,45,46,47]
WIDTH = 2304*2


def group(q):
    return q['family']+'/'+str(q.get('group') or q['id'])


def split(q):
    if q['family'] in NEW:
        return 'transfer'
    b = int(sha256(group(q).encode()).hexdigest(),16)%10
    return {0:'dev',1:'audit'}.get(b,'fit')


def plan(root):
    path = root/'residual'
    path.mkdir(exist_ok=True)
    tok = Tokenizer.from_file(str(root/'tokenizer.json'))
    seen = previous(root)
    probe,_,_ = partition(root)
    seen.update(q['text'] for s in probe.values() for q in s)
    rows = {}
    for line in (root/'index.jsonl').open():
        r = json.loads(line)
        if r['part']=='alpha' and r['public'] and r['license'].startswith('MIT'):
            rows[r['family'],r['id']] = r
    jobs = defaultdict(list)
    records = defaultdict(list)
    excluded = Counter()
    for f in SEEN+NEW:
        test = f in NEW
        name = f+('.test.jsonl' if test else '.jsonl')
        fetch((SOURCE if test else SOURCE.replace('/eval/','/train/'))+name,path/name)
        for line in (path/name).read_text().splitlines():
            q = json.loads(line)
            assert q['family']==f and q['split']==('test' if test else 'train')
            r = rows.get((f,q['id']))
            if not r or not q['license'].startswith('MIT'):
                excluded['license_or_cache'] += 1
                continue
            if q['model_input'] in seen:
                excluded['seen'] += 1
                continue
            assert q['model_input']==r['model_input'] and q['split']==r['split']
            assert tok.encode(q['model_input'],add_special_tokens=False).ids==r['ids']
            assert r['read_position']==len(r['ids'])-1
            q['exact_ids'] = [t for t in q['target_single']
                              if tok.decode([t]).strip().lower()==q['intermediate'].strip().lower()]
            if not test and not q['exact_ids']:
                excluded['no_exact_token'] += 1
                continue
            part = split(q)
            if test:
                assert len(q['options'])==5 and q['intermediate'] in q['options']
            records[part].append(q)
            seen.add(q['model_input'])
            jobs[r['shard']].append((r['row'],q['id'],r['key']))
    info = {}
    groups = set()
    for part,qs in records.items():
        g = set(map(group,qs))
        assert not g & groups
        groups |= g
        payload = json.dumps(qs,sort_keys=True).encode()
        (path/(part+'.json')).write_bytes(payload)
        info[part] = dict(n=len(qs),groups=len(g),families=dict(Counter(q['family'] for q in qs)),
                          sha256=sha256(payload).hexdigest())
    info['excluded'] = dict(excluded)
    print(info,flush=True)
    (HERE/'data.json').write_text(json.dumps(info,indent=2)+'\n')
    return jobs


def collect(root):
    download(root,plan(root))


def download(root,jobs):
    path = root/'residual'
    work = []
    for shard,items in sorted(jobs.items()):
        assert shard in {f'alpha/w{i}-000.safetensors' for i in range(8)}
        url = CACHE+'shards/'+shard
        base,meta = header(url,root/Path(shard).with_suffix('.head').name)
        keys = json.loads(meta['__metadata__']['keys'])
        desc = meta['raw']
        assert desc['dtype']=='BF16' and desc['shape']==[len(keys),48,2304]
        batches = []
        for i,qid,key in sorted(items):
            assert keys[i]==key and Path(qid).name==qid
            out = path/(qid+'.bin')
            if out.exists() and out.stat().st_size==WIDTH*10:
                continue
            if not batches or i-batches[-1][-1][0]>2 or i-batches[-1][0][0]>=80:
                batches.append([])
            batches[-1].append((i,out))
        for b in batches:
            work.append((url,base+desc['data_offsets'][0],b))
    def receive(job):
        url,start,items = job
        a,b = items[0][0],items[-1][0]+1
        temp = items[0][1].with_suffix('.range')
        fetch(url,temp,start+48*WIDTH*a,start+48*WIDTH*b)
        buf = temp.read_bytes()
        for i,out in items:
            offsets = [(48*(i-a)+v)*WIDTH for v in VISITS]
            part = out.with_suffix('.tmp')
            part.write_bytes(b''.join(buf[p:p+WIDTH] for p in offsets))
            part.replace(out)
        temp.unlink()
    print('Ranges',len(work),flush=True)
    with ThreadPoolExecutor(4) as pool:
        for i,_ in enumerate(pool.map(receive,work)):
            if i%50==0: print(i+1,len(work),flush=True)


if __name__=='__main__':
    collect(Path(sys.argv[1]))
