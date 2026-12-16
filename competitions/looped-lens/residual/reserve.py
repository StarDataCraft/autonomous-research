"""Reserve public validation prompts and nine further public test partitions."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from tokenizers import Tokenizer
from collect_data import SOURCE, NEW, HERE, previous, partition, group, fetch, download

EXTRA = 'onehop_slice wsbfull_chain wsbfull_model_mh wsbfull_ml wsbfull_ml_st wsbfull_multihop_st wsbfull_dm wsbfull_typo wsbfull_poetry'.split()


def reserve(root):
    path = root/'residual'
    tok = Tokenizer.from_file(str(root/'tokenizer.json'))
    earlier = previous(root)
    earlier.update(q['text'] for s in partition(root)[0].values() for q in s)
    groups,ids = set(),set()
    for k in ['fit','dev','audit','transfer']:
        for q in json.loads((path/(k+'.json')).read_text()):
            earlier.add(q['model_input'])
            groups.add(group(q))
            ids.add(q['id'])
    rows = {}
    for line in (root/'index.jsonl').open():
        r = json.loads(line)
        if r['part']=='alpha' and r['public'] and r['license'].startswith('MIT'):
            rows[r['family'],r['id']] = r
    jobs = defaultdict(list)
    qs = []
    excluded = Counter()
    for f in NEW+EXTRA:
        part = 'val' if f in NEW else 'test'
        file = f+'.'+part+'.jsonl'
        fetch(SOURCE+file,path/file)
        for line in (path/file).read_text().splitlines():
            q = json.loads(line)
            assert q['family']==f and q['split']==part
            r = rows.get((f,q['id']))
            if not r or not q['license'].startswith('MIT'):
                excluded['license_or_cache']+=1
                continue
            if group(q) in groups or q['model_input'] in earlier:
                excluded['duplicate']+=1
                continue
            if len(q.get('options') or [])!=5 or q['intermediate'] not in q['options']:
                excluded['options']+=1
                continue
            assert r['split']==part and q['model_input']==r['model_input']
            assert tok.encode(q['model_input'],add_special_tokens=False).ids==r['ids']
            assert r['read_position']==len(r['ids'])-1 and q['id'] not in ids
            assert q['kind'] is not None
            jobs[r['shard']].append((r['row'],q['id'],r['key']))
            earlier.add(q['model_input'])
            ids.add(q['id'])
            qs.append(q)
    payload = json.dumps(qs,sort_keys=True).encode()
    (path/'reserve.json').write_bytes(payload)
    info = dict(n=len(qs),groups=len(set(map(group,qs))),families=dict(Counter(q['family'] for q in qs)),
                excluded=dict(excluded),sha256=sha256(payload).hexdigest())
    print(info,flush=True)
    (HERE/'reserve_data.json').write_text(json.dumps(info,indent=2)+'\n')
    download(root,jobs)


if __name__=='__main__':
    reserve(Path(sys.argv[1]))
