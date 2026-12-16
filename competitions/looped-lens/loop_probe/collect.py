"""Fetch pinned, public arithmetic training activations in contiguous ranges."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch_public import CACHE, MODEL, fetch, header
from fetch_transfer import SOURCE

FAMILIES = ('math_two_sd', 'math_two')
WIDTH = 48 * 2304 * 2


def prepare(root):
    folder = root / 'probe'
    folder.mkdir(exist_ok=True, parents=True)
    fetch(CACHE+'index.jsonl', root/'index.jsonl')
    fetch(MODEL+'tokenizer.json', root/'tokenizer.json')
    labels = {}
    for family in FAMILIES:
        file = family+'.jsonl'
        fetch(SOURCE.replace('/eval/', '/train/')+file, folder/file)
        for line in (folder/file).read_text().splitlines():
            q = json.loads(line)
            assert q['family'] == family and q['split'] == 'train' and q['license'].startswith('MIT')
            assert q['id'] not in labels
            labels[q['id']] = q
    shards = defaultdict(list)
    with (root/'index.jsonl').open() as stream:
        for line in stream:
            if '"family": "math_two' not in line:
                continue
            r = json.loads(line)
            if r['part'] != 'alpha' or r['split'] != 'train' or r['family'] not in FAMILIES:
                continue
            assert r['public'] and r['license'].startswith('MIT')
            q = labels[r['id']]
            assert r['model_input'] == q['model_input'] and q['family'] == r['family']
            shards[r['shard']].append(r)
    rows, jobs = [], []
    for shard, items in sorted(shards.items()):
        assert shard in {f'alpha/w{i}-000.safetensors' for i in range(8)}
        url = CACHE+'shards/'+shard
        base, meta = header(url, root/Path(shard).with_suffix('.head').name)
        t = meta['raw']
        assert t['dtype']=='BF16' and t['shape'][1:]==[48,2304]
        parts = []
        for r in sorted(items, key=lambda r:r['row']):
            assert 0 <= r['row'] < t['shape'][0]
            if not parts or r['row'] != parts[-1][-1]['row']+1 or len(parts[-1]) >= 96:
                parts.append([])
            parts[-1].append(r)
        for group in parts:
            name = f"{Path(shard).stem}-{group[0]['row']}-{len(group)}.bin"
            start = base+t['data_offsets'][0]+WIDTH*group[0]['row']
            jobs.append((url, folder/name, start, start+len(group)*WIDTH))
            for j, r in enumerate(group):
                rows.append(dict(id=r['id'], file=name, offset=j, ids=r['ids'], position=r['read_position']))
    assert len(rows)==len(labels)==len({r['id'] for r in rows})==5029
    print('Rows',len(rows),'ranges',len(jobs),flush=True)
    (folder/'locations.json').write_text(json.dumps(rows))
    def receive(job):
        fetch(*job)
        return hashlib.sha256(job[1].read_bytes()).hexdigest()
    with ThreadPoolExecutor(3) as pool:
        for i, digest in enumerate(pool.map(receive,jobs)):
            print(i+1,len(jobs),jobs[i][1].name,digest,flush=True)


if __name__ == '__main__':
    prepare(Path(sys.argv[1]))
