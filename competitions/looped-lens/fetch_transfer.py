"""Fetch only the public rows used for the independent transfer experiment."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

from fetch_public import fetch, header, CACHE

SOURCE = 'https://huggingface.co/datasets/garipovroma/inkling2-mini-restart-families/resolve/69c148e5ad5e31bc893daece23d7c5854c812370/eval/'
FAMILIES = ['calendar','math_one','hop_landmark','hop_person']


def main(dest, split):
    exclude = {json.loads(line)['model_input'] for line in (dest/'inputs/questions.jsonl').read_text().splitlines()}
    records = {}
    with (dest/'index.jsonl').open() as f:
        for line in f:
            r = json.loads(line)
            if r['part']=='alpha' and r['family'] in FAMILIES and r['public'] and r['split']==split:
                records[r['family'],r['id']]=r
    folder=dest/split
    folder.mkdir(exist_ok=True)
    selected=[]
    for family in FAMILIES:
        name=family+'.'+split+'.jsonl'
        fetch(SOURCE+name,folder/name)
        for line in (folder/name).read_text().splitlines():
            q=json.loads(line)
            if q['model_input'] in exclude:
                continue
            row=records[family,q['id']]
            assert q['model_input']==row['model_input'] and row['license'].startswith('MIT')
            assert q['intermediate'] in q['options'] and len(q['options'])==5
            selected.append((row,q))
    print(split,len(selected),'after removing exact practice inputs',flush=True)
    links={}
    for shard in sorted({row['shard'] for row,q in selected}):
        assert shard in {f'alpha/w{k}-000.safetensors' for k in range(8)}
        url=CACHE+'shards/'+shard
        start,meta=header(url,dest/Path(shard).with_suffix('.head').name)
        desc=meta['raw']
        assert desc['dtype']=='BF16' and desc['shape'][1:]==[48,2304]
        links[shard]=url,start+desc['data_offsets'][0]
    def get(item):
        i,(row,q)=item
        url,base=links[row['shard']]
        size=48*2304*2
        start=base+row['row']*size
        fetch(url,folder/f'{i}.bin',start,start+size)
    with ThreadPoolExecutor(4) as pool:
        for i,_ in enumerate(pool.map(get,enumerate(selected))):
            if i%50==0:print('cached',i+1,flush=True)
    (folder/'transfer.json').write_text(json.dumps(selected))


if __name__=='__main__':
    for s in ('val','test'):
        main(Path(sys.argv[1]),s)
