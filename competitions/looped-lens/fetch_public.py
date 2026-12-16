"""Read pinned public safetensors byte ranges. No model code or account needed."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sys
from urllib.request import Request, urlopen
import time

MODEL = 'https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/c9d028302cd0f035fdf8e7e91f089a4ce94d2195/'
CACHE = 'https://huggingface.co/datasets/garipovroma/inkling2-mini-activations-charlie/resolve/86a74bb019393b599e67a9c1073593d0447a0eee/'
PRACTICE = 'https://huggingface.co/datasets/NDIF/looped-lens-challenge-test/resolve/ee25afdf76b034b1cc51964ff6e5d6db29e3a7f8/practice/'


def fetch(url, path, start=None, end=None):
    if path.exists() and (start is None or path.stat().st_size == end-start):
        return
    headers = {} if start is None else {'Range': f'bytes={start}-{end-1}'}
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers=headers), timeout=90) as response:
                if start is not None:
                    if response.status != 206 or not response.headers['Content-Range'].startswith(f'bytes {start}-{end-1}/'):
                        raise ValueError('Server failed to honor byte range')
                body = response.read()
                if start is not None and len(body) != end-start:
                    raise ValueError('Incomplete response')
            temp = path.with_suffix('.part')
            temp.write_bytes(body)
            temp.replace(path)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def header(url, path):
    fetch(url, path, 0, 524288)
    raw = path.read_bytes()
    end = int.from_bytes(raw[:8], 'little') + 8
    if end > len(raw):
        raise ValueError('Safetensors metadata exceeds header range')
    return end, json.loads(raw[8:end])


def model_files(dest):
    file = MODEL+'model-00001-of-00001.safetensors'
    base, tensors = header(file, dest/'model.header')
    for name in ['norm.weight', 'attn_res.output_query', 'unembed.weight']:
        desc = tensors['model.llm.'+name]
        begin, stop = desc['data_offsets']
        step = 33554432
        def part(pos):
            fetch(file, dest/f'{name}-{pos-begin:010d}.bin', base+pos, base+min(stop,pos+step))
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(part,range(begin,stop,step)))
        print(name, desc['dtype'], desc['shape'], flush=True)
    fetch(MODEL+'tokenizer.json',dest/'tokenizer.json')


def practice(dest):
    for kind in ['inputs','private']:
        folder = dest/kind
        folder.mkdir(exist_ok=True)
        fetch(PRACTICE+kind+'/questions.jsonl',folder/'questions.jsonl')
    fetch(CACHE+'index.jsonl',dest/'index.jsonl')
    with (dest/'index.jsonl').open() as f:
        rows = [json.loads(line) for line in f if '"family": "practice"' in line]
    if len(rows)!=10:
        raise ValueError('Expected ten public practice items')
    def item(row):
        if not re.fullmatch(r'alpha/w\d+-\d+.safetensors',row['shard']) or not row['public']:
            raise ValueError('Unexpected source')
        url = CACHE+'shards/'+row['shard']
        folder = dest/str(rows.index(row))
        folder.mkdir(exist_ok=True)
        base, tensors = header(url,folder/'header')
        for key in ['raw','final','top_ids']:
            t = tensors[key]
            start,end = t['data_offsets']
            size = (end-start)//t['shape'][0]
            offset = base+start+size*row['row']
            fetch(url,folder/key,offset,offset+size)
        print('Fetched',row['id'],flush=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(item,rows))
    (dest/'items.json').write_text(json.dumps(rows))


if __name__ == '__main__':
    root = Path(sys.argv[1])
    root.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(2) as pool:
        futures=[pool.submit(fn,root) for fn in [practice,model_files]]
        for task in futures:
            task.result()
