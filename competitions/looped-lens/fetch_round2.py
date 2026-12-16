"""Prepare disjoint public examples for mean calibration and cross-family testing."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor
from collections import Counter

from fetch_public import CACHE, fetch, header
from fetch_transfer import SOURCE, FAMILIES

NEW = ['math_two', 'math_steps', 'mind', 'typo', 'hop_product']


def ordered(items):
    return sorted(items, key=lambda r: sha256(('r2/' + r['id']).encode()).digest())


def select(root):
    seen = set()
    ids = set()
    def add(r):
        assert r['id'] not in ids and r['model_input'] not in seen
        seen.add(r['model_input'])
        ids.add(r['id'])

    for r in json.loads((root / 'items.json').read_text()):
        add(r)
    for split in ['val', 'test']:
        for r, _ in json.loads((root / split / 'transfer.json').read_text()):
            add(r)
    assert len(seen) == 450
    with (root / 'index.jsonl').open() as f:
        records = [json.loads(line) for line in f if '"part": "alpha"' in line]
    allowed = [r for r in records if r['public'] and r['license'].startswith('MIT')]
    ref = []
    for family in FAMILIES:
        candidates = ordered(r for r in allowed if r['split'] == 'train' and r['family'] == family)
        count = 0
        for r in candidates:
            if r['model_input'] in seen or r['id'] in ids:
                continue
            add(r)
            ref.append((r, None))
            count += 1
            if count == 32:
                break
        assert count == 32
    yield 'reference', ref
    mapping = {(r['family'], r['id']): r for r in allowed if r['split'] == 'test'}
    test = []
    for family in NEW:
        name = family + '.test.jsonl'
        fetch(SOURCE + name, root / name)
        questions = [json.loads(line) for line in (root / name).read_text().splitlines()]
        count = 0
        for q in ordered(questions):
            if not q["license"].startswith("MIT"):
                continue
            if q['id'] in ids or q['model_input'] in seen:
                continue
            r = mapping[family, q['id']]
            assert q['family'] == family and q['model_input'] == r['model_input']
            assert len(q['options']) == 5 and q['intermediate'] in q['options']
            add(r)
            test.append((r, q))
            count += 1
            if count == 80:
                break
        assert count
    yield 'fresh', test


def download(root, split, items):
    print(split, Counter(r['family'] for r, _ in items), flush=True)
    folder = root / split
    folder.mkdir(exist_ok=True)
    plan = folder / 'rows.json'
    data = json.dumps(items, sort_keys=True)
    if plan.exists() and plan.read_text() != data:
        raise ValueError('Selection changed. Use a fresh cache.')
    plan.write_text(data)
    shards = {}
    for shard in sorted({r['shard'] for r, _ in items}):
        assert shard in {f'alpha/w{k}-000.safetensors' for k in range(8)}
        url = CACHE + 'shards/' + shard
        base, meta = header(url, root / Path(shard).with_suffix('.head').name)
        spec = meta['raw']
        assert spec['dtype'] == 'BF16' and spec['shape'][1:] == [48, 2304]
        shards[shard] = url, base + spec['data_offsets'][0], spec['shape'][0]

    def get(pair):
        i, (r, _) = pair
        url, base, n = shards[r['shard']]
        assert 0 <= r['row'] < n
        length = 48 * 2304 * 2
        start = base + length * r['row']
        fetch(url, folder / f'{i}.bin', start, start + length)

    with ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(get, enumerate(items))):
            if (i+1) % 40 == 0:
                print(split, i+1, flush=True)
    print(split, 'done', flush=True)


if __name__ == '__main__':
    cache = Path(sys.argv[1])
    for name, rows in select(cache):
        download(cache, name, rows)
