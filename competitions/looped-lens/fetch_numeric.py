"""Select unused arithmetic test rows and non-arithmetic validation controls."""
import json
from pathlib import Path
import sys

from fetch_round2 import download, ordered
from fetch_round3 import reserve

ARITH = ('math_two', 'math_two_sd')
CONTROL = ('mind', 'typo')


def remaining(root):
    previous = reserve(root)
    assert json.dumps(previous, sort_keys=True) == (root/'lexical/rows.json').read_text()
    old = json.loads((root/'items.json').read_text())
    for split in ['reference','fresh','lexical','val','test']:
        file = 'transfer.json' if split in ('val','test') else 'rows.json'
        old.extend(r for r,_ in json.loads((root/split/file).read_text()))
    ids, texts = {r['id'] for r in old}, {r['model_input'] for r in old}
    assert len(ids) == len(texts) == 1241
    with (root/'index.jsonl').open() as f:
        source = [json.loads(s) for s in f if '"part": "alpha"' in s]
    mapping = {(r['family'],r['id'],r['split']):r for r in source
               if r['public'] and r['license'].startswith('MIT')}
    for partition, families, split in [('arithmetic',ARITH,'test'), ('control',CONTROL,'val')]:
        items = []
        for family in families:
            from fetch_round2 import SOURCE, fetch
            file = f'{family}.{split}.jsonl'
            fetch(SOURCE+file,root/file)
            for q in ordered(json.loads(s) for s in (root/file).read_text().splitlines()):
                if q['id'] in ids or q['model_input'] in texts or not q['license'].startswith('MIT'):
                    continue
                r = mapping[family,q['id'],split]
                assert q['model_input'] == r['model_input'] and q['family'] == family
                assert len(q['options']) == 5 and q['intermediate'] in q['options']
                ids.add(q['id'])
                texts.add(q['model_input'])
                items.append((r,q))
        yield partition,items


if __name__ == '__main__':
    cache = Path(sys.argv[1])
    for name, rows in remaining(cache):
        download(cache, name, rows)
