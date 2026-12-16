"""Reserve unused rows of the public auxiliary test partitions."""
import json
from pathlib import Path
import sys

from fetch_round2 import SOURCE, download, fetch, ordered, select

TASKS = ['math_two', 'math_steps', 'mind', 'typo', 'math_two_sd']


def reserve(root):
    previous = json.loads((root / 'items.json').read_text())
    for split in ['val', 'test']:
        previous.extend(r for r, _ in json.loads((root / split / 'transfer.json').read_text()))
    for name, items in select(root):
        assert json.dumps(items, sort_keys=True) == (root / name / 'rows.json').read_text()
        previous.extend(r for r, _ in items)
    ids = {r['id'] for r in previous}
    seen = {r['model_input'] for r in previous}
    assert len(ids) == len(seen) == 918
    with (root / 'index.jsonl').open() as stream:
        rows = [json.loads(s) for s in stream if '"part": "alpha"' in s]
    mapping = {(r['family'], r['id']):r for r in rows if r['public']
               and r['license'].startswith('MIT') and r['split'] == 'test'}
    selected = []
    for family in TASKS:
        name = family + '.test.jsonl'
        fetch(SOURCE + name, root / name)
        count = 0
        for q in ordered(json.loads(s) for s in (root / name).read_text().splitlines()):
            if q['id'] in ids or q['model_input'] in seen or not q['license'].startswith('MIT'):
                continue
            r = mapping[family, q['id']]
            assert q['model_input'] == r['model_input'] and q['family'] == family
            assert len(q['options']) == 5 and q['intermediate'] in q['options']
            selected.append((r, q))
            ids.add(q['id'])
            seen.add(q['model_input'])
            count += 1
            if count == 80:
                break
        assert count
    assert len(seen) == len(ids) == 918 + len(selected)
    return selected


if __name__ == '__main__':
    root = Path(sys.argv[1])
    download(root, 'lexical', reserve(root))
