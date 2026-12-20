"""Build or verify the public historical replay cache. No live data."""
import hashlib
import json
from pathlib import Path
import sys
from fetch import NRL, get
from rapid import cache


def inputs(record):
    yield record['id']
    for stamp in record['stamps']:
        yield 'c3/' + stamp.replace('-','').replace(':','').replace('T','_') + '_c3_1024.jpg'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inventory(roots):
    hashes = {}
    for line in Path('continuity.jsonl').read_text().splitlines():
        row = json.loads(line)
        root = next(r for r in roots if (r/row['id']).exists())
        for name in inputs(row):
            value = digest(root/name)
            if hashes.setdefault(name, value) != value:
                raise ValueError(name)
    return hashes


def restore(root, hashes):
    for name in hashes:
        if name.isdigit():
            get(f'{NRL}comet_txts/soho{name}_xy.txt',root/name)
    cache(root,[Path(name).name for name in hashes if name.startswith('c3/')])
    if inventory([root]) != hashes:
        raise ValueError('Archive change detected')


if __name__ == '__main__':
    if sys.argv[1] == 'inventory':
        print(json.dumps(inventory(list(map(Path,sys.argv[2:]))),indent=2))
    elif sys.argv[1] == 'restore':
        restore(Path(sys.argv[2]), json.loads(Path('continuity_inputs.json').read_text()))
