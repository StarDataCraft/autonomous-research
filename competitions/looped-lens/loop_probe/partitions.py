"""Build same-answer pairs before any activation is read."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from operator import add, sub, mul
import json
import re
import sys

HERE = Path(__file__).resolve().parent
VISITS = [9,13,17,21,25,29,33,37,41,47]
TEST = {'(a+b)+c':('add','left'), 'c+(a+b)':('add','right'),
        '(a*b)*c':('multiply','left'), 'c*(a*b)':('multiply','right'),
        '(a-b)+c':('subtract','left'), 'c-(a-b)':('subtract','right')}
DEV = {'(a*b)-c','c-(a+b)','(a+b)-c'}
OPS = {'+':add, '-':sub, '*':mul}


def unpack(q):
    nums = tuple(map(int,re.findall(r'\d+',q['prompt'])))
    x,y,z = nums
    kind = q['kind']
    if q['family'] == 'math_two':
        op = add if kind.startswith('add_') else sub
        m, outer = (op(x,y),z) if 'left' in kind else (op(y,z),x)
        final = m*outer
    else:
        letters = re.findall('[abc]',kind)
        assert tuple(q['meta']['operands'][ord(c)-97] for c in letters) == nums
        first, second = [OPS[c] for c in kind if c in OPS]
        if kind.startswith('('):
            m = first(x,y)
            final = second(m,z)
        else:
            m = second(y,z)
            final = first(x,m)
    assert m == int(q['intermediate']) and final == int(q['answer']), q['id']
    wrapper = ('compute' if q['prompt'].startswith('Compute') else
               'words' if re.search(r'\b(plus|minus|times)\b',q['prompt']) else
               'ask' if q['prompt'].startswith('What') else 'bare')
    return dict(id=q['id'], kind=kind, nums=nums, target=m, final=final, wrapper=wrapper,
                template=re.sub(r'\d+', '#',q['prompt']), text=q['model_input'])


def previous(cache):
    old = set()
    for split in ['val','test','reference','fresh','lexical','arithmetic','control']:
        plan = cache/split/('transfer.json' if split in ('val','test') else 'rows.json')
        if plan.exists():
            old.update(r['model_input'] for r,_ in json.loads(plan.read_text()))
    if (cache/'items.json').exists():
        old.update(r['model_input'] for r in json.loads((cache/'items.json').read_text()))
    return old


def partition(cache):
    root = cache/'probe'
    old = previous(cache)
    rows = [unpack(json.loads(line)) for name in ['math_two_sd','math_two']
            for line in (root/(name+'.jsonl')).read_text().splitlines()]
    assert len({q['text'] for q in rows}) == len({q['id'] for q in rows}) == len(rows) == 5029
    assert not old.intersection(q['text'] for q in rows)
    sides = defaultdict(dict)
    for q in rows:
        if q['kind'] in TEST:
            name,side = TEST[q['kind']]
            k = (name,q['nums'],q['final'])
            assert side not in sides[k]
            sides[k][side] = q
    pairs = []
    for (name, nums, final), group in sorted(sides.items()):
        if len(group) != 2:
            continue
        a,b = group['left'],group['right']
        if a['target'] == b['target'] or set(nums) & {a['target'],b['target']}:
            continue
        pairs.append(dict(left=a['id'],right=b['id'],family=name,final=final,
                          same_wrapper=a['wrapper']==b['wrapper'],nums=nums))
    assert len({p[k] for p in pairs for k in ['left','right']}) == 2*len(pairs)
    protected = {p['nums'] for p in pairs}
    splits = defaultdict(list)
    for q in rows:
        key = ('test' if q['kind'] in TEST else 'excluded' if q['nums'] in protected
               else 'dev' if q['kind'] in DEV else 'train')
        splits[key].append(q)
    for field in ('kind','template'):
        groups = [{r[field] for r in splits[k]} for k in ('train','dev','test')]
        assert sum(map(len,groups)) == len(set.union(*groups))
    assert not protected.intersection(q['nums'] for k in ['train','dev'] for q in splits[k])
    vocab = sorted(set(r['target'] for r in splits['train']))
    assert all(q['target'] in vocab for part in ['dev','test'] for q in splits[part])
    return splits,pairs,vocab


if __name__ == '__main__':
    root = Path(sys.argv[1])
    splits,pairs,vocab = partition(root)
    info = {part:{'n':len(rows),'kinds':dict(Counter(r['kind'] for r in rows)),
                  'templates':len({r['template'] for r in rows}),
                  'ids_sha256':sha256('\n'.join(r['id'] for r in rows).encode()).hexdigest()}
            for part,rows in splits.items()}
    info.update(classes=vocab,pairs=len(pairs),identities=dict(Counter(p['family'] for p in pairs)),
                same_wrapper=sum(p['same_wrapper'] for p in pairs), distinct_finals=len({p['final'] for p in pairs}),
                earlier_texts_checked=len(previous(root)))
    print(json.dumps(info,indent=2))
    (HERE/'partition.json').write_text(json.dumps(info,indent=2)+'\n')
