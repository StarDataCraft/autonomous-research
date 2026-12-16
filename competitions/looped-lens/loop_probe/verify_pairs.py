"""Independent arithmetic and linkage check. Python standard library only."""
import ast
from collections import Counter
import csv
from hashlib import sha256
import json
import operator
from pathlib import Path
import re

DATA = Path(__file__).resolve().parent/'controls'
OPS = {ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul}


def compute(node):
    if isinstance(node,ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node,ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](compute(node.left),compute(node.right))
    raise ValueError('Unexpected expression')


def verify():
    with (DATA/'pairs.csv').open() as f:
        rows = list(csv.DictReader(f))
    prompts = [json.loads(s) for s in (DATA/'questions.jsonl').read_text().splitlines()]
    source = {p['id']:p for p in prompts}
    assert len(prompts)==len(source)==len({p['model_input'] for p in prompts})==2*len(rows)
    counts = Counter()
    used = set()
    for pair in rows:
        operands = tuple(map(int,re.findall(r'\d+',pair['left'])))
        assert len(operands)==3 and operands not in used
        used.add(operands)
        a,b,f = (int(pair[k]) for k in ('left_value','right_value','final'))
        assert len(set(operands)|{a,b,f})==6
        counts[pair['family'],a>b] += 1
        positions = set()
        for side,gold in [('left',a),('right',b)]:
            expr = pair[side]
            assert tuple(map(int,re.findall(r'\d+',expr)))==operands
            tree = ast.parse(expr,mode='eval').body
            assert isinstance(getattr(tree,side),ast.BinOp)
            assert compute(tree)==f and compute(getattr(tree,side))==gold
            key = sha256((pair['pair_id']+'/'+side).encode()).hexdigest()[:20]
            prompt = source.pop(key)
            assert set(prompt)=={'id','model_input','read_position','read_token'}
            assert f'Calculate {expr}. Return only the final integer.' in prompt['model_input']
            assert prompt['read_token']=='<|message_model|>'
            positions.add(prompt['read_position'])
        assert len(positions)==1
    assert not source and len(counts)==6 and set(counts.values())=={128}
    print(len(rows),'pairs verified, 256 per identity, balanced intermediate ordering')
    print('No repeated operand triple, no intermediate or final value copied from operands')
    print(len(prompts),'prompt links verified, matched token positions within each pair')


if __name__=='__main__':
    verify()
