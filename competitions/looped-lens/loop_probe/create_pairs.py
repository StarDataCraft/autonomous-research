"""Generate balanced, ordered-operand-matched arithmetic controls. No inference."""
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
import sys

from tokenizers import Tokenizer
from partitions import HERE, partition, previous

DATA = HERE/'controls'


def bank(cache):
    splits, _, labels = partition(cache)
    seen = {q['nums'] for part in splits.values() for q in part}
    earlier = previous(cache)
    assert len(earlier)==1723, 'Build the earlier public benchmarks first to enforce exclusions'
    seen.update(tuple(map(int,re.findall(r'\d+',text.split('<|content_text|>')[-1]))) for text in earlier)
    for family in ['multiply','subtract','add']:
        pool = {True:[],False:[]}
        for x,y,z in product(range(1,21),repeat=3):
            if len({x,y,z})<3 or (x,y,z) in seen:
                continue
            a,b,f,left,right = {
                'multiply': (x*y,y*z,x*y*z,f'({x} * {y}) * {z}',f'{x} * ({y} * {z})'),
                'subtract': (x-y,y-z,x-y+z,f'({x} - {y}) + {z}',f'{x} - ({y} - {z})'),
                'add': (x+y,y+z,x+y+z,f'({x} + {y}) + {z}',f'{x} + ({y} + {z})')
            }[family]
            if a not in labels or b not in labels or len({a,b,f,x,y,z}) != 6:
                continue
            key = sha256(f'pair-v1/{family}/{x}/{y}/{z}'.encode()).hexdigest()
            pool[a>b].append((key,(x,y,z),left,right,a,b,f))
        for group in pool.values():
            assert len(group) >= 128
            for key,nums,left,right,a,b,f in sorted(group)[:128]:
                seen.add(nums)
                yield dict(pair_id=key[:16], family=family, left=left, right=right,
                           left_value=a, right_value=b, final=f)


def export(cache):
    DATA.mkdir(exist_ok=True)
    rows = sorted(bank(cache),key=lambda q:q['pair_id'])
    tok = Tokenizer.from_file(str(cache/'tokenizer.json'))
    prompts = []
    with (DATA/'pairs.csv').open('w', newline='') as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader()
        for pair in rows:
            out.writerow(pair)
            lengths = []
            for side in ('left','right'):
                expr = pair[side]
                prompt = f'Calculate {expr}. Return only the final integer.'
                text = ('<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>'
                        '<|message_user|><|content_text|>'+prompt+'<|end_message|><|message_model|>')
                ids = tok.encode(text,add_special_tokens=False).ids
                lengths.append(len(ids))
                key = sha256((pair['pair_id']+'/'+side).encode()).hexdigest()[:20]
                prompts.append(dict(id=key,model_input=text,read_position=len(ids)-1,
                                    read_token=tok.decode([ids[-1]],skip_special_tokens=False)))
            assert lengths[0]==lengths[1]
    with (DATA/'questions.jsonl').open('w') as out:
        for row in sorted(prompts,key=lambda q:q['id']):
            print(json.dumps(row),file=out)
    print(len(rows),'pairs and',len(prompts),'unlabeled prompts prepared')


if __name__=='__main__':
    export(Path(sys.argv[1]))
