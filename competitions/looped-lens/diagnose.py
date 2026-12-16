"""Account for every failure using the pinned string judge and a post-hoc rank probe."""
import asyncio
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent


def failure(result, matches):
    votes = result['votes']
    target = result['correct_option']
    if result['pass']:
        return 'pass'
    if not matches:
        return 'never_visible'
    if not votes.get(target):
        return 'visible_no_vote'
    return 'tie' if votes[target] == max(votes.values()) else 'outvoted'


async def analyze(cache, upstream, entry, split):
    sys.path[:0] = [str(entry), str(upstream/'final-evals')]
    import lexical_lens
    from lens_eval import data, judge, prompts, scoring
    local = judge.StringMatchJudge()
    tok = Tokenizer.from_file(str(cache/'tokenizer.json'))
    table = np.array(lexical_lens.classes())
    folder = cache/split
    plan = folder/('transfer.json' if split == 'test' else 'rows.json')
    rows = json.loads(plan.read_text())
    digest = sha256(plan.read_bytes())
    for i in range(len(rows)):
        digest.update(sha256((folder/f'{i}.bin').read_bytes()).digest())
    result = np.load(folder/'ranks.npz', allow_pickle=False)
    assert str(result['rows_sha256']) == digest.hexdigest()
    visits = result['visits'].tolist()
    chosen, deep = result['chosen'], result['ranking']
    previous = json.loads((HERE/'components.json').read_text())[split]['counts']['lexical']
    assert len(rows) == len(chosen) == len(deep) == sum(n for _,n in previous.values())

    @lru_cache(None)
    def decode(i):
        return tok.decode([int(i)], skip_special_tokens=False) or tok.id_to_token(int(i))

    families = {k:Counter() for k in previous}
    for (_, q), token_ids, rankings in zip(rows, chosen, deep):
        q = dict(q, task_type='Public retrieval', rules='')
        outputs = [dict(layer=v, tokens=[decode(i) for i in ids]) for v,ids in zip(visits,token_ids)]
        valid, error = data.clean_submission(dict(id=q['id'],readouts=outputs),{q['id']:q})
        assert error is None and valid['readouts'] == outputs
        parsed = (await local.map(*prompts.build(q,outputs)))['parsed']
        status = scoring.score_question(q,outputs,parsed)
        named, _ = scoring.verified_mapping(parsed,outputs,len(q['options']))
        gold = q['options'].index(q['intermediate'])
        visible = any(gold in mapping for mapping in named.values())
        group = families[q['family']]
        reason = failure(status, visible)
        group[reason] += 1
        if reason != 'never_visible':
            continue
        if not status['votes']:
            group['no_option_votes'] += 1
        # Keep the exact callback prefix on ties. Append unseen lexical classes.
        # Never pass this diagnostic extension into an evaluator or candidate.
        best = 513
        key = q['intermediate'].strip().lower()
        for ids, extra in zip(token_ids,rankings):
            used = set(table[ids].tolist()) | {-1}
            assert len(used) == 11
            for i in extra:
                cls = table[i]
                if cls in used:
                    continue
                used.add(cls)
                rank = len(used)-1
                if rank >= best or rank > 100:
                    break
                if decode(i).strip().lower() == key:
                    best = rank
                    break
            assert best <= 100 or len(used) > 101
        bucket = next((k for n,k in [(20,'r11_20'),(50,'r21_50'),(100,'r51_100')] if best<=n),'beyond_100')
        group[bucket] += 1
    for family, group in families.items():
        assert group['pass'] == previous[family][0]
        assert sum(group[k] for k in ['pass','never_visible','visible_no_vote','tie','outvoted']) == previous[family][1]
        assert sum(group[k] for k in ['r11_20','r21_50','r51_100','beyond_100']) == group['never_visible']
    return {'total':sum(families.values(),Counter()), 'families':families,
            'rows_sha256':digest.hexdigest()}


if __name__ == '__main__':
    cache, upstream, entry = (Path(p).resolve() for p in sys.argv[1:4])
    summary = {}
    for name in ['lexical','test']:
        summary[name] = asyncio.run(analyze(cache, upstream, entry, name))
        print(name, summary[name]['total'], flush=True)
    (HERE/'diagnosis.json').write_text(json.dumps(summary,indent=2)+'\n')
