"""Test the frozen reserve rule and compare matched vs unrelated same-kind readouts."""
import asyncio
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch
from tokenizers import Tokenizer

from fetch_numeric import ARITH, CONTROL
from numeric_trial import decimal_ids, reserve
from replay import HERE
from round2 import paired, read
from transfer import judge, macro
from uncertainty import summarize


async def mismatch(rows, outputs, visits, tok, passed):
    """Assign a whole question's readouts to another same-kind question for evaluation only."""
    from lens_eval import judge as official, prompts, scoring
    judge_fn = official.StringMatchJudge()
    groups = defaultdict(list)
    for i, (_, q) in enumerate(rows):
        groups[q['family'],q['kind']].append(i)
    decoded = [[dict(layer=v, tokens=[tok.decode([i],skip_special_tokens=False) or tok.id_to_token(i)
                                     for i in ids]) for v,ids in zip(visits,item)]
               for item in outputs.tolist()]
    summary = {}
    for family in ARITH:
        n, matched, wrong, comparisons = 0, 0, 0., 0
        for (f,_), indices in groups.items():
            if family != f or len(indices) < 2:
                continue
            for i in indices:
                q = dict(rows[i][1], task_type='Public retrieval', rules='')
                wrong_hits = 0
                for j in indices:
                    observed = decoded[j]
                    parsed = (await judge_fn.map(*prompts.build(q,observed)))['parsed']
                    ok = scoring.score_question(q,observed,parsed)['pass']
                    if i == j:
                        assert ok == ((f,q['id']) in passed)
                        matched += ok
                    else:
                        wrong_hits += ok
                        comparisons += 1
                wrong += wrong_hits / (len(indices)-1)
                n += 1
        summary[family] = dict(eligible=n, comparisons=comparisons, matched=matched/n, mismatched=wrong/n)
    return summary


def evaluate(cache, upstream, entry, split):
    sys.path[:0] = [str(entry), str(upstream), str(upstream/'final-evals')]
    import lexical_lens as lens
    from runner.lens import load_entry
    torch.set_num_threads(2)
    tok = Tokenizer.from_file(str(cache / 'tokenizer.json'))
    rows, _, digest = read(cache,split,tok)
    trace = np.load(cache/split/'ranks.npz', allow_pickle=False)
    assert digest == str(trace['rows_sha256'])
    visits = trace['visits'].tolist()
    assert visits == load_entry(entry/'submission.yaml')[1]
    table, decimals = lens.classes(), decimal_ids(tok)
    original, ranks = trace['chosen'], trace['ranking']
    new = np.array([[reserve(a.tolist(),b[:128].tolist(),table,decimals) for a,b in zip(left,right)]
                    for left,right in zip(original,ranks)])
    assert original.shape == new.shape == (len(rows),10,10)
    assert np.array_equal(original[:,:,:5],new[:,:,:5])
    assert all(len({table[i] for i in ids})==10 for ids in new.reshape(-1,10))
    families = ARITH if split=='arithmetic' else CONTROL
    counts, passes, control = {}, {}, {}
    for name, outputs in [('lexical',original), ('reserve',new)]:
        c, p = judge(rows,tok,torch.tensor(outputs),visits,families)
        counts[name], passes[name] = c,p
        assert sum(d for _,d in c.values()) == len(rows)
        assert sum(n for n,_ in c.values()) == len(p)
        print(split,name,c,macro(c),flush=True)
        if split=='arithmetic':
            control[name] = asyncio.run(mismatch(rows,outputs,visits,tok,p))
    changes = paired(rows,passes['lexical'],passes['reserve'],families)
    for f, t in changes.items():
        assert counts['reserve'][f][0] == t['both'] + t['gains']
        assert counts['lexical'][f][0] == t['both'] + t['losses']
    result = dict(rows_sha256=digest, counts=counts, paired=changes,
                  macro={m:macro(c) for m,c in counts.items()},
                  changed_lists=int(np.any(original!=new,axis=2).sum()), lists=len(rows)*10)
    if split == 'arithmetic':
        # The shared bootstrap helper names its baseline "plain". Here it is Lexical Lens.
        comparison = dict(selected='reserve', counts={'plain':counts['lexical'],'reserve':counts['reserve']},
                          paired={'reserve':changes},
                          macro={'plain':result['macro']['lexical'],'reserve':result['macro']['reserve']})
        estimate = summarize(comparison)
        estimate['positive_interval'] = estimate.pop('advance')
        result['interval'] = estimate
        result['assignment'] = control
        for mode in ['matched','mismatched']:
            result[mode+'_delta'] = sum(control['reserve'][f][mode]-control['lexical'][f][mode]
                                        for f in ARITH)/len(ARITH)
    return result


if __name__ == '__main__':
    paths = [Path(p).resolve() for p in sys.argv[1:4]]
    for split in sys.argv[4:] or ['arithmetic','control']:
        report = evaluate(*paths,split)
        (HERE/f'numeric_{split}.json').write_text(json.dumps(report,indent=2)+'\n')
