"""Score saved readouts. No fit, hyperparameter search or network access."""
import asyncio
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch
from tokenizers import Tokenizer
from collect_data import HERE, VISITS, group
from fit_map import read, digest
from retrieve import vocab, summarize, coverage
from transfer import judge
from round2 import read as historical

SEED = 20261217


def paired(rows,a,b):
    rng = np.random.default_rng(SEED)
    family = np.array([q['family'] for q in rows])
    ids = np.array(list(map(group,rows)))
    groups = sorted(set(family))
    parts = {}
    draws = []
    for f in groups:
        idx = family==f
        x,y = a[idx],b[idx]
        _,codes = np.unique(ids[idx],return_inverse=True)
        count = np.bincount(codes)
        sums = np.bincount(codes,weights=y-x)
        sample = rng.integers(len(count),size=(10000,len(count)))
        draws.append(sums[sample].sum(1)/count[sample].sum(1))
        parts[f] = dict(n=len(x),base=float(x.mean()),candidate=float(y.mean()),
                        gains=int((y>x).sum()),losses=int((y<x).sum()),groups=len(count))
    base,new = [float(np.mean([d[k] for d in parts.values()])) for k in ('base','candidate')]
    return dict(families=parts,macro=[base,new],delta=new-base,
                interval95=np.quantile(np.mean(draws,axis=0),[.025,.975]).tolist(),
                pooled=[float(a.mean()),float(b.mean())],
                gains=int((b>a).sum()),losses=int((b<a).sum()))


async def controls(rows,ids,tok,words,observed,multiple):
    from lens_eval import judge as official, prompts, scoring
    evaluator = official.StringMatchJudge()
    decoded = [[dict(layer=v,tokens=[tok.decode([i],skip_special_tokens=False) or tok.id_to_token(i)
                          for i in line]) for v,line in zip(VISITS,item)] for item in ids.tolist()]
    family = np.array([q['family'] for q in rows])
    kind = np.array([q['kind'] for q in rows])
    groups = np.array(list(map(group,rows)))
    counts = [Counter(words[t] for line in item for t in line) for item in ids.tolist()]
    out = {'family':[], 'kind':[]}
    pairs = Counter()
    for i,q in enumerate(rows):
        score = np.zeros(len(rows))
        different = (family==family[i]) & (groups!=groups[i])
        if multiple:
            task = dict(q,task_type='Public retrieval',rules='')
            for j in [i,*np.flatnonzero(different)]:
                lines = decoded[j]
                parsed = (await evaluator.map(*prompts.build(task,lines)))['parsed']
                score[j] = float(scoring.score_question(task,lines,parsed)['pass'])
        else:
            target = q['intermediate'].strip().lower()
            for j in [i,*np.flatnonzero(different)]:
                score[j] = counts[j][target]/len(VISITS)
        assert score[i]==observed[i]
        for key,idx in [('family',different),('kind',different & (kind==kind[i]))]:
            if idx.any():
                out[key].append((i,score[idx].mean()))
                pairs[key] += int(idx.sum())
    result = {}
    for key,values in out.items():
        idx,other = zip(*values)
        fam = family[list(idx)]
        def macro(x):
            return float(np.mean([np.mean(x[fam==f]) for f in sorted(set(fam))]))
        result[key] = dict(items=len(idx),comparisons=pairs[key],families=len(set(fam)),
                           matched=macro(observed[list(idx)]),mismatched=macro(np.array(other)))
    return result


def evaluate(cache,split):
    tok = Tokenizer.from_file(str(cache/'tokenizer.json'))
    words = vocab(tok)
    info = json.loads((HERE/(split+'.json')).read_text())
    choice = json.loads((HERE/'dev.json').read_text())
    assert info['gain']==choice['gain'] and info['weights']==choice['weights']
    if split in ['audit','transfer']:
        rows,raw = read(cache,split)
    else:
        meta,x,_ = historical(cache,split,tok)
        rows,raw = [q for _,q in meta],x[:,VISITS]
    assert digest(raw)==info['states']
    result = {'split':split,'gain':info['gain'],'metric':'visit recall' if split=='audit' else 'string-match plurality'}
    conf,individual,covered = [],[],[]
    for g in [0,info['gain']]:
        path = cache/'residual'/f'{split}-{g}.npy'
        assert sha256(path.read_bytes()).hexdigest()==info['outputs'][str(g)]
        ids = torch.from_numpy(np.load(path,allow_pickle=False))
        assert summarize(rows,ids,words)==info['scores'][str(g)]
        hits = coverage(rows,ids,words)
        covered.append(hits.any(1).astype(float))
        if split=='audit':
            values = hits.mean(1)
        else:
            families = sorted(set(q['family'] for q in rows))
            counts,passed = judge([(None,q) for q in rows],tok,ids,VISITS,families)
            values = np.array([float((q['family'],q['id']) in passed) for q in rows])
            assert len(passed)==values.sum()==sum(n for n,_ in counts.values())
            if g==0 and split in ['test','lexical']:
                assert counts==json.loads((HERE.parent/'components.json').read_text())[split]['counts']['lexical']
        individual.append(values)
        if split in ['audit','transfer']:
            conf.append(asyncio.run(controls(rows,ids,tok,words,values,split!='audit')))
    result['primary'] = paired(rows,*individual)
    result['coverage'] = paired(rows,*covered)
    result['counts'] = [int(x.sum()) for x in (covered if split=='audit' else individual)]
    if conf:
        result['control'] = conf
        for k in ['family','kind']:
            change = {v:conf[1][k][v]-conf[0][k][v] for v in ['matched','mismatched']}
            result[k+'_lift'] = change
            if k=='family':
                assert np.isclose(change['matched'],result['primary']['delta'])
        result['passes_gate'] = bool(result['primary']['interval95'][0]>0 and
                                      result['primary']['delta']>result['family_lift']['mismatched'])
    (HERE/(split+'_scores.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(split,result['primary'],result.get('family_lift'),result.get('passes_gate'),flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    evaluate(Path(sys.argv[1]),sys.argv[2])
