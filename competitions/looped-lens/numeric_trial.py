"""Exploratory fixed-rule replay on two previously analyzed datasets."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
from tokenizers import Tokenizer

from replay import HERE
from round2 import paired
from transfer import judge, macro


def decimal_ids(tok):
    return frozenset(i for i in range(199998)
                     if tok.decode([i], skip_special_tokens=False).strip().isdecimal())


def reserve(original, ranked, table, decimals):
    """Use four short, local lists. No options, examples or other layers."""
    numbers = []
    seen = set()
    for i in ranked:
        if i in decimals and table[i] not in seen:
            numbers.append(i)
            seen.add(table[i])
    if len(numbers) < 8:
        return original
    result = original[:5]
    seen = {table[i] for i in result}
    for i in numbers + original[5:]:
        if table[i] not in seen:
            result.append(i)
            seen.add(table[i])
            if len(result) == 10:
                break
    return result


def compare(cache, upstream, entry):
    sys.path[:0] = [str(entry), str(upstream)]
    import lexical_lens as lens
    tok = Tokenizer.from_file(str(cache / 'tokenizer.json'))
    decimals = decimal_ids(tok)
    table = lens.classes()
    summary = {}
    for split in ['lexical','test']:
        f = cache/split
        rows = json.loads((f/('transfer.json' if split=='test' else 'rows.json')).read_text())
        frozen = json.loads((HERE/'components.json').read_text())[split]['counts']['lexical']
        data = np.load(f/'ranks.npz')
        visits = data['visits'].tolist()
        assert str(data['rows_sha256']) == json.loads((HERE/'diagnosis.json').read_text())[split]['rows_sha256']
        old = data['chosen']
        new = np.array([[reserve(a.tolist(),b[:128].tolist(),table,decimals) for a,b in zip(left,right)]
                        for left,right in zip(old,data['ranking'])])
        assert np.array_equal(old[:,:,:5],new[:,:,:5])
        base,p = judge(rows,tok,torch.tensor(old),visits,list(frozen))
        assert base == frozen
        c,q = judge(rows,tok,torch.tensor(new),visits,list(frozen))
        summary[split] = dict(baseline=base, candidate=c, delta=macro(c)-macro(base),
                              paired=paired(rows,p,q,list(frozen)))
        print(split,base,c,summary[split]['delta'],len(q-p),len(p-q))
    (HERE/'numeric_dev.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    torch.set_num_threads(2)
    compare(*(Path(p).resolve() for p in sys.argv[1:]))
