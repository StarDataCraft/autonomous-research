"""Do benefits persist for target words never used as supervision?"""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from tokenizers import Tokenizer
from collect_data import HERE, VISITS, partition
from retrieve import vocab, coverage
from score import paired
from transfer import judge


def key(q):
    return q['intermediate'].strip().lower()


def run(cache):
    folder = cache/'residual'
    trained = {key(q) for q in json.loads((folder/'fit.json').read_text())}
    trained.update(str(q['target']) for q in partition(cache)[0]['train'])
    tok = Tokenizer.from_file(str(cache/'tokenizer.json'))
    words = vocab(tok)
    result = {'distinct_lowercased_targets':len(trained)}
    for split in ['audit','transfer']:
        info = json.loads((HERE/(split+'.json')).read_text())
        rows = json.loads((folder/(split+'.json')).read_text())
        known = np.array([key(q) in trained for q in rows])
        items = []
        for g in [0,info['gain']]:
            ids = torch.from_numpy(np.load(folder/f'{split}-{g}.npy',allow_pickle=False))
            if split=='audit':
                s = coverage(rows,ids,words).mean(1)
            else:
                families = sorted(set(q['family'] for q in rows))
                _,passed = judge([(None,q) for q in rows],tok,ids,VISITS,families)
                s = np.array([float((q['family'],q['id']) in passed) for q in rows])
            items.append(s)
        ref = json.loads((HERE/(split+'_scores.json')).read_text())
        assert np.allclose(ref['primary']['pooled'],np.mean(items,axis=1))
        result[split] = {}
        for label,mask in [('seen',known),('unseen',~known)]:
            if not mask.any():
                continue
            subset = [q for q,keep in zip(rows,mask) if keep]
            scores = paired(subset,items[0][mask],items[1][mask])
            result[split][label] = dict(n=len(subset),**scores)
            print(split,label,len(subset),scores['pooled'],scores['macro'])
    (HERE/'strata.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    torch.set_num_threads(2)
    run(Path(sys.argv[1]))
