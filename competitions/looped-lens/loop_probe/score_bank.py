"""Score one visit on the new bank after independently obtaining its hidden states."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

from safetensors.torch import load_file
import torch
from decode import DEFAULT, logits

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'controls'


def index_bank():
    texts = (DATA/'questions.jsonl').read_text().splitlines()
    ordered = [json.loads(line)['id'] for line in texts]
    index = {key:i for i,key in enumerate(ordered)}
    groups = []
    with (DATA/'pairs.csv').open() as f:
        for pair in csv.DictReader(f):
            keys = [sha256((pair['pair_id']+'/'+side).encode()).hexdigest()[:20]
                    for side in ['left','right']]
            groups.append((pair['family'],index[keys[0]],index[keys[1]],
                           int(pair['left_value']),int(pair['right_value'])))
    assert len(groups)==768 and len(index)==len(ordered)==1536
    assert sorted(i for _,a,b,_,_ in groups for i in (a,b))==list(range(1536))
    return ordered,groups


def metrics(scores, labels, groups):
    if scores.shape!=(1536,len(labels)) or not torch.isfinite(scores).all():
        raise ValueError('Invalid score matrix')
    output = {}
    predictions = scores.argmax(1).tolist()
    values = labels.tolist()
    matrix = scores.double()
    for family in ['all','add','multiply','subtract']:
        n = wins = tied = both = singles = 0
        for kind,l,r,a,b in groups:
            if family!='all' and kind!=family:
                continue
            ia,ib = values.index(a),values.index(b)
            margin = (matrix[l,ia]-matrix[l,ib])+(matrix[r,ib]-matrix[r,ia])
            wins += int(margin>0)
            tied += int(margin==0)
            hits = int(predictions[l]==ia)+int(predictions[r]==ib)
            both += int(hits==2)
            singles += hits
            n += 1
        output[family] = dict(pairs=n,assignment=(wins+0.5*tied)/n,ties=tied,
                              both_top1=both,individual_top1=singles/(2*n))
    return output


def score(path, visit):
    states = load_file(str(path))
    order, groups = index_bank()
    if set(states)!=set(order):
        raise ValueError('Expected one state keyed by each question ID')
    if any(h.shape!=(2304,) or not h.is_floating_point() for h in states.values()):
        raise ValueError('Expected one floating point vector of width 2304 per ID')
    weights = load_file(str(DEFAULT))
    x = torch.stack([states[key] for key in order])
    return metrics(logits(weights,x,visit),weights['values'],groups)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('states',type=Path)
    parser.add_argument('--visit',type=int,required=True)
    opts = parser.parse_args()
    print(json.dumps(score(opts.states,opts.visit),indent=2))
