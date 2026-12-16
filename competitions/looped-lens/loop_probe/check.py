"""Verification independent of training. Never call NDIF or a remote judge."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import subprocess

from safetensors.torch import load_file,save_file
import torch
from partitions import HERE,VISITS,partition
from verify_pairs import verify,DATA
from decode import logits,predict,DEFAULT
from train import load,labels


def check(cache,upstream):
    sys.path[:0] = [str(upstream), str(HERE.parent)]
    from runner.lens import load as load_questions
    from smoke import LocalTokenizer
    verify()
    os.environ['DATASET_PATH'] = str(DATA)
    tok = LocalTokenizer(cache)
    prompts = load_questions(tok)
    assert all(len(tok(q['model_input'],False)['input_ids'])-1 == q['read_position'] for q in prompts)
    print('Official input loader accepted',len(prompts),'prompts with pinned tokenizer adapter')
    splits,pairs,values = partition(cache)
    assert {q['text'] for rows in splits.values() for q in rows}.isdisjoint(q['model_input'] for q in prompts)
    settings = json.loads((HERE/'selection.json').read_text())
    assert hashlib.sha256(DEFAULT.read_bytes()).hexdigest() == settings['sha256']
    assert settings['selected_visit'] == VISITS[max(range(10),key=lambda j:
        settings['correct_by_visit_and_alpha'][j][settings['alphas'].index(settings['selected_alpha'])])]
    weights = load_file(str(DEFAULT))
    assert weights['values'].tolist()==values
    assert len(weights)==21 and all(torch.isfinite(t).all() for t in weights.values())
    results = json.loads((HERE/'results.json').read_text())
    x = load(cache,'test')
    truth = labels(splits['test'],values)
    idx = {q['id']:i for i,q in enumerate(splits['test'])}
    for j,v in enumerate(VISITS):
        y = logits(weights,x[:,j],v)
        table = results['probes'][str(v)]
        assert (y.argmax(-1)==truth).sum().item()==table['rows_top1']
        hits=both=ties=0
        for p in pairs:
            l,r = [idx[p[k]] for k in ['left','right']]
            g,h = truth[l],truth[r]
            diff = float(y[l,g])+float(y[r,h])-float(y[l,h])-float(y[r,g])
            hits += diff > 0
            ties += diff == 0
            both += bool(y[l].argmax()==g and y[r].argmax()==h)
        assert (hits,ties,both)==(table['correct'],table['tied'],table['both_top1'])
        torch.testing.assert_close(y[:1],logits(weights,x[0:1,j],v),atol=1e-5,rtol=1e-5)
    print('Reloaded all 10 probes. Reproduced 9,150 classifications and 910 paired comparisons.')
    for invalid,visit in [(torch.zeros(1,4),9),(torch.zeros(2304),0),(torch.full((2304,),float('nan')),9)]:
        try:
            logits(weights,invalid,visit)
        except ValueError:
            continue
        raise AssertionError('Invalid input was accepted')
    with tempfile.TemporaryDirectory() as tmp:
        h = x[:2,-1].contiguous().bfloat16()
        p = str(Path(tmp)/'sample.safetensors')
        save_file({'h':h},p)
        cli = subprocess.check_output([sys.executable,'-B',str(HERE/'decode.py'),p,'--visit','47'],text=True)
        assert json.loads(cli)==predict(weights,h,47).tolist()
    print('CLI output matched the library. Wrong width, unsupported visit and NaN rejected.')


if __name__=='__main__':
    torch.set_num_threads(2)
    check(*(Path(arg).resolve() for arg in sys.argv[1:]))
