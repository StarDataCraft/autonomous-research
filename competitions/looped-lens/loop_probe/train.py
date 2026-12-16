"""Fit one small calibrated linear classifier per loop visit. Never open test.npy."""
import json
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
import torch
from safetensors.torch import save_file, load_file
from partitions import HERE, VISITS, partition
from decode import DEFAULT, logits

ALPHAS = [0.01, 0.1, 1., 10.]


def load(cache, split):
    data = np.load(cache/'probe'/(split+'.npy'),allow_pickle=False)
    checksum = json.loads((HERE/'activation_audit.json').read_text())[split]
    assert sha256(memoryview(data)).hexdigest() == checksum
    return torch.from_numpy(data)


def labels(rows, values):
    return torch.tensor([values.index(q['target']) for q in rows])


def fit(x, y, size, alphas):
    x = torch.nn.functional.normalize(x.double(),dim=-1)
    center = x.mean(0)
    x -= center
    scale = x.square().sum(-1).mean().sqrt()
    x /= scale
    response = torch.nn.functional.one_hot(y,size).double()
    freq = response.mean(0)
    gram = x.T @ x
    target = x.T @ (response-freq)
    for alpha in alphas:
        matrix = gram.clone()
        matrix.diagonal().add_(alpha)
        w = torch.cholesky_solve(target,torch.linalg.cholesky(matrix))/scale
        bias = freq-center@w
        yield w.T.contiguous().float(), bias.float()


def freeze(cache):
    torch.set_num_threads(2)
    splits,_,vocab = partition(cache)
    x = load(cache,'train')
    dev = load(cache,'dev')
    y = labels(splits['train'],vocab)
    truth = labels(splits['dev'],vocab)
    weights = [{'values':torch.tensor(vocab)} for _ in ALPHAS]
    correct = []
    for i,v in enumerate(VISITS):
        scores = []
        for bank, (w,b) in zip(weights,fit(x[:,i],y,len(vocab),ALPHAS)):
            bank[f'v{v}.weight'],bank[f'v{v}.bias'] = w,b
            output = logits(bank,dev[:,i],v)
            scores.append(int((output.argmax(1)==truth).sum()))
        correct.append(scores)
        print('visit',v,'correct by alpha',scores,flush=True)
    a = int(np.array(correct).sum(0).argmax())
    best = int(np.array(correct)[:,a].argmax())
    bank = weights[a]
    save_file(bank,str(DEFAULT))
    restored = load_file(str(DEFAULT))
    assert all(torch.equal(t,restored[k]) for k,t in bank.items())
    result = dict(visits=VISITS, alphas=ALPHAS, correct_by_visit_and_alpha=correct,
                  development_n=len(truth), selected_alpha=ALPHAS[a], selected_visit=VISITS[best],
                  classes=len(vocab), parameters_per_visit=len(vocab)*2305,
                  trained_parameters=len(vocab)*2305*len(VISITS),bytes=DEFAULT.stat().st_size,
                  sha256=sha256(DEFAULT.read_bytes()).hexdigest(), torch=torch.__version__)
    (HERE/'selection.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':
    freeze(Path(sys.argv[1]))
