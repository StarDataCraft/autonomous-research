"""Exercise exported weights, the ID join and diagnostic endpoints on synthetic inputs."""
from tempfile import TemporaryDirectory
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file
from score_bank import index_bank, metrics, score
from decode import predict, DEFAULT

torch.set_num_threads(2)
order, pairs = index_bank()
weights = load_file(str(DEFAULT))
labels = weights['values']
scores = torch.zeros(len(order),len(labels))
swapped = scores.clone()
for _,l,r,a,b in pairs:
    scores[l,labels==a] = scores[r,labels==b] = 1
    swapped[l,labels==b] = swapped[r,labels==a] = 1
for matrix, goal in [(scores,1.),(swapped,0.),(scores*0,0.5)]:
    result = metrics(matrix,labels,pairs)
    assert all(r['assignment']==goal for r in result.values())
    assert result['all']['both_top1']==(768 if goal==1 else 0)
with TemporaryDirectory() as folder:
    path = Path(folder)/'synthetic.safetensors'
    zeros = {k:torch.zeros(2304,dtype=torch.bfloat16) for k in reversed(order)}
    save_file(zeros,str(path))
    check = score(path,47)
    assert check['all']['ties']==768
    zeros.pop(order[0])
    save_file(zeros,str(path))
    try:
        score(path,47)
    except ValueError as error:
        assert 'question ID' in str(error)
    else:
        raise AssertionError('Missing ID was accepted')
for v in [9,13,17,21,25,29,33,37,41,47]:
    assert predict(weights,torch.ones(2304),v).shape==(5,)
print('Synthetic scorer tests passed for perfect, swapped, tied and missing-ID fixtures.')
print('All ten exported heads loaded. No inference on new questions was performed.')
