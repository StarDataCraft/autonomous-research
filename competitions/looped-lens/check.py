"""Use a local checkout of the official runner to check an offline candidate."""
import io
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import torch

HERE = Path(__file__).resolve().parent
official = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(official))
from runner.lens import load_entry, load_lens
from submit import package

torch.set_num_threads(1)
torch.manual_seed(987)
path = HERE / 'submission'
sys.path.insert(0, str(path))
lens, visits = load_entry(path/'submission.yaml')
assert min(visits)>=0 and max(visits)<48
fn = load_lens(lens)
from agreement import direction
archive = package(path, 200)
with ZipFile(io.BytesIO(archive)) as z:
    assert sorted(z.namelist()) == ['agreement.py','submission.yaml']
    assert z.testzip() is None
print('Official loader and package check passed',lens, visits)
print('CPU simulation with torch',torch.__version__)
hidden=2304
projection = torch.nn.Linear(hidden, 512, bias=False).bfloat16()
model=SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(
    norm=torch.nn.RMSNorm(hidden, elementwise_affine=False))), lm_head=projection)
with torch.no_grad():
    for layer in visits:
        for count in range(5):
            h=torch.randn(hidden,dtype=torch.bfloat16)
            b=torch.randn(count,hidden,dtype=torch.bfloat16)
            before=h.clone(),b.clone()
            ids=fn(model,h,b,layer)
            assert ids.dtype==torch.int64 and ids.shape==(10,)
            assert ids.unique().numel()==10 and ids.min()>=0 and ids.max()<512
            assert torch.equal(h,before[0]) and torch.equal(b,before[1])
            if count<2:
                assert torch.equal(direction(h,b),h)
            if count:
                b[0].fill_(123)
                assert torch.equal(ids,fn(model,h,b,layer))
            assert torch.isfinite(direction(h*0,b*0)).all()
            assert torch.equal(direction(h,torch.stack((h,-h))),h)
print('50 visit/block-count combinations passed, including zero and opposing states')
