"""Build the portable kit, extract it and verify the CLI with external files only."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
import torch
from safetensors.torch import load_file,save_file
from lens import adapt

ROOT=Path(__file__).resolve().parent
out=ROOT/'loop-pass-lab.zip'
files=['QUICKSTART.md','report.html','decode.py','lens.py','selection.json','tuned.safetensors']
with ZipFile(out,'w') as archive:
    for name in files:
        archive.writestr(ZipInfo(name), (ROOT/name).read_bytes(),compress_type=ZIP_DEFLATED)
with TemporaryDirectory() as temp:
    folder=Path(temp)
    with ZipFile(out) as archive:
        assert archive.testzip() is None
        archive.extractall(folder)
    torch.manual_seed(7)
    h=torch.randn(2,2304).bfloat16()
    z=torch.randn_like(h)
    save_file(dict(h=h,z=z),str(folder/'input.safetensors'))
    weights=load_file(str(ROOT/'tuned.safetensors'))
    for v in [12,24,36]:
        name=f'{v}.safetensors'
        subprocess.run([sys.executable,'-B','decode.py','input.safetensors',name,'--visit',str(v)],
                       cwd=folder,check=True)
        actual=load_file(str(folder/name))['corrected']
        torch.testing.assert_close(actual,adapt(h,z,weights,v),atol=.01,rtol=.01)
    print('Portable archive passed extraction and independent CLI calls at all three visits.')
