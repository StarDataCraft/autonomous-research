"""Make and test a self-contained, data-minimized inference kit."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import hashlib
import subprocess
import sys

root = Path(__file__).resolve().parent
files = ['README.md','report.html','probes.safetensors','decode.py','score_bank.py',
         'test_kit.py','verify_pairs.py','controls/pairs.csv','controls/questions.jsonl',
         'results.json','selection.json','partition.json','activation_audit.json',
         'checks.txt','browser_checks.txt','PLAN.md']
archive = root/'loop-probe.zip'
with ZipFile(archive,'w') as z:
    for name in sorted(files):
        item = ZipInfo(name,(2026,12,16,0,0,0))
        item.external_attr = 0o100644 << 16
        z.writestr(item,(root/name).read_bytes(),compress_type=ZIP_DEFLATED)
with TemporaryDirectory() as folder, ZipFile(archive) as z:
    assert z.testzip() is None and sorted(z.namelist())==sorted(files)
    z.extractall(folder)
    for name in files:
        assert (Path(folder)/name).read_bytes()==(root/name).read_bytes()
    for cmd in ['verify_pairs.py','test_kit.py']:
        subprocess.run([sys.executable,'-B',cmd],cwd=folder,check=True)
with (root/'SHA256SUMS').open('w') as f:
    for path in [archive, root/'probes.safetensors',root/'report.html',root/'controls/pairs.csv',
                 root/'controls/questions.jsonl']:
        print(hashlib.sha256(path.read_bytes()).hexdigest(),path.relative_to(root),sep='  ',file=f)
