"""Cross-check reported metrics, row independence and artifacts against local inputs."""
import json
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile
from tempfile import TemporaryDirectory

from fetch_round3 import reserve
from uncertainty import summarize

HERE = Path(__file__).resolve().parent


def check(root):
    choice = reserve(root)
    assert json.dumps(choice, sort_keys=True) == (root / 'lexical/rows.json').read_text()
    hashes = set()
    for k in range(10):
        hashes.add(sha256((root / str(k) / 'raw').read_bytes()).digest())
    for name in ['val','test','reference','fresh','lexical']:
        folder = root / name
        plan = folder / ('transfer.json' if name in ['val','test'] else 'rows.json')
        h = sha256(plan.read_bytes())
        for k in range(len(json.loads(plan.read_text()))):
            digest = sha256((folder / f'{k}.bin').read_bytes()).digest()
            assert digest not in hashes
            hashes.add(digest)
            h.update(digest)
        for result in ['development','fresh','lexical','sensitivity']:
            data = json.loads((HERE / f'{result}.json').read_text())
            if name == data['split']:
                assert h.hexdigest() == data['rows_sha256']
            if name == 'reference' and 'reference_sha256' in data:
                assert h.hexdigest() == data['reference_sha256']
    assert len(hashes) == 1241
    print('1,241 distinct exact inputs, IDs and raw activation SHA-256 values across six partitions')
    for result in ['development','fresh','lexical','sensitivity']:
        data = json.loads((HERE / f'{result}.json').read_text())
        for method, c in data['counts'].items():
            assert sum(n/d for n,d in c.values())/len(c) == data['macro'][method]
        if result == 'development':
            assert max(list(data['macro'])[1:],key=data['macro'].get) == data['selected']
            continue
        expected = data.get('uncertainty') or json.loads((HERE/'uncertainty.json').read_text())
        assert expected == summarize(data)
        print(result, 'reproduced family means and 10,000 paired resamples')
    archive = HERE / 'lexical-lens.zip'
    assert sha256(archive.read_bytes()).hexdigest() == (HERE/'lexical-lens.sha256').read_text().split()[0]
    with TemporaryDirectory() as tmp, ZipFile(archive) as z:
        assert z.testzip() is None
        assert z.read('results/lexical.json') == (HERE/'lexical.json').read_bytes()
        assert sha256(z.read('entry/lexical_lens.py')).hexdigest() == (
            HERE/'lexical-checks.txt').read_text().split()[-1]
        z.extractall(tmp)
        for ids, expected in [([],0),(['0','3040','4311'],0),(['-1'],2),(['200058'],2)]:
            r = subprocess.run([sys.executable,'-IBS','demo.py',*ids], cwd=tmp,
                               capture_output=True, text=True)
            assert r.returncode == expected
            if ids and expected == 0:
                assert 'Selected IDs 3040\n' in r.stdout
    print('ZIP checksum, extracted module, metrics and 4 isolated CLI checks passed')


if __name__ == '__main__':
    check(Path(sys.argv[1]))
