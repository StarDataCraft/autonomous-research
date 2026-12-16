"""Create a deterministic release from a freshly built, checked entry."""
import hashlib
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parent


def build(entry, license_file):
    files = {
        'entry/lexical_lens.py':entry / 'lexical_lens.py',
        'entry/submission.yaml':entry / 'submission.yaml',
        'demo.py':ROOT / 'demo.py',
        'README.md':ROOT / 'KIT.md',
        'Apache-2.0.txt':license_file,
        'results/lexical.json':ROOT / 'lexical.json',
        'results/lexical-checks.txt':ROOT / 'lexical-checks.txt',
    }
    assert hashlib.sha256(files['entry/lexical_lens.py'].read_bytes()).hexdigest() == (
        ROOT / 'lexical-checks.txt').read_text().split()[-1]
    assert 'Apache License' in license_file.read_text()
    name = ROOT / 'lexical-lens.zip'
    with zipfile.ZipFile(name, 'w') as archive:
        for dest, src in sorted(files.items()):
            info = zipfile.ZipInfo(dest, (2026, 12, 16, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            archive.writestr(info, src.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(name) as archive:
        assert archive.testzip() is None
        assert all(archive.read(k) == v.read_bytes() for k,v in files.items())
    (ROOT / 'lexical-lens.sha256').write_text(hashlib.sha256(name.read_bytes()).hexdigest()+'  '+name.name+'\n')


if __name__ == '__main__':
    build(Path(sys.argv[1]), Path(sys.argv[2]))
