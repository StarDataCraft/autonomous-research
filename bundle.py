"""Build a deterministic, standalone ZIP of both browser tools."""
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from hashlib import sha256

files = {
    'SplitCheck.html': 'splitcheck/index.html',
    'Foldwise.html': 'blend/index.html',
    'split-input.csv': 'splitcheck/example.csv',
    'blend-input.csv': 'blend/study/yacht.csv',
    'README.txt': 'downloads/README.txt'
}
dest=Path('downloads/validation-tools.zip')
with ZipFile(dest, 'w') as archive:
    for name, source in files.items():
        info=ZipInfo(name,(2026,12,16,0,0,0))
        info.external_attr=0o100644 << 16
        archive.writestr(info, Path(source).read_bytes(),compress_type=ZIP_DEFLATED)
with ZipFile(dest) as archive:
    if archive.testzip() is not None:
        raise ValueError('CRC failure')
    for name, source in files.items():
        if archive.read(name)!=Path(source).read_bytes():
            raise ValueError(name)
print(sha256(dest.read_bytes()).hexdigest(), dest.as_posix())
