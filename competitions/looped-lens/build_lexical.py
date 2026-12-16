"""Build a stand-alone local candidate from the pinned Inkling tokenizer."""
import base64
from hashlib import sha256
from pathlib import Path
import struct
import sys
import zlib

from tokenizers import Tokenizer
from fetch_public import MODEL, fetch

HERE = Path(__file__).resolve().parent
DIGEST = '7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6'
VISITS = [12, 24, 34, 35, 36, 43, 44, 45, 46, 47]


def compile_table(tokenizer):
    groups, table = {}, []
    for i in range(200058):
        key = tokenizer.decode([i], skip_special_tokens=True).strip().casefold()
        if i >= 199998 or '\ufffd' in key or not any(c.isalnum() for c in key):
            table.append(-1)
        else:
            table.append(groups.setdefault(key, i))
    print('Vocabulary classes', len(groups), 'excluded tokens', table.count(-1))
    return struct.pack('<200058i', *table)


def build(cache, target):
    if target.exists() and any(target.iterdir()):
        raise ValueError('Use a new or empty destination directory.')
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / 'tokenizer.json'
    fetch(MODEL + path.name, path)
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError('Unexpected tokenizer revision or corrupted file')
    tok = Tokenizer.from_file(str(path))
    assert tok.get_vocab_size() == 200058
    raw = compile_table(tok)
    packed = base64.b64encode(zlib.compress(raw, level=9))
    # Pack only integer class identities. Runtime deserialization never executes code.
    source = (HERE / 'lexical_template.py').read_text()
    literal = '(\n' + ''.join('    ' + repr(packed[i:i+100]) + '\n' for i in range(0,len(packed),100)) + ')'
    source = source.replace("PACKED = b''", 'PACKED = ' + literal)
    assert len(source.encode()) < 700000
    target.mkdir(parents=True, exist_ok=True)
    (target / 'lexical_lens.py').write_text(source)
    (target / 'submission.yaml').write_text(f'lens: lexical_lens.readout\nlayers: {VISITS}\n')
    print('Vocabulary class table SHA256', sha256(raw).hexdigest())
    print('Generated module bytes', len(source.encode()))


if __name__ == '__main__':
    build(Path(sys.argv[1]), Path(sys.argv[2]))
