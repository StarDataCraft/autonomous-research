"""Exercise the official input validator offline using the pinned tokenizer JSON."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer
from extra_questions import build, QUESTIONS


class LocalTokenizer:
    def __init__(self, cache):
        self.tok = Tokenizer.from_file(str(cache / 'tokenizer.json'))

    def __call__(self, prompt, add_special_tokens):
        return {'input_ids': self.tok.encode(prompt, add_special_tokens=add_special_tokens).ids}

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)

    def convert_ids_to_tokens(self, idx):
        return self.tok.id_to_token(idx)


def check(cache, upstream):
    sys.path.insert(0, str(upstream))
    from runner.lens import load
    tok = LocalTokenizer(cache)
    with TemporaryDirectory() as folder:
        build(cache, Path(folder))
        os.environ['DATASET_PATH'] = folder
        rows = load(tok)
        assert len(rows) == len(QUESTIONS)
        assert {q['id'] for q in rows} == {q[0] for q in QUESTIONS}
        for q in rows:
            assert q['read_position'] == len(tok(q['model_input'], False)['input_ids']) - 1
        print('Official loader accepted all six inputs with the local tokenizer adapter.')
        path = Path(folder) / 'questions.jsonl'
        import json
        path.write_text(json.dumps(dict(rows[0], read_token='wrong token')) + '\n')
        try:
            load(tok)
        except ValueError as error:
            assert 'wrong token' in str(error)
            print('Negative control passed. The mismatched read token was rejected.')
        else:
            raise AssertionError('The negative control was accepted.')


if __name__ == '__main__':
    check(*[Path(arg).resolve() for arg in sys.argv[1:]])
