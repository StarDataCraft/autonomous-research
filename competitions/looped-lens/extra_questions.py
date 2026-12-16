"""Create original local smoke questions without reading any competition answers."""
import json
from pathlib import Path
import sys
from tokenizers import Tokenizer

QUESTIONS = [
    ("offset", "plain", "What day comes two days after Wednesday?"),
    ("naming", "plain", "The instrument with keys, strings and pedals is the"),
    ("inverse", "chat", "I doubled a number and added 3 to get 19. What number did I start with?"),
    ("kana", "chat", "一週間のうち、月曜日の二日前は何曜日ですか。"),
    ("diacritics", "plain", "La capitale du Pérou est"),
    ("long", "chat", "The sequence begins with 2. " + "Add one to the current value. "*24 +
     "What is the last value? Answer with a single number."),
]


def build(cache, output):
    tok=Tokenizer.from_file(str(cache/'tokenizer.json'))
    output.mkdir(parents=True,exist_ok=True)
    with (output/'questions.jsonl').open('w') as f:
        for qid,kind,prompt in QUESTIONS:
            text=prompt if kind=='plain' else (
                '<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>'
                '<|message_user|><|content_text|>'+prompt+'<|end_message|><|message_model|>')
            ids=tok.encode(text,add_special_tokens=False).ids
            token=tok.decode([ids[-1]],skip_special_tokens=False) or tok.id_to_token(ids[-1])
            assert token and '\ufffd' not in token
            record=dict(id=qid,model_input=text,read_position=len(ids)-1,read_token=token)
            f.write(json.dumps(record,ensure_ascii=False)+'\n')
    print(len(QUESTIONS),'questions prepared. No model inference performed.')


if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]))
