"""Standard library only. No coordinates, no redirects, no diagnostic bodies."""
import http.client
import json
import os
import re
import sys
from pathlib import Path


def eligible(row):
    review = row.get('12', {})
    return (row.get('status') == 'ok' and 0 <= row.get('age_min',999) <= 180
            and review.get('windows') == 3 and review.get('flags',0) > 0)


def send(env, test=False):
    token, chat = env.get('TELEGRAM_BOT_TOKEN',''), env.get('TELEGRAM_CHAT_ID','')
    if not token and not chat:
        return 'unconfigured'
    if not (re.fullmatch(r'[1-9][0-9]*:[A-Za-z0-9_-]{20,}',token)
            and re.fullmatch(r'[1-9][0-9]{0,15}',chat)):
        return 'invalid'
    run = env['GITHUB_RUN_ID']
    if not run.isdecimal():
        return 'invalid'
    title = ('测试消息 · Test only' if test else
             'SOHO C3 十二帧候选需人工复核，尚未确认。Manual review needed.')
    url = 'https://github.com/StarDataCraft/autonomous-research/actions/runs/'+run
    body = json.dumps(dict(chat_id=int(chat),text=title+'\n'+url,
                           link_preview_options={'is_disabled': True}))
    conn = http.client.HTTPSConnection('api.telegram.org',timeout=10)
    try:
        conn.request('POST','/bot'+token+'/sendMessage',body,{'Content-Type':'application/json'})
        response = conn.getresponse()
        if response.status != 200:
            return 'rejected'
        payload = json.loads(response.read())
        dest = payload['result']['chat']
        return 'accepted' if (payload['ok'] and dest['type']=='private'
                              and str(dest['id'])==chat) else 'rejected'
    finally:
        conn.close()


if __name__ == '__main__':
    try:
        test = os.getenv('C3_TEST') == 'true'
        if not test and not eligible(json.loads(Path(sys.argv[1]).read_text())):
            print('No eligible alert')
            sys.exit(0)
        state = send(os.environ,test)
    except Exception:
        state = 'failed'
    print('Telegram',state)
    sys.exit(int(state != 'accepted'))
