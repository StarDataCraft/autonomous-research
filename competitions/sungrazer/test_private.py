import unittest
from unittest.mock import patch
from notify_private import eligible, send
from continuity import recover


class Alerts(unittest.TestCase):
    def test_gate(self):
        r = {'status':'ok','age_min':22,'12':{'windows':3,'flags':1}}
        self.assertTrue(eligible(r))
        for change in [{'status':'partial'}, {'age_min':181},
                       {'12':{'windows':2,'flags':1}},
                       {'12':{'windows':3,'flags':0},'secondary_only':9}]:
            self.assertFalse(eligible(r | change))

    @patch('notify_private.http.client.HTTPSConnection')
    def test_private(self, client):
        env = dict(TELEGRAM_BOT_TOKEN='123:'+'a'*32,TELEGRAM_CHAT_ID='10',GITHUB_RUN_ID='123')
        self.assertEqual(send({}), 'unconfigured')
        self.assertEqual(send(env | {'TELEGRAM_CHAT_ID':'-10'}), 'invalid')
        client.assert_not_called()
        res = client.return_value.getresponse.return_value
        res.status = 200
        res.read.return_value = b'{"ok":true,"result":{"chat":{"type":"private","id":10}}}'
        self.assertEqual(send(env,True),'accepted')
        self.assertIn('Test only', client.return_value.request.call_args.args[2])
        res.status = 302
        self.assertEqual(send(env),'rejected')

    def test_secondary(self):
        a = dict(hits=2,rank=4,count=334)
        b = dict(hits=3,rank=2,count=334)
        c = dict(hits=5,rank=1,count=334)
        self.assertTrue(recover(a,b,c,[1,0,1]))
        self.assertFalse(recover(a,b,c,[1,0,0]))
        self.assertFalse(recover(a,b,c|{'rank':2},[1,1,1]))
        self.assertFalse(recover(None,b,c,[1,1,1]))

class Shadow(unittest.TestCase):
    def test_shadow_isolation(self):
        import sentinel as s
        from datetime import datetime, timezone, timedelta
        now = datetime.now(timezone.utc)
        files = [(now-timedelta(minutes=12*i)).strftime('%Y%m%d_%H%M_c3_1024.jpg')
                 for i in reversed(range(14))]
        with patch.object(s,'latest',return_value=files), \
             patch.object(s,'cache',return_value=files), \
             patch.object(s,'screen',return_value=1), \
             patch.object(s,'candidates',side_effect=ValueError):
            row = s.poll()
            self.assertIsNone(row['longer_flags'])
            self.assertTrue(eligible(row))
