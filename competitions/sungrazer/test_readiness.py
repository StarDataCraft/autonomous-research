from datetime import datetime, timedelta, timezone
import unittest
from readiness import readiness


class Coverage(unittest.TestCase):
    def test_recovery(self):
        now = datetime.now(timezone.utc)
        for count,mode in [(1,'waiting'),(7,'waiting'),(8,'preview'),(11,'preview'),(12,'scan'),(14,'scan')]:
            times = [now-timedelta(minutes=12*i) for i in reversed(range(count))]
            times.insert(0,times[0]-timedelta(minutes=192))
            files = [t.strftime('%Y%m%d_%H%M_c3_1024.jpg') for t in times]
            report = readiness(files,now)
            self.assertEqual((report['mode'],report['continuous'],report['gap_min']),(mode,count,192))
            self.assertEqual(readiness(files,now+timedelta(hours=4))['mode'],'stale')
