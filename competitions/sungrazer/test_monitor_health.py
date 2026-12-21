import unittest
from datetime import datetime, timezone, timedelta
from monitor_health import assess, STEP, LEGACY


class MonitorHealth(unittest.TestCase):
    def test_manual_test_does_not_refresh_scan(self):
        now = datetime.now(timezone.utc)
        runs = [dict(id=1,status='completed',conclusion='success',event='workflow_dispatch')]
        step = dict(name=STEP,conclusion='skipped',completed_at=now.isoformat())

        def health():
            return assess(runs,lambda _: [dict(steps=[step])],now)['status']

        self.assertEqual(health(),'overdue')
        step['conclusion'] = 'success'
        self.assertEqual(health(),'healthy')
        step['name'] = LEGACY
        self.assertEqual(health(),'healthy')
        step['completed_at'] = (now-timedelta(minutes=46)).isoformat()
        self.assertEqual(health(),'overdue')
        runs[0]['status'] = 'queued'
        self.assertEqual(health(),'busy')
