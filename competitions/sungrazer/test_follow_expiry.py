import sys, types, unittest, tempfile, importlib.util
from pathlib import Path
from datetime import datetime, timedelta
from unittest.mock import Mock, patch
import numpy as np
forward=types.ModuleType('forward')
forward.time=lambda p: datetime.strptime(p.name[:13],'%Y%m%d_%H%M')
triage=types.ModuleType('triage')
triage.response=Mock(return_value=np.ones(10))
triage.timing=lambda values: {'review':True}
class Expiry(unittest.TestCase):
 def setUp(self):
  self.patcher=patch.dict(sys.modules, {'forward':forward, 'triage':triage})
  self.patcher.start(); self.addCleanup(self.patcher.stop)
  spec=importlib.util.spec_from_file_location('follow_expiry_subject', Path(__file__).with_name('follow.py'))
  self.follow=importlib.util.module_from_spec(spec); spec.loader.exec_module(self.follow)
 def test_after_six_hours_cannot_extend_candidate(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d); (root/'c2').mkdir()
   end=datetime(2026,12,17,0,0)
   for minute in range(40,401,40):
    (root/'c2'/((end+timedelta(minutes=minute)).strftime('%Y%m%d_%H%M')+'_c2_1024.jpg')).touch()
   data={'camera':'c2','times':[(end-timedelta(minutes=20*(7-i))).isoformat() for i in range(8)],'tracks':[[[100+i,200-i] for i in range(8)]]}
   triage.response.reset_mock()
   self.assertEqual(self.follow.follow(root,data,0),{'status':'expired','available':9})
   triage.response.assert_not_called()
 def test_unobserved_future_is_waiting_not_expired(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d); (root/'c2').mkdir()
   end=datetime(2026,12,17)
   data={'camera':'c2','times':[end.isoformat()],'tracks':[]}
   self.assertEqual(self.follow.follow(root,data,0),{'status':'waiting','available':0})
 def test_boundary_is_included(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d); (root/'c2').mkdir()
   end=datetime(2026,12,17)
   for minute in range(36,361,36):
    (root/'c2'/((end+timedelta(minutes=minute)).strftime('%Y%m%d_%H%M')+'_c2_1024.jpg')).touch()
   data={'camera':'c2','times':[(end-timedelta(minutes=20*(7-i))).isoformat() for i in range(8)],'tracks':[[[100+i,200-i] for i in range(8)]]}
   self.assertEqual(self.follow.follow(root,data,0)['status'],'tested')
if __name__=='__main__': unittest.main()
