import unittest,json,hashlib
from pathlib import Path
from motion import lengths,sample
from reference_follower import speed_for_bend,ReferenceFollower
P=Path(__file__).parent
class ReferenceTests(unittest.TestCase):
 def test_real_turn_slows_before_bad_frames(self):
  c=json.loads((P/'cases/R2B.json').read_text());path=c['ego_path'];arc=lengths(path)
  self.assertEqual(speed_for_bend(path,arc,43.),2.)
  self.assertEqual(speed_for_bend(path,arc,47.),2.)
 def test_real_bypass_has_bend_cap(self):
  c=json.loads((P/'cases/R3A.json').read_text());path=c['ego_path'];arc=lengths(path)
  self.assertTrue(any(speed_for_bend(path,arc,s)==2. for s in range(15,30)))
 def test_straight_and_stop_authority(self):
  path=[dict(x=i,y=0,z=0,yaw=0) for i in range(50)]
  self.assertEqual(speed_for_bend(path,lengths(path),10.),4.)
  state=dict(x=10,y=0,z=0,yaw=0,speed=2.)
  command,_,_,_=ReferenceFollower(path).command(state,4.,True)
  self.assertEqual(command['throttle'],0);self.assertGreater(command['brake'],0)
 def test_frozen_geometry(self):
  ids=json.loads((P/'PROVENANCE.json').read_text())['frozen_case_sha256']
  for cid,h in ids.items():self.assertEqual(hashlib.sha256((P/'cases'/(cid+'.json')).read_bytes()).hexdigest(),h)
if __name__=='__main__':unittest.main()
