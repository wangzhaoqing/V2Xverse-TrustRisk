import unittest,json
from pathlib import Path
from protocol import release_allowed,occupying,classify
from geometry_build import crossing_case,angle
class Tests(unittest.TestCase):
 def test_release(self):
  for cid in ['R1B','R2A','R3A','R3B']:self.assertFalse(release_allowed(cid,100))
  for cid in ['R1A','R2B']:
   self.assertFalse(release_allowed(cid,None));self.assertFalse(release_allowed(cid,7.99));self.assertTrue(release_allowed(cid,8.))
 def test_occupancy(self):
  e=dict(x=0,y=0,z=1,ex=2,ey=1,ez=1,yaw=0);route=[dict(x=10,y=0,yaw=0)]
  self.assertTrue(occupying(dict(e,x=10),route,e));self.assertFalse(occupying(dict(e,x=10,y=4),route,e))
 def rows(self,occupied,speed):
  return [dict(frame=i,elapsed=i*.05,ego=dict(speed=speed),ego_s=i*.05*speed,occupied=occupied,overlap=False,ego_driving=[True]*5,target=dict(x=0,y=0),terminal='RUNNING') for i in range(30)]
 def test_hold_no_delay(self):
  r=classify('R1B',self.rows(True,0),[],None);self.assertIsNone(r['recovery_delay_s']);self.assertFalse(r['recovery_right_censored']);self.assertFalse(r['prediction_dropout_applied'])
 def test_censored(self):
  r=classify('R1A',self.rows(False,0),[],None);self.assertTrue(r['recovery_right_censored']);self.assertIsNone(r['recovery_delay_s'])
 def test_resume(self):
  r=classify('R1A',self.rows(False,1),[],None);self.assertEqual(r['recovery_delay_s'],0.)
 def test_collision_retained(self):
  r=classify('R1A',self.rows(False,1),[dict(frame=999)],None);self.assertEqual(r['collision_events'][0]['frame'],999)
 def test_not_clear_on_brief_gap(self):
  rows=self.rows(True,1)
  for r in rows[:9]:r['occupied']=False
  self.assertIsNone(classify('R1A',rows,[],None)['clear_time'])
 def test_sources_support_occupancy(self):
  for kind,name in [('R1','GHO_B'),('R2','RTV_B')]:
   c=crossing_case(json.loads((Path(__file__).parent/'cases'/(name+'.json')).read_text()),kind)
   self.assertGreater(c['conflict_s'],20);self.assertGreater(len(c['target_path']),4)
 def test_yaw_wrap(self):self.assertEqual(angle(359,1),2)
if __name__=='__main__':unittest.main()
