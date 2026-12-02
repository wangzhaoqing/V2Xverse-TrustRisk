import unittest
from efficiency import evaluate,aggregate
def fixture():
    scene=[dict(frame=i,t=i*.05,ego_s=0. if i<40 else (i-40)*.05,ego=dict(speed=0. if i<40 else 1.),staging=False,sampled_obb_overlap=False) for i in range(81)]
    road=[dict(frame=i,all_sampled_points_driving=True) for i in range(81)]
    ep=dict(collision=False,blocked=False,route_completed=True);cp=dict(safe_event_completed=True,total_stopped_s=2.,event_duration_s=4.,clearance_time=1.)
    return scene,road,ep,cp
class EfficiencyTests(unittest.TestCase):
    def test_delayed_resume_measured_as_proxy_not_strict_legal_clear(self):
        v=evaluate(*fixture(),'GHO');self.assertTrue(v['recovery_eligible']);self.assertAlmostEqual(v['release_to_progress_s'],1.);self.assertFalse(v['right_censored']);self.assertFalse(v['strict_legal_t_clear_established']);self.assertIsNone(v['needless_stopping_s'])
    def test_no_resume_is_censored_and_counted_not_zero(self):
        s,r,e,c=fixture()
        for x in s:x['ego']['speed']=0.;x['ego_s']=0.
        v=evaluate(s,r,e,c,'GHO');self.assertTrue(v['right_censored']);self.assertIsNone(v['release_to_progress_s'])
        table=aggregate([dict(job=dict(family='GHO',condition='C0'),method='M2',metrics=v)])
        self.assertEqual(table[0]['proxy_nonresumed_fraction'],1.);self.assertIsNone(table[0]['median_proxy_delay_observed_only_s'])
    def test_continuous_motion_and_following_not_falsely_zero_recovery(self):
        s,r,e,c=fixture()
        for i,x in enumerate(s):x['ego']['speed']=1.;x['ego_s']=i*.05
        v=evaluate(s,r,e,c,'ULT');self.assertFalse(v['recovery_eligible']);self.assertIsNone(v['release_to_progress_s'])
        self.assertEqual(evaluate(s,r,e,c,'CUT')['proxy_status'],'CUT_FOLLOWING_TASK_SEPARATE')
    def test_missing_road_or_gaps_or_contact_not_recovery_success(self):
        s,r,e,c=fixture();self.assertEqual(evaluate(s,r[:-1],e,c,'RTV')['proxy_status'],'ROAD_EVIDENCE_MISSING')
        self.assertEqual(evaluate(s[:30]+s[31:],r,e,c,'RTV')['proxy_status'],'TIME_OR_FRAME_GAP')
        e['collision']=True;self.assertEqual(evaluate(s,r,e,c,'RTV')['proxy_status'],'CONTACT_OUTCOME_NOT_RECOVERY_SUCCESS')
if __name__=='__main__':unittest.main()
