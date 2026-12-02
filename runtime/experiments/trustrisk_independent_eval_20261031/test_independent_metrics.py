import copy
import unittest
from independent_metrics import evaluate, calibration_label, reference_release_overlap, Route, mapped_stop_objects, risk_event


def fixture(move=True, family='GHO'):
    ego = dict(x=0., y=0., z=.8, yaw=0., ex=2., ey=1., ez=.8, speed=0., vx=0., vy=0.)
    case = dict(family=family, ego_path=[dict(x=float(x), y=0., yaw=0.) for x in range(101)],
        target_path=[dict(x=10., y=-5.+i*.5, yaw=90.) for i in range(21)], conflict_target_s=5.)
    scene = []; road = []
    for i in range(91):
        t=i*.05; advancing=move and t>=3.; s=max(0., t-3.) if move else 0.
        target=dict(x=10., y=0. if t<2. else 5., z=.8, yaw=90., ex=.3, ey=.3, ez=.8, speed=0., vx=0., vy=0.)
        scene.append(dict(frame=i+1, t=t, active=True, staging=False, ego=dict(ego, x=s, speed=1. if advancing else 0.), target=target,
            ego_s=s, target_s=5. if t<2. else 10., sampled_obb_overlap=False))
        road.append(dict(frame=i+1, all_sampled_points_driving=True, center=dict(junction=False)))
    qualification=dict(physical_accepted=True, corridor_accepted=True, declared_priority_rule=dict(ego_duty='yield'), signal_policy='UNCHANGED')
    return case, scene, road, qualification


class IndependentEvaluationTests(unittest.TestCase):
    def test_clear_stop_and_real_recovery(self):
        c,s,r,q=fixture(); v=evaluate(c,s,r,q,[],dict(collision=False))
        self.assertAlmostEqual(v['conditional_clear_route_stopping_s'],1.)
        self.assertEqual(len(v['recovery_episodes']),1)
        self.assertAlmostEqual(v['recovery_episodes'][0]['delay_s'],1.)
        self.assertFalse(v['recovery_episodes'][0]['right_censored'])

    def test_censored_not_zero(self):
        c,s,r,q=fixture(False); v=evaluate(c,s,r,q,[],dict(collision=False))
        self.assertTrue(v['recovery_episodes'][0]['right_censored'])
        self.assertIsNone(v['recovery_episodes'][0]['delay_s'])

    def test_stop_begins_after_clear_is_retained_separately(self):
        c,s,r,q=fixture(False)
        for row in s:
            if row['t']<3.:row['ego']['speed']=1.
        v=evaluate(c,s,r,q,[],dict(collision=False))
        self.assertEqual(v['recovery_episodes'],[])
        self.assertEqual(len(v['free_interval_stop_episodes']),1)
        self.assertTrue(v['free_interval_stop_episodes'][0]['late_stop_after_clear'])
        self.assertTrue(v['free_interval_stop_episodes'][0]['right_censored'])

    def test_unreviewed_stop_vicinity_unknown(self):
        c,s,r,q=fixture(False); v=evaluate(c,s,r,q,[dict(x=0.,y=0.,width=2.,id='stop')],dict(collision=False))
        self.assertIsNone(v['conditional_clear_route_stopping_s'])
        self.assertEqual(v['coverage'],0.)

    def test_postcontact_not_free(self):
        c,s,r,q=fixture(False); s[25]['_native_contact']=True
        v=evaluate(c,s,r,q,[],dict(collision=True))
        self.assertIsNone(v['conditional_clear_route_stopping_s'])
        self.assertTrue(any(i['reason']=='CONTACT_OR_POSTCONTACT' for i in v['intervals']))

    def test_terminal_goal_stop_not_needless_stop_or_failed_recovery(self):
        c,s,r,q=fixture(False)
        for row in s:
            if row['t']>=2.:row['ego']['x']=98.;row['ego_s']=98.
        v=evaluate(c,s,r,q,[],dict(collision=False))
        self.assertIsNone(v['conditional_clear_route_stopping_s'])
        self.assertEqual(v['free_interval_stop_episodes'],[])
        self.assertTrue(any(i['reason']=='DECLARED_GOAL_OR_REFERENCE_ACTION_END' for i in v['intervals']))

    def test_future_reentry_not_cleared(self):
        c,s,r,q=fixture(False); c['target_path'].append(dict(x=10.,y=0.,yaw=-90.))
        v=evaluate(c,s,r,q,[],dict(collision=False))
        self.assertIsNone(v['conditional_clear_route_stopping_s'])

    def test_initial_free_is_not_recovery(self):
        c,s,r,q=fixture(False)
        for row in s: row['target']['y']=5.;row['target_s']=10.
        v=evaluate(c,s,r,q,[],dict(collision=False))
        self.assertEqual(v['recovery_episodes'],[])
        # Pre-entry freedom is deliberately not independently certified.
        self.assertIsNone(v['conditional_clear_route_stopping_s'])

    def test_cut_following_is_not_static_full_route_blockage(self):
        c,s,r,q=fixture(False,'CUT')
        c['target_path']=[dict(x=float(x),y=0.,yaw=0.) for x in range(5,101)]
        c['conflict_target_s']=0.
        for row in s: row['target'].update(x=15.,y=0.,yaw=0.);row['target_s']=10.
        v=evaluate(c,s,r,q,[],dict(collision=False))
        self.assertGreater(v['free_s'],4.)
        self.assertEqual(v['recovery_episodes'],[])

    def test_far_occupied_path_not_dangerous_immediate_release(self):
        c,s,r,q=fixture(); row=copy.deepcopy(s[0]);row['ego']['speed']=.8
        self.assertFalse(reference_release_overlap(Route(c['ego_path'],row['ego']),row))
        row['target']['x']=2.2
        self.assertTrue(reference_release_overlap(Route(c['ego_path'],row['ego']),row))

    def test_labels_use_physical_evidence_not_risk_stratum(self):
        self.assertEqual(calibration_label(dict(risk_label='LOW')),'UNKNOWN')
        self.assertEqual(calibration_label(dict(original=dict(physical_class='NONCONTACT_CONTROL'))),'REFERENCE_NEGATIVE')

    def test_disabled_risk_monitor_not_counted_as_miss(self):
        self.assertEqual(risk_event([],[],[],{},'REFERENCE_POSITIVE','M0')['status'],'DISABLED_METHOD_NOT_A_RISK_MONITOR')

    def test_stop_coordinate_reflects_carla_y(self):
        xml='<OpenDRIVE><road id="1"><planView><geometry s="0" x="1" y="2" hdg="0" length="10"><line/></geometry></planView><objects><object name="Stencil_STOP" id="x" s="3" t="4" width="2"/></objects></road></OpenDRIVE>'
        out=mapped_stop_objects(xml)
        self.assertEqual((out[0]['x'],out[0]['y']),(4.,-6.))


if __name__=='__main__': unittest.main()
