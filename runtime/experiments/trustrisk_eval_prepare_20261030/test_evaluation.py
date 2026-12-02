import copy,unittest
from metric_extras import legal_metrics,release_proxy,event_observation
from decision_timing import observe_step,summarize
from run_review import aggregate,validate_delay_state

def scene_fixture():
    s=[]
    for i in range(81):
        speed=0. if i<40 else 1.;ego=dict(x=0. if i<40 else (i-40)*.05,y=0.,z=1.,yaw=0.,ex=1.,ey=.5,ez=.5,speed=speed,vx=speed,vy=0.)
        target=dict(x=20.,y=20.,z=1.,yaw=0.,ex=.3,ey=.3,ez=1.,vx=0.,vy=0.,type_id='walker.pedestrian.0001')
        s.append(dict(frame=i,t=i*.05,ego_s=ego['x'],ego=ego,target=target,active=True,staging=False,sampled_obb_overlap=False))
    return s,[dict(frame=i,all_sampled_points_driving=True) for i in range(81)]
def witness():return dict(approved=True,derived_from_controller=False,reviewer='independent evaluator',independent_source='synthetic test geometry',scene_sha256='s',road_sha256='r',case_sha256='c',intervals=[dict(start_frame=0,end_frame=19,state='BLOCKED',evidence='test'),dict(start_frame=20,end_frame=80,state='FREE',evidence='test')])
HASHES=dict(scene_sha256='s',road_sha256='r',case_sha256='c')

class EvaluationTests(unittest.TestCase):
    def test_legal_unknown_without_witness_not_zero(self):
        s,r=scene_fixture();v=legal_metrics(s,r,None,HASHES);self.assertIsNone(v['needless_stopping_s']);self.assertIsNone(v['dangerous_release_events'])
    def test_legal_delay_stopping_and_right_censor(self):
        s,r=scene_fixture();v=legal_metrics(s,r,witness(),HASHES);self.assertAlmostEqual(v['recovery_delay_s'],1.);self.assertAlmostEqual(v['needless_stopping_s'],1.);self.assertFalse(v['right_censored'])
        for row in s:row['ego']['speed']=0.;row['ego_s']=0.
        v=legal_metrics(s,r,witness(),HASHES);self.assertTrue(v['right_censored']);self.assertIsNone(v['recovery_delay_s'])
    def test_witness_different_input_or_controller_or_overlap_rejected(self):
        s,r=scene_fixture()
        for change in [dict(scene_sha256='changed'),dict(derived_from_controller=True)]:
            w=dict(witness(),**change)
            with self.assertRaises(ValueError):legal_metrics(s,r,w,HASHES)
        w=witness();w['intervals'][1]['start_frame']=19
        with self.assertRaises(ValueError):legal_metrics(s,r,w,HASHES)
        r[30]['all_sampled_points_driving']=False
        with self.assertRaises(ValueError):legal_metrics(s,r,witness(),HASHES)
    def test_initial_free_progress_not_relabeled_recovery_after_obstruction(self):
        s,r=scene_fixture();w=witness();w['intervals']=[dict(start_frame=0,end_frame=80,state='FREE',evidence='test')]
        v=legal_metrics(s,r,w,HASHES);self.assertIsNone(v['recovery_delay_s']);self.assertAlmostEqual(v['availability_to_progress_s'],2.)
    def test_release_unknown_separate_and_cv_proxy_not_strict(self):
        s,r=scene_fixture();w=witness();w['intervals'][1]['end_frame']=35
        v=legal_metrics(s,r,w,HASHES);self.assertEqual(v['release_unknown_events'],1);self.assertEqual(v['release_events'],0)
        p=release_proxy(s);self.assertEqual(p['release_events'],1);self.assertEqual(p['proxy_overlap_events'],0)
    def test_spatial_association_ambiguity_excluded(self):
        s,r=scene_fixture();row=s[30];t=row['target'];poly=[[t['x']-.3,t['y']-.3],[t['x']+.3,t['y']-.3],[t['x']+.3,t['y']+.3],[t['x']-.3,t['y']+.3]]
        p=dict(context=dict(frame=30),tracker_state={'1':dict(track_id=1,label=1,world_polygon=poly)})
        v=event_observation(s,[p],[],[]);self.assertEqual(v['associated_samples'],1);self.assertIsNone(v['fixed_false_alarm_hazard_recall'])
        p['tracker_state']['2']=dict(track_id=2,label=1,world_polygon=poly)
        v=event_observation(s,[p],[],[]);self.assertEqual(v['associated_samples'],0);self.assertEqual(v['ambiguous_samples'],1)
    def test_timing_preserves_identity_exception_and_does_not_suppress_error(self):
        result=object();output=[];times=iter([0.,.025]);f=observe_step(lambda x:result,output.append,lambda:dict(frame=1),budget_ms=20,clock=lambda:next(times))
        self.assertIs(f(4),result);self.assertEqual(output[0]['wall_ms'],25.);self.assertTrue(output[0]['deadline_missed'])
        error=RuntimeError('original')
        def fail():raise error
        times=iter([0.,.001]);g=observe_step(fail,output.append,lambda:{},clock=lambda:next(times))
        with self.assertRaises(RuntimeError) as cm:g()
        self.assertIs(cm.exception,error);self.assertEqual(output[-1]['status'],'RAISED')
        def bad_sink(v):raise OSError('sink')
        h=observe_step(lambda:result,bad_sink,lambda:{})
        self.assertIs(h(),result);self.assertEqual(len(h.observer_errors),1)
    def test_timing_mixed_scopes_rejected_and_unmeasured_null(self):
        self.assertIsNone(summarize([])['p95_ms'])
        def r(ms,b):return dict(version='TR_DECISION_TIMING_V1',status='RETURNED',wall_ms=ms,budget_ms=b,deadline_missed=ms>b,synchronization='HOST')
        self.assertAlmostEqual(summarize([r(10,20),r(30,20)])['p95_ms'],29.)
        with self.assertRaises(ValueError):summarize([r(10,20),r(30,40)])
    def test_compliance_does_not_overwrite_frozen_primary(self):
        ep=dict(collision=False,blocked=False,timed_out=False);cp=dict(safe_event_completed=True,total_stopped_s=1.,event_duration_s=2.);original=copy.deepcopy(cp)
        record=dict(cohort='MAIN',job=dict(family='RTV',condition='C0'),method='M2',endpoint=ep,completion=cp,native_infraction_screened_completed=False,
            other_native_infractions={'stop_infraction':1},vru_collision=False,native_scores=dict(score_composed=1.,score_route=100.,score_penalty=1.),
            release_proxy=dict(release_events=0,proxy_overlap_events=0),legal_metrics=dict(needless_stopping_s=None))
        t=aggregate([record])[0];self.assertEqual(t['original_safe_event_completed'],1);self.assertEqual(t['native_infraction_screened_completed'],0);self.assertEqual(cp,original)
    def test_delay_ingestion_rejects_running_or_replaced_frozen_cases(self):
        refs={};records={}
        for i in range(50):
            for m in ['M1','M2']:
                j=dict(candidate_id='C'+str(i),method=m,family='GHO',case_file='case'+str(i),case_sha256='hash'+str(i),risk_label='LOW',held_out_layout=False)
                refs[j['candidate_id']+'_'+m+'_C0']=dict(job=j)
                for c,d in [('D200',.2),('D600',.6)]:
                    key=j['candidate_id']+'_'+m+'_'+c;records[key]=dict(job=dict(j,job_id=key,condition=c,configured_delay_s=d))
        state=dict(records=records,unresolved={},attempts=[dict(key=k,sealed=True,returncode=0) for k in records]);summary=dict(planned=200,attempted=200,valid_completed=200,pending=0,error=None)
        validate_delay_state(summary,state,refs)
        with self.assertRaises(ValueError):validate_delay_state(dict(summary,valid_completed=199,pending=1),state,refs)
        altered=copy.deepcopy(state);altered['attempts'][0]['sealed']=False
        with self.assertRaises(ValueError):validate_delay_state(summary,altered,refs)
        altered=copy.deepcopy(state);next(iter(altered['records'].values()))['job']['case_sha256']='replacement'
        with self.assertRaises(ValueError):validate_delay_state(summary,altered,refs)
if __name__=='__main__':unittest.main()
