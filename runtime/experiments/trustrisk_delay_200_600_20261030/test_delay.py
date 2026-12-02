import copy,importlib.util,os,tempfile,unittest
from pathlib import Path
from artifact_io import read,write,sha
from delay_core import jobs_and_references,coverage,bind_runtime,validate_resume,manifest
from delay_exec import audit
from delay_analysis import analyse
HERE=Path(__file__).resolve().parent

class DelayTests(unittest.TestCase):
    def setUp(self):
        self.matrix=read(HERE/'TEST_MATRIX.json')['jobs'];self.main=read(HERE/'TEST_REFERENCE_STATE.json')
        self.jobs,self.refs=jobs_and_references(self.matrix,self.main)

    def test_all50_both_methods_and_new_delays_without_outcome_selection(self):
        self.assertEqual(len(self.jobs),200);self.assertEqual(len(self.refs),200)
        self.assertEqual(len({j['candidate_id'] for j in self.jobs}),50)
        self.assertEqual({j['family'] for j in self.jobs},{'GHO','ULT','IVI','CUT','RTV'})
        for cid in {j['candidate_id'] for j in self.jobs}:
            self.assertEqual({(j['method'],j['condition'],j['configured_delay_s']) for j in self.jobs if j['candidate_id']==cid},{('M1','D200',.2),('M1','D600',.6),('M2','D200',.2),('M2','D600',.6)})
        self.assertTrue(all(j['condition_reference_feasible'] is None for j in self.jobs))
        self.assertTrue(any(v['endpoint']['blocked'] for v in self.refs.values()))
        self.assertEqual(self.refs,self.main['records'])

    def test_incomplete_main_reference_rejected_without_replacing_case(self):
        changed=copy.deepcopy(self.main);changed['records'].pop(next(iter(changed['records'])))
        with self.assertRaises(ValueError):jobs_and_references(self.matrix,changed)

    def test_real_frozen_queue_delays_source_and_copies_payload(self):
        p=HERE/'test_frozen_sources/rsu_delay.py';self.assertEqual(sha(p),read(HERE/'DELAY_RUNTIME_SPEC.json')['fixed_modules']['rsu_delay.py'])
        spec=importlib.util.spec_from_file_location('original_delay_queue_under_test',p);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        for delay in [.2,.6]:
            q=module.DelayQueue(delay);payload=[dict(value=7)];meta=[dict(source_time=0.,source_frame=100)]
            out,r=q.step(0.,payload,meta);self.assertEqual(out,[]);payload[0]['value']=99
            for n in range(1,int(round(delay/.05))):
                out,r=q.step(n*.05,[],[]);self.assertEqual(out,[])
            out,r=q.step(delay,[],[]);self.assertEqual(out,[dict(value=7)]);self.assertEqual(r['sensors'][0]['source_frame'],100)
            self.assertAlmostEqual(r['queue_age'],delay);self.assertAlmostEqual(r['sensors'][0]['aoi_s'],delay)
            out[0]['value']=-1;out,r=q.step(delay+.05,[],[]);self.assertEqual(out,[dict(value=7)])
            with self.assertRaises(ValueError):q.step(0.,[],[])

    def test_actual_backend_rejects_wrong_delay_or_recovery_switch_or_module(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td);(folder/'m1_baseline.py').write_text('fixed',encoding='utf8')
            write(folder/'DELAY_RUNTIME_SPEC.json',dict(version='test',methods=['M1','M2'],fixed_modules={'m1_baseline.py':sha(folder/'m1_baseline.py')}))
            for method in ['M1','M2']:
                for delay in ['0.2','0.6']:
                    env=dict(TRUSTRISK_METHOD_LABEL=method,TRUSTRISK_ENABLED='1',TRUSTRISK_MODE='perception',TRUSTRISK_RECOVERY_CANDIDATE='1' if method=='M2' else '0',TRUSTRISK_RSU_DELAY_S=delay)
                    self.assertEqual(audit(folder,env)['configured_delay_s'],float(delay))
                    with self.assertRaises(ValueError):audit(folder,dict(env,TRUSTRISK_RSU_DELAY_S='0.4'))
                    with self.assertRaises(ValueError):audit(folder,dict(env,TRUSTRISK_RECOVERY_CANDIDATE='0' if method=='M2' else '1'))
            (folder/'m1_baseline.py').write_text('changed',encoding='utf8')
            with self.assertRaises(ValueError):audit(folder,env)

    def test_failure_counts_and_no_retry_resume_guard(self):
        key=self.jobs[0]['job_id'];state=dict(records={},unresolved={key:dict(primary_collision=None)},attempts=[dict(key=key,sealed=True,returncode=2)],lock={})
        report=coverage(self.jobs,state,'failure')
        self.assertEqual([report[k] for k in ['attempted','valid_completed','retained_unresolved','pending']],[1,0,1,199])
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);write(out/'MAIN_M1_M2_REFERENCES.json',self.refs)
            with self.assertRaises(ValueError):validate_resume(out,state,self.jobs,{},self.refs)
            state.update(unresolved={},attempts=[dict(key=key,sealed=False)])
            with self.assertRaises(ValueError):validate_resume(out,state,self.jobs,{},self.refs)
        with self.assertRaises(ValueError):coverage(self.jobs,dict(records={},unresolved={},attempts=[dict(key=key),dict(key=key)]))

    def test_runtime_rewritten_manifest_still_rejected_on_resume(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);(out/'controller.py').write_text('frozen',encoding='utf8');manifest(out);state={};bind_runtime(out,state,False)
            (out/'controller.py').write_text('changed',encoding='utf8');manifest(out)
            with self.assertRaises(ValueError):bind_runtime(out,state,True)

    def test_missingness_bounds_and_original0_400_data_unchanged(self):
        state=dict(records={},unresolved={},attempts=[]);before=copy.deepcopy(self.refs)
        for j in self.jobs:
            if j['configured_delay_s']==.2:
                # Synthetic new results only; not claimed as server evidence.
                ref=self.refs[j['reference_main_job_ids'][0]];state['records'][j['job_id']]=dict(job=j,endpoint=ref['endpoint'],completion=ref['completion']);state['attempts'].append(dict(key=j['job_id']))
        with tempfile.TemporaryDirectory() as td:
            table,paired=analyse(self.jobs,state,self.refs,Path(td),replicates=20)
            row=next(r for r in table if r['family']=='ALL' and r['delay_ms']==600 and r['method']=='M2')
            self.assertEqual([row[k] for k in ['planned','valid','missing_or_pending']],[50,0,50]);self.assertEqual(row['collision_fraction_bounds'],[0.,1.])
            r=next(r for r in paired if r['delay_ms']==600 and r['metric']=='collision')
            self.assertEqual(r['family_macro_difference_bounds'],[-1.,1.]);self.assertEqual(r['missing_values'],100)
            original=next(r for r in table if r['family']=='ALL' and r['delay_ms']==400 and r['method']=='M2')
            self.assertEqual(original['valid'],50);self.assertEqual(original['safe_event_completion'],50)
        self.assertEqual(self.refs,before)

if __name__=='__main__':unittest.main()
