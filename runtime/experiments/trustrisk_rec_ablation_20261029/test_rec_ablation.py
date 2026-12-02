import copy,hashlib,importlib.util,json,os,sys,tempfile,types,unittest
from pathlib import Path
from unittest import mock
from artifact_io import read,write,sha,verify
from ablation_core import jobs_and_references,coverage,bind_runtime_manifest
from main_analysis import aggregate,paired_sensitivity,family_macro
from ablation_exec import audit
HERE=Path(__file__).resolve().parent

class RecoveryAblationTests(unittest.TestCase):
    def setUp(self):
        self.matrix=read(HERE/'TEST_MATRIX_400.json')['jobs'];self.main=read(HERE/'TEST_MAIN_RECORDS.json')
        self.jobs,self.refs=jobs_and_references(self.matrix,self.main)

    def test_all50_instances_and_conditions_used_without_activation_filter(self):
        self.assertEqual(len(self.jobs),100);self.assertEqual(len({j['candidate_id'] for j in self.jobs}),50)
        self.assertEqual({j['family'] for j in self.jobs},{'GHO','ULT','IVI','CUT','RTV'})
        self.assertTrue(all({j['condition'] for j in self.jobs if j['candidate_id']==cid}=={'C0','C1'} for cid in {j['candidate_id'] for j in self.jobs}))
        self.assertIn('GHO_Q06_M2_NO_REC_CAND_V5_C0',{j['job_id'] for j in self.jobs})
        self.assertEqual(len(read(HERE/'REC_CAND_MAIN_ACTIVATION.json')),20)

    def test_full_reference_results_and_unsuccessful_case_are_preserved(self):
        for key,value in self.refs.items():
            self.assertEqual(value,self.main['records'][value['job']['job_id']])
        blocked=[r for r in self.refs.values() if r['endpoint']['blocked']]
        self.assertEqual(len(blocked),1);self.assertEqual(blocked[0]['job']['candidate_id'],'RTV_Q04')

    def test_main_counts_keep_unknown_and_safety_and_stopping_separate(self):
        table=aggregate(self.matrix,self.main['records'],self.main['unresolved']);rows={r['method']:r for r in table if r['family']=='ALL' and r['condition']=='ALL'}
        self.assertEqual((rows['M0']['valid'],rows['M0']['unresolved'],rows['M0']['collision']),(99,1,42))
        self.assertEqual([rows[m]['safe_event_completion'] for m in ['M0','M1','M2','O_CV']],[42,94,99,100])
        self.assertEqual(rows['M0']['planned_collision_fraction_bounds'],[.42,.43])
        self.assertGreater(rows['M2']['mean_total_stopped_s'],rows['M1']['mean_total_stopped_s'])
        macro=next(r for r in family_macro(table) if r['method']=='M2' and r['condition']=='ALL')
        self.assertEqual(macro['family_count'],5);self.assertAlmostEqual(macro['safe_completion_rate_valid_family_macro'],.99)

    def test_bootstrap_preserves_physical_clustering_and_bounds_without_data_imputation(self):
        original=copy.deepcopy(self.main)
        values=paired_sensitivity(self.matrix,self.main['records'],replicates=40,seed=20261020)
        row=next(v for v in values if v['comparator']=='M0' and v['condition']=='C0' and v['metric']=='collision')
        self.assertEqual(row['physical_instances'],50);self.assertEqual(row['missing_values_in_comparison'],1)
        self.assertAlmostEqual(row['family_macro_difference_bounds'][1]-row['family_macro_difference_bounds'][0],.02)
        self.assertEqual(self.main,original)
        self.assertEqual(values,paired_sensitivity(self.matrix,self.main['records'],replicates=40,seed=20261020))

    def test_backend_environment_and_module_hash_verified_in_actual_process_entry(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td);module=folder/'recovery_candidate.py';module.write_text('original_controller_bytes\n',encoding='utf8')
            write(folder/'ABLATION_VARIANT.json',dict(variant='M2_NO_REC_CAND_V5',recovery_candidate_sha256=sha(module)))
            env=dict(TRUSTRISK_METHOD_LABEL='M2',TRUSTRISK_ENABLED='1',TRUSTRISK_MODE='perception',TRUSTRISK_RECOVERY_CANDIDATE='0')
            result=audit(folder,env);self.assertFalse(result['append_gate_selection_hooks_enabled'])
            with self.assertRaises(ValueError):audit(folder,dict(env,TRUSTRISK_RECOVERY_CANDIDATE='1'))
            module.write_text('changed_controller_bytes\n',encoding='utf8')
            with self.assertRaises(ValueError):audit(folder,env)

    def test_overlay_changes_only_documented_mode_and_audit_orchestration(self):
        runner=(HERE/'runtime_overlay/run_ablation_cell.py').read_text(encoding='utf8')
        self.assertIn("TRUSTRISK_RECOVERY_CANDIDATE='0'",runner)
        self.assertIn('ablation_execution_receipt.json',runner)
        self.assertIn("choices=['M2']",runner)
        self.assertIn("not recovery_records",runner)
        self.assertNotIn('load_world',runner)
        self.assertEqual(read(HERE/'RUNTIME_PATCH_SPEC.json')['allowed_original_file_changes'],['prepare_methods.py'])

    def test_failed_attempt_counts_as_attempted_and_retains_unknown(self):
        first=self.jobs[0];state=dict(records={},unresolved={first['job_id']:dict(primary_collision=None)},attempts=[dict(key=first['job_id'],sealed=True)])
        report=coverage(self.jobs,state,'Evidence failure')
        self.assertEqual((report['planned'],report['attempted'],report['valid_completed'],report['retained_unresolved'],report['pending']),(100,1,0,1,99))
        self.assertEqual(report['new_full_M2_runs'],0);self.assertEqual(report['new_recovery90_runs'],0);self.assertEqual(report['automatic_retries'],0)

    def test_missing_full_reference_or_duplicate_attempt_is_rejected(self):
        changed=copy.deepcopy(self.main);changed['records'].pop('GHO_Q06_M2_C0')
        with self.assertRaises(ValueError):jobs_and_references(self.matrix,changed)
        first=self.jobs[0]['job_id']
        with self.assertRaises(ValueError):coverage(self.jobs,dict(records={},unresolved={},attempts=[dict(key=first),dict(key=first)]))

    def test_runtime_seal_rejects_mutation(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td);f=folder/'module.py';f.write_text('same',encoding='utf8');pins={'module.py':sha(f)};verify(folder,pins)
            f.write_text('changed',encoding='utf8')
            with self.assertRaises(ValueError):verify(folder,pins)
            write(folder/'MANIFEST.sha256.json',{'module.py':sha(f)});state={}
            bind_runtime_manifest(folder,state,False)
            f.write_text('changed_again',encoding='utf8');write(folder/'MANIFEST.sha256.json',{'module.py':sha(f)})
            with self.assertRaises(ValueError):bind_runtime_manifest(folder,state,True)

    def test_actual_frozen_install_off_switch_skips_all_three_hooks(self):
        folder=HERE/'test_frozen_sources';verify(folder,read(folder/'SOURCE_PINS.json'))
        sys.path.insert(0,str(folder))
        try:
            spec=importlib.util.spec_from_file_location('tested_original_rec_install',folder/'recovery_candidate.py')
            module=importlib.util.module_from_spec(spec)
            # install() itself has no numerical operations. This unit test
            # stubs the unused import only; it does not validate model numerics.
            with mock.patch.dict(sys.modules,{'numpy':types.SimpleNamespace()}):spec.loader.exec_module(module)
            calls=[]
            module.attach=lambda manager,agent:calls.append(manager)
            managers=[object(),object()]
            disabled=types.SimpleNamespace(infer=types.SimpleNamespace(trust_risk_decision=managers))
            with mock.patch.dict(os.environ,dict(TRUSTRISK_RECOVERY_CANDIDATE='0',TRUSTRISK_METHOD_LABEL='M2')):module.install(disabled)
            self.assertEqual(calls,[])
            enabled=types.SimpleNamespace(infer=types.SimpleNamespace(trust_risk_decision=managers))
            with mock.patch.dict(os.environ,dict(TRUSTRISK_RECOVERY_CANDIDATE='1',TRUSTRISK_METHOD_LABEL='M2')):module.install(enabled)
            self.assertEqual(calls,managers)
        finally:sys.path.pop(0)

if __name__=='__main__':unittest.main()
