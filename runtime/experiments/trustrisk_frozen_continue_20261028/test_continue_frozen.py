import copy,tempfile,unittest
from pathlib import Path
from carry_core import read,write,sha,verify,partition,summary,import_parent,target_terminal_review,verify_carry_values
HERE=Path(__file__).resolve().parent

class FrozenContinuationTests(unittest.TestCase):
    def setUp(self):
        self.parent=HERE/'test_receipt';self.matrix=read(HERE/'TEST_FROZEN_MATRIX.json')['jobs']
        self.records,self.unknown,self.pending=import_parent(self.parent,self.matrix)
        self.state=dict(records=self.records,unresolved=self.unknown,attempts=[],imported_valid_count=50,imported_unresolved_count=1)

    def test_real_parent50_values_unchanged_and349_new_jobs(self):
        self.assertEqual(len(self.records),50);self.assertEqual(len(self.unknown),1);self.assertEqual(len(self.pending),349)
        self.assertEqual(self.records,read(self.parent/'formal_main/state.json')['records'])
        self.assertEqual(self.pending[0]['job_id'],'GHO_Q06_M1_C0')
        self.assertNotIn('GHO_Q06_M0_C0',[j['job_id'] for j in self.pending])

    def test_existing_collisions_and_blocked_are_retained_as_valid_method_results(self):
        outcomes=[v['endpoint']['outcome'] for v in self.records.values()]
        self.assertEqual(outcomes.count('COLLISION'),2);self.assertEqual(outcomes.count('EVALUATOR_BLOCKED'),1)
        self.assertEqual(outcomes.count('ROUTE_COMPLETED'),47)
        self.assertEqual(sum(v['endpoint']['collision'] is True for v in self.records.values()),2)

    def test_real_unknown_is_not_safe_or_independently_confirmed_infrastructure(self):
        review=self.unknown['GHO_Q06_M0_C0']
        self.assertTrue(review['eligible_to_continue_other_jobs']);self.assertIsNone(review['primary_collision'])
        self.assertEqual(len(review['sampled_overlap_frames']),3)
        self.assertFalse(review['safe_result_assigned']);self.assertFalse(review['independent_infrastructure_cause_established'])
        self.assertFalse(review['automatic_retry'])

    def test_missingness_and_pairing_report_does_not_claim400_valid(self):
        report=summary(self.matrix,self.state)
        self.assertEqual((report['planned'],report['attempted'],report['valid_completed'],report['retained_unresolved'],report['pending']),(400,51,50,1,349))
        self.assertEqual(report['fully_paired_instances'],6);self.assertFalse(report['inference_comparison_ready'])
        self.assertFalse(report['missing_collisions_imputed_as_zero'])

    def test_resume_rejects_changes_to_imported_scores_and_unknown_classification(self):
        with tempfile.TemporaryDirectory() as td:
            verify_carry_values(self.parent,self.matrix,self.state,Path(td))
            key=next(iter(self.records));self.state['records'][key]['endpoint']['collision']=True
            with self.assertRaises(ValueError):verify_carry_values(self.parent,self.matrix,self.state,Path(td))
        self.state['records']=copy.deepcopy(read(self.parent/'formal_main/state.json')['records'])
        self.state['unresolved']['GHO_Q06_M0_C0']['primary_collision']=False
        with self.assertRaises(ValueError):verify_carry_values(self.parent,self.matrix,self.state,Path('.'))

    def test_matrix_order_and_duplicate_accounting_are_checked(self):
        self.assertEqual(self.pending,[j for j in self.matrix if j['job_id'] not in self.records and j['job_id'] not in self.unknown])
        self.state['records']['GHO_Q06_M0_C0']=dict()
        with self.assertRaises(ValueError):partition(self.matrix,self.state['records'],self.state['unresolved'])
        with self.assertRaises(ValueError):partition(self.matrix+[self.matrix[0]],{}, {})

    def test_evidence_mutation_rejected_and_no_controller_scene_patch(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td);f=folder/'data.json';write(f,dict(collision=None));hashes={'data.json':sha(f)};verify(folder,hashes)
            write(f,dict(collision=False))
            with self.assertRaises(ValueError):verify(folder,hashes)
        code=(HERE/'run_continue.py').read_text(encoding='utf8')
        self.assertNotIn('load_world',code);self.assertNotIn('apply_control',code);self.assertNotIn('run_complete.py',code)
        self.assertIn("runtime/'run_method_cell.py'",code);self.assertIn("original.validate(frozen,'main')",code)
        self.assertNotIn("'--scope','recovery'",code)

    def test_other_evidence_failure_cannot_be_silently_carried(self):
        self.state['unresolved']['GHO_Q06_M0_C0']['eligible_to_continue_other_jobs']=False
        with self.assertRaises(ValueError):verify_carry_values(self.parent,self.matrix,self.state,Path('.'))

if __name__=='__main__':unittest.main()
