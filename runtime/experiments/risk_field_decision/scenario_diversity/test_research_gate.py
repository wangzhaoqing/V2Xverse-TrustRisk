import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import research_gate


class Gate(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.cases=['one','two','three','four']
        self.write('pilot_gate.json',dict(pilot_cases=self.cases,protected_successes=['one','two'],
            original_denominator=4,required_safe_complete=4,require_flow_review=True))
        self.populate(4)
        self.mock=patch.object(research_gate,'verified_video',return_value=True);self.mock.start();self.addCleanup(self.mock.stop)

    def write(self,name,value):
        path=self.root/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value))

    def populate(self,count):
        for index,case in enumerate(self.cases):
            self.write(case+'/P26/attempt_1/result.json',dict(native_records=[{}],collision_count=0,safe_complete_interaction=index<count))
        self.write('comparison.json',dict(rows=[dict(case=c,identity_mismatches=[],M2_P26_identity_mismatches=[],
            candidate=dict(levels=dict(v2_compliance='verified'))) for c in self.cases],
            matched_cases=self.cases,candidate_v2_compliance_counts={'verified':4},paired_safe_losses=[],
            matched_totals={'candidate':{'safe':count,'collisions':0},'P26':{'safe':2},'M2':{'safe':2}}))

    def test_video_order_ignores_touched_old_plan(self):
        import os
        older=self.root/'older';newer=self.root/'newer'
        older.mkdir();newer.mkdir()
        for d,t in [(older,'2026-12-02T14:00:00+08:00'),(newer,'2026-12-02T15:00:00+08:00')]:
            (d/'plan.json').write_text('[]')
            (d/'candidate_manifest.json').write_text(json.dumps({'frozen_at':t}))
        os.utime(older/'plan.json',(2000000000,2000000000))
        ordered=sorted([newer/'plan.json',older/'plan.json'],key=research_gate.campaign_order)
        self.assertEqual(ordered[-1].parent,newer)

    def test_method_mismatch_blocks_otherwise_safe_suite(self):
        contract=self.root.parent/'method_contract.json'
        contract.write_text('{}');self.addCleanup(lambda:contract.unlink())
        self.write('candidate_manifest.json',{})
        with patch('method_consistency.audit',return_value={'issues':{'one':['different_policy']}}):
            result=research_gate.check(self.root)
        self.assertEqual(result['decision'],'diagnose_and_revise')
        self.assertIn('common_method',result['issues'])

    def test_better_than_baseline_not_enough(self):
        self.populate(3)
        self.assertEqual(research_gate.check(self.root)['decision'],'diagnose_and_revise')

    def test_full_safety_waits_for_flow_review(self):
        self.assertEqual(research_gate.check(self.root)['decision'],'safe_suite_complete_flow_review_pending')

    def test_verified_review_is_bound_to_results_and_metrics(self):
        hashes={c:hashlib.sha256((self.root/c/'P26/attempt_1/result.json').read_bytes()).hexdigest() for c in self.cases}
        self.write('flow_review.json',dict(decision='verified',case_result_sha256=hashes,unresolved_cases=[],
            comparison_sha256=hashlib.sha256((self.root/'comparison.json').read_bytes()).hexdigest()))
        self.assertEqual(research_gate.check(self.root)['decision'],'full_suite_verified')
        (self.root/'comparison.json').write_text((self.root/'comparison.json').read_text()+'\n')
        self.assertEqual(research_gate.check(self.root)['decision'],'safe_suite_complete_flow_review_pending')


if __name__=='__main__':unittest.main()
