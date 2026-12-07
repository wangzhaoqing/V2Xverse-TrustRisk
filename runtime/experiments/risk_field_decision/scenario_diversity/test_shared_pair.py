import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from shared_fixture import stage_fixture
from shared_pair_gate import report,video_verified
from research_comparison import IDENTITY,differences

class FixtureStaging(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.policy=self.root/'fixture_policy';self.policy.mkdir()
        for n in ('route_activation.py','native_fixture_entry.py'):(self.policy/n).write_text('# frozen\n')
        (self.policy/'hashes.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in self.policy.glob('*.py')}))
    def test_both_arms_identical_fixture(self):
        records=[]
        for method in ('M2','P26'):
            p=self.root/method;p.mkdir();entry,r=stage_fixture(self.policy,self.root,p);records.append(r)
            self.assertEqual(entry.read_bytes(),(self.policy/'native_fixture_entry.py').read_bytes())
        self.assertEqual(records[0],records[1])
    def test_changed_fixture_rejected(self):
        (self.policy/'route_activation.py').write_text('# changed')
        with self.assertRaises(ValueError):stage_fixture(self.policy,self.root,self.root/'M2')
    def test_foreign_fixture_rejected(self):
        with self.assertRaises(ValueError):stage_fixture(self.policy,self.root/'other',self.root/'M2')

class PairGate(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        (self.root/'plan.json').write_text(json.dumps([dict(case='A',kind='Crossing'),dict(case='B',kind='Turning')]))
        (self.root/'campaign_protocol.json').write_text(json.dumps(dict(protocol='SHARED_ACTIVATION_PAIRED_V1')))
        self.a={m:dict(terminal=True,safe=True,collision_count=0,stopped_s=2.,status='Completed',
            identity=dict.fromkeys(IDENTITY,'shared'),interaction_triggered=True,interaction_completed=True,
            levels=dict(v2_compliance='verified')) for m in ('M2','P26')}
        def get(folder):return self.a[folder.parent.name] if folder.parent.parent.name=='A' else dict(terminal=False)
        for target,value in [('shared_pair_gate.arm',get),('shared_pair_gate.video_verified',lambda *a:True),
          ('shared_pair_gate.fixture_evidence',lambda *a:dict(recorded=True)),('shared_pair_gate.method_audit',lambda *a:dict(issues={}))]:
            p=patch(target,side_effect=value);p.start();self.addCleanup(p.stop)
    def test_fresh_pair_keeps_full_denominator(self):
        r=report(self.root);self.assertEqual(r['planned_trials'],4);self.assertEqual(r['measured_trials'],2)
        self.assertEqual(r['totals']['candidate']['safe'],1);self.assertEqual(r['decision'],'collecting')
    def test_baseline_collision_kept_not_hidden(self):
        self.a['M2'].update(safe=False,collision_count=1,status='Failed')
        r=report(self.root);self.assertEqual(r['totals']['M2']['collisions'],1);self.assertEqual(r['matched_cases'],['A'])
        self.assertEqual(r['decision'],'collecting')
    def test_candidate_failure_stops(self):
        self.a['P26'].update(safe=False,status='Failed',interaction_completed=False)
        self.assertEqual(report(self.root)['decision'],'diagnose_and_revise')
    def test_fixture_difference_not_algorithm_gain(self):
        self.a['P26']['identity']['fixture_behavior']='different'
        r=report(self.root);self.assertEqual(r['matched_cases'],[]);self.assertEqual(r['decision'],'diagnose_and_revise')
    def test_pending_candidate_not_success(self):
        self.a['P26']=dict(terminal=False)
        r=report(self.root);self.assertEqual(r['measured_trials'],1);self.assertEqual(r['totals']['candidate']['safe'],0)
class VideoFieldIdentity(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        (self.root/'P26_CARLA和BEV.mp4').write_bytes(b'fixture')
        self.receipt=dict(coverage_verified=True,frames=10,presentation_quality='HIGH_720P_V1')
        (self.root/'video_quality.json').write_text(json.dumps(dict(passed=True,decoded_frames=10)))
    def check(self):
        (self.root/'video_receipt.json').write_text(json.dumps(self.receipt))
        return video_verified(self.root,'P26')
    def support(self):
        p=self.root/'l2_field';p.mkdir();(p/'motion_support.py').write_text('# support')
        source=p/'field.py';source.write_text('# exact field')
        self.receipt['field_renderer']=dict(source=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    def test_legacy_receipt_preserved(self):self.assertTrue(self.check())
    def test_same_trial_renderer_accepted(self):
        self.support();self.assertTrue(self.check())
    def test_missing_renderer_rejected(self):
        self.support();del self.receipt['field_renderer'];self.assertFalse(self.check())
    def test_other_trial_renderer_rejected(self):
        self.support();self.receipt['field_renderer']['source']=str(self.root/'other/field.py');self.assertFalse(self.check())
    def test_changed_field_rejected(self):
        self.support();(self.root/'l2_field/field.py').write_text('# different');self.assertFalse(self.check())
    def test_incomplete_video_still_rejected(self):
        self.support();self.receipt['frames']=9;self.assertFalse(self.check())

if __name__=='__main__':unittest.main()
