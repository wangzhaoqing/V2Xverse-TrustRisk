"""Protocol/denominator/admission tests; mocked audits are not native proof."""
import copy
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import native_suite_gate as gate
from research_comparison import arm as actual_arm
from shared_pair_gate import fixture_evidence as actual_fixture_evidence

ROOT=Path(__file__).resolve().parents[3]
CRASH=ROOT/'results/decision_research_20261202/native21_protocol/startup_crash_recovery/startup_crash_result_fixture.json'


class NativeSuiteGateTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup);self.root=Path(temporary.name)
        self.runtime_sha='6'*64
        self.protocol=dict(protocol=gate.PROTOCOL,methods=['P26'],planned_types=21,planned_trials=21,
            runtime_source_manifest_sha256=self.runtime_sha,fixture_revision='COMMON_FIXTURE_V1',seed=2000)
        self.plan=[dict(case='case_%02d'%i,kind='kind_%02d'%i,condition='C0',
            files={'r/route.xml':'1'*64,'r/scenarios.json':'2'*64,'r/scenario.yaml':'3'*64}) for i in range(21)]
        self.write('plan.json',self.plan);self.write('campaign_protocol.json',self.protocol)
        fixture=self.root/'fixture_policy';fixture.mkdir()
        for name in ('route_activation.py','native_fixture_entry.py'):(fixture/name).write_text('# frozen nonphysical fixture\n')
        self.fixture_hashes={p.name:gate.sha(p) for p in fixture.glob('*.py')};self.write('fixture_policy/hashes.json',self.fixture_hashes)
        self.metrics={}
        for job in self.plan:
            case=job['case'];self.write(case+'/P26/attempt_1/result.json',dict(raw_result_stub=case))
            identity=dict(route_sha256='1'*64,scenario_sha256='2'*64,parameters_sha256='3'*64,navigation_sha256='4'*64,
                condition='C0',seed=2000,rsu=dict(x=1.,y=2.,z=7.5),agent_config_sha256='5'*64,
                loaded_checkpoints=[['.pth','a'*64],['.ckpt','b'*64]],fixture_behavior=dict(stub_only=True))
            self.metrics[case]=dict(terminal=True,status='Completed',safe=True,collision_count=0,stopped_s=1.,observed_s=20.,
                route_pct=100.,interaction_triggered=True,interaction_completed=True,post_completion_seconds=3.,identity=identity,
                levels=dict(v2_compliance='verified',expected_source_manifest_sha256=self.runtime_sha,
                    native_joint_control_compliance='verified',source_verified=True))
        def arm(folder):
            return copy.deepcopy(self.metrics[folder.parents[1].name]) if (folder/'result.json').is_file() else dict(terminal=False,reason='pending')
        self.patches=[patch.object(gate,'arm',side_effect=arm),patch.object(gate,'method_audit',return_value=dict(issues={},checked_cases=[])),
            patch.object(gate,'video_verified',return_value=True),patch.object(gate,'fixture_evidence',return_value=dict(recorded=True,
                revision=dict(revision='COMMON_FIXTURE_V1',activation_sha256=self.fixture_hashes['route_activation.py'],
                    wrapper_sha256=self.fixture_hashes['native_fixture_entry.py']))),
            patch.object(gate,'resolve_video',side_effect=lambda folder,method:folder/'video.mp4')]
        for item in self.patches:item.start();self.addCleanup(item.stop)

    def write(self,name,value):
        p=self.root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value))

    def test_candidate21_only_no_fresh_or_historical_M2_pooling(self):
        result=gate.report(self.root)
        self.assertEqual(result['planned_trials'],21);self.assertEqual(result['measured_trials'],21)
        self.assertEqual(set(result['totals']),{'candidate'});self.assertEqual(result['fresh_paired_M2_trials'],0)
        self.assertFalse(result['historical_baselines_pooled']);self.assertTrue(all(set(r)=={'case','kind','candidate'} for r in result['rows']))
        self.assertEqual(result['decision'],'safe_suite_complete_flow_review_pending')

    def test_pending_remains_fixed_denominator(self):
        (self.root/'case_20/P26/attempt_1/result.json').unlink()
        result=gate.report(self.root)
        self.assertEqual(result['decision'],'collecting');self.assertEqual(result['totals']['candidate']['planned'],21)
        self.assertEqual(result['totals']['candidate']['safe'],20);self.assertEqual(result['totals']['candidate']['pending'],1)

    def test_collision_failure_not_removed_or_replaced(self):
        self.metrics['case_03'].update(collision_count=2,safe=False)
        result=gate.report(self.root);s=result['totals']['candidate']
        self.assertEqual(result['decision'],'diagnose_and_revise');self.assertEqual(s['terminal'],21)
        self.assertEqual(s['collision_conditions'],1);self.assertEqual(s['collision_events'],2);self.assertEqual(s['safe'],20)

    def test_zero_collision_untriggered_or_short_closure_is_not_safe_complete(self):
        for change in (dict(interaction_triggered=False),dict(interaction_completed=False),dict(post_completion_seconds=2.5)):
            saved=copy.deepcopy(self.metrics['case_05']);self.metrics['case_05'].update(change)
            result=gate.report(self.root);self.assertEqual(result['totals']['candidate']['safe'],20)
            self.assertEqual(result['decision'],'diagnose_and_revise');self.metrics['case_05']=saved

    def test_actual_input_and_uniform_model_mismatches_block(self):
        self.metrics['case_04']['identity']['route_sha256']='0'*64
        self.metrics['case_06']['identity']['loaded_checkpoints']=[['.pth','0'*64]]
        result=gate.report(self.root)
        self.assertIn('case_04',result['issues']);self.assertIn('case_06',result['issues'])

    def test_video_level_native_auditor_or_common_method_failure_stops(self):
        for kind in ('video','level','native','method'):
            metric=copy.deepcopy(self.metrics['case_01'])
            with patch.object(gate,'video_verified',return_value=kind!='video'),\
                 patch.object(gate,'method_audit',return_value=dict(issues={'case_01':['changed']} if kind=='method' else {})):
                if kind=='level':self.metrics['case_01']['levels']['v2_compliance']='failed'
                if kind=='native':self.metrics['case_01']['levels']['native_joint_control_compliance']='failed'
                self.assertEqual(gate.report(self.root)['decision'],'diagnose_and_revise')
            self.metrics['case_01']=metric

    def test_missing_native_auditor_is_unsupported_not_verified_label(self):
        levels=dict(v2_compliance='verified')
        with patch.object(gate.importlib,'import_module',side_effect=ImportError('not ready')):
            result=gate.native_audit(self.root,self.runtime_sha,levels)
        self.assertEqual(result['native_joint_control_compliance'],'unsupported');self.assertFalse(result['source_verified'])

    def test_no_duplicate_kind_short_plan_or_changed_fixture_source(self):
        self.write('plan.json',self.plan[:-1])
        with self.assertRaises(ValueError):gate.validate(self.root)
        bad=copy.deepcopy(self.plan);bad[20]['kind']=bad[0]['kind'];self.write('plan.json',bad)
        with self.assertRaises(ValueError):gate.validate(self.root)
        self.write('plan.json',self.plan);(self.root/'fixture_policy/route_activation.py').write_text('# changed\n')
        with self.assertRaises(ValueError):gate.validate(self.root)

    def test_independent_runtime_source_hash_required(self):
        bad=dict(self.protocol);bad.pop('runtime_source_manifest_sha256');self.write('campaign_protocol.json',bad)
        with self.assertRaisesRegex(ValueError,'Independent frozen'):gate.validate(self.root)

    def test_started_trial_without_terminal_stops_without_dropping_condition(self):
        folder=self.root/'case_20/P26/attempt_1';(folder/'result.json').unlink();(folder/'raw.log').write_text('failed before terminal')
        result=gate.report(self.root);self.assertEqual(result['decision'],'diagnose_and_revise')
        self.assertEqual(result['totals']['candidate']['planned'],21);self.assertEqual(result['measured_trials'],20)

    def test_flow_review_requires_all_result_and_comparison_hashes_and_case_reviews(self):
        result=gate.report(self.root);(self.root/'comparison.json').write_text(gate.encoded(result))
        hashes=result['case_result_sha256']
        review=dict(decision='verified',unresolved_cases=[],case_result_sha256=hashes,
            comparison_sha256=gate.sha(self.root/'comparison.json'),case_reviews={case:dict(flow_verified=True,
                result_sha256=h,unresolved_issues=[]) for case,h in hashes.items()})
        self.write('flow_review.json',review)
        self.assertEqual(gate.flow_status(self.root,result)['decision'],'full_suite_verified')
        (self.root/'comparison.json').write_text(gate.encoded(result)+'\n')
        self.assertEqual(gate.flow_status(self.root,result)['decision'],'safe_suite_complete_flow_review_pending')
        (self.root/'comparison.json').write_text(gate.encoded(result))
        raw=self.root/'case_00/P26/attempt_1/result.json';raw.write_text(raw.read_text()+'\n')
        self.assertEqual(gate.flow_status(self.root,result)['decision'],'safe_suite_complete_flow_review_pending')

    def test_genuine_startup_crash_null_closure_noHUD_counts_failed_one_of21(self):
        for job in self.plan:(self.root/job['case']/'P26/attempt_1/result.json').unlink()
        (self.root/'case_00/P26/attempt_1/result.json').write_bytes(CRASH.read_bytes())
        with patch.object(gate,'arm',side_effect=actual_arm),patch.object(gate,'native_audit',return_value=dict(
                native_joint_control_compliance='unsupported',source_verified=False,error='no native controls/HUD produced')):
            result=gate.report(self.root)
        self.assertEqual(result['decision'],'diagnose_and_revise');self.assertEqual(result['measured_trials'],1)
        self.assertEqual(result['totals']['candidate']['planned'],21);self.assertEqual(result['totals']['candidate']['safe'],0)
        self.assertEqual(result['totals']['candidate']['triggered'],0);self.assertEqual(result['totals']['candidate']['pending'],20)
        self.assertEqual(result['rows'][0]['candidate']['status'],'Failed - Agent crashed')


class StartupCrashTelemetryTests(unittest.TestCase):
    def test_genuine_native_crash_is_terminal_despite_null_telemetry_and_no_HUD(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);raw=json.loads(CRASH.read_text());raw['levels']=None
            (folder/'result.json').write_text(json.dumps(raw))
            result=actual_arm(folder)
            self.assertTrue(result['terminal']);self.assertFalse(result['safe'])
            self.assertEqual(result['status'],'Failed - Agent crashed');self.assertEqual(result['collision_count'],0)
            self.assertFalse(result['interaction_triggered']);self.assertFalse(result['interaction_completed'])
            self.assertEqual(result['levels']['v2_compliance'],'incomplete_telemetry')

    def test_null_actor_travel_and_closure_in_fixture_evidence_are_incomplete(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);raw=json.loads(CRASH.read_text());raw['actor_travel_m']=None
            for name,value in [('result.json',raw),('fixture_revision_identity.json',{}),('scenario_activation_contract.json',{})]:
                (folder/name).write_text(json.dumps(value))
            result=actual_fixture_evidence(folder,'P26','DynamicObjectCrossing')
            self.assertTrue(result['recorded']);self.assertFalse(result['trigger_seen']);self.assertFalse(result['interaction_completed'])
            self.assertEqual(result['maximum_actor_travel_m'],0.)


class LauncherProtocolTests(unittest.TestCase):
    def test_bash_syntax_and_both_protocol_heredoc_branches(self):
        root=Path(__file__).resolve().parents[3];script=root/'scripts/run_all_interactions.sh'
        self.assertEqual(subprocess.run(['bash','-n',str(script)],capture_output=True).returncode,0)
        source=script.read_text();block=re.search("<<'PYPROTOCOL'\n(.*?)\nPYPROTOCOL",source,re.S).group(1)
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'protocol.json'
            for protocol,methods in [('SHARED_ACTIVATION_PAIRED_V1',['M2','P26']),(gate.PROTOCOL,['P26'])]:
                p.write_text(json.dumps(dict(protocol=protocol,methods=methods)))
                result=subprocess.run([sys.executable,'-',str(p)],input=block,text=True,capture_output=True)
                self.assertEqual(result.returncode,0,result.stderr);self.assertEqual(result.stdout.strip(),protocol)
            p.write_text(json.dumps(dict(protocol=gate.PROTOCOL,methods=['M2','P26'])))
            result=subprocess.run([sys.executable,'-',str(p)],input=block,text=True,capture_output=True)
            self.assertNotEqual(result.returncode,0)
        self.assertIn('current_args+=(--fixture-policy "$base/fixture_policy")',source)
        self.assertIn('MemoryHigh=infinity -p MemoryMax=infinity',source)
        self.assertIn('"$src/shared_pair_gate.py" "$base"',source)
        self.assertIn('"$src/native_suite_gate.py" "$base"',source)
        args_block=re.search(r'(?ms)^            current_args=\("\$\{trial_args\[@\]\}"\)\n(.*?)^            timeout ',source).group(1)
        harness='''set -euo pipefail
protocol="$1"; method="$2"; base='/isolated campaign'
trial_args=(--methods P26 --level-persistence --level-policy "$base/policy/level_persistence.py" --research-policy "$base/policy")
current_args=("${trial_args[@]}")
'''+args_block+'''printf '%s\\n' "${current_args[@]}"\n'''
        native=subprocess.run(['bash','-c',harness,'test',gate.PROTOCOL,'P26'],capture_output=True,text=True)
        self.assertEqual(native.returncode,0,native.stderr);args=native.stdout.splitlines()
        self.assertEqual(args[:2],['--methods','P26']);self.assertIn('--level-persistence',args)
        self.assertIn('--research-policy',args);self.assertEqual(args[-2:],['--fixture-policy','/isolated campaign/fixture_policy'])
        baseline=subprocess.run(['bash','-c',harness,'test','SHARED_ACTIVATION_PAIRED_V1','M2'],capture_output=True,text=True)
        self.assertEqual(baseline.stdout.splitlines(),['--methods','M2','P26','--fixture-policy','/isolated campaign/fixture_policy'])
        paired=subprocess.run(['bash','-c',harness,'test','SHARED_ACTIVATION_PAIRED_V1','P26'],capture_output=True,text=True)
        self.assertIn('--level-persistence',paired.stdout.splitlines());self.assertIn('--research-policy',paired.stdout.splitlines())


if __name__=='__main__':unittest.main()
