"""Offline checks for the runner's opt-in diagnostic gate; no CARLA/services."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = next(p for p in Path(__file__).resolve().parents if (p/'scripts/run_all_interactions.sh').is_file())
RUNNER = ROOT/'scripts/run_all_interactions.sh'


def snippet(name):
    source = RUNNER.read_text()
    return source.split("<<'"+name+"'\n", 1)[1].split('\n'+name+'\n', 1)[0]


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)/'results/decision_research_20261202/passive_test'
        self.base.mkdir(parents=True)
        self.marker = dict(mode='PASSIVE_SENSOR_PIPELINE_DIAGNOSTIC_V1',
                           expected_decision_count=96, planned_pairs_contribute=0)
        self.write('sensor_pipeline_diagnostic.json', self.marker)
        self.write('plan.json', [dict(case='ExampleInteraction',kind='Example',cfg='/not/run')])
        policy = self.base/'policy'
        policy.mkdir()
        for name in ('stage_candidate.py','level_persistence.py','capture_agent_audit.py',
                     'measurement_pose.py','capture_pose_contract.py'):
            (policy/name).write_text('# frozen passive fixture, never executed\n')
        self.write('policy/hashes.json', {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                          for p in policy.glob('*.py')})
        self.folder=self.base/'ExampleInteraction/P26/attempt_1'

    def write(self, name, value):
        path=self.base/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value)+'\n')

    def validate(self, methods=('P26',)):
        return subprocess.run([sys.executable,'-',str(self.base),str(RUNNER),*methods],
                              input=snippet('PYDIAGVALIDATE'),text=True,capture_output=True)

    def outcome(self, code=0):
        return subprocess.run([sys.executable,'-',str(self.base),'ExampleInteraction',str(code)],
                              input=snippet('PYDIAGOUTCOME'),text=True,capture_output=True)

    def completion(self):
        self.assertEqual(self.validate().returncode,0)
        complete=dict(mode=self.marker['mode'],status='COMPLETE_BOUNDED_PASSIVE_DIAGNOSTIC',
                      expected_decision_count=96,completed_decisions=96,
                      native_benchmark_credit=False,policy_inputs_mutated=False,
                      terminal_marker_kind='intentional_diagnostic_limit_on_next_call')
        limit=dict(complete,status='INTENTIONAL_DIAGNOSTIC_LIMIT_NOT_SCENARIO_RESULT')
        self.write('ExampleInteraction/P26/attempt_1/capture_agent_audit/complete.json',complete)
        self.write('ExampleInteraction/P26/attempt_1/capture_agent_audit/intentional_limit.json',limit)
        rows=[dict(decision_ordinal=i,agent_step=i,world_frame=500+i,
                   stage='actual_model_and_control_completed',native_benchmark_credit=False,
                   policy_inputs_mutated=False,controls=[dict(throttle=.2,brake=0.,steer=.01)])
              for i in range(1,97)]
        self.rows=rows
        self.save_rows()
        self.write('ExampleInteraction/P26/attempt_1/result.json',
                   dict(native_status='NO_NATIVE_TERMINAL',returncode=1))

    def save_rows(self):
        path=self.folder/'capture_agent_audit/completed.jsonl'
        path.write_text(''.join(json.dumps(r)+'\n' for r in self.rows))

    def test_valid_bounded_frozen_passive_marker(self):
        result=self.validate()
        self.assertEqual(result.returncode,0,result.stderr)
        identity=json.loads((self.base/'diagnostic_launch.identity.json').read_text())
        self.assertEqual(identity['planned_pairs_contribute'],0)
        self.assertEqual(identity['worker_sha256'],hashlib.sha256(RUNNER.read_bytes()).hexdigest())

    def test_rejects_wrong_count_or_benchmark_credit(self):
        for change in (dict(expected_decision_count=95),dict(expected_decision_count=True),
                       dict(planned_pairs_contribute=1),dict(mode='UNKNOWN')):
            self.write('sensor_pipeline_diagnostic.json',dict(self.marker,**change))
            self.assertNotEqual(self.validate().returncode,0,change)

    def test_rejects_pairs_or_multiple_plan_rows(self):
        self.assertNotEqual(self.validate(('M2','P26')).returncode,0)
        self.write('plan.json',[dict(case='A',kind='A'),dict(case='B',kind='B')])
        self.assertNotEqual(self.validate().returncode,0)

    def test_rejects_unfrozen_policy_and_reused_evidence(self):
        path=self.base/'policy/capture_agent_audit.py'
        original=path.read_bytes();path.write_text('# changed\n')
        self.assertNotEqual(self.validate().returncode,0)
        path.write_bytes(original)
        self.write('ExampleInteraction/P26/attempt_1/result.json',{})
        self.assertNotEqual(self.validate().returncode,0)

    def test_only_completed_passive_decisions_receive_audit_completion(self):
        self.completion()
        result=self.outcome()
        self.assertEqual(result.returncode,0,result.stderr)
        out=json.loads((self.base/'diagnostic_outcome.json').read_text())
        self.assertEqual(out['status'],'PASSIVE_AUDIT_COMPLETE_NO_BENCHMARK_CREDIT')
        self.assertEqual(out['safe_scenario_credit'],0)
        self.assertFalse(out['native_benchmark_credit'])
        self.assertFalse(out['native_record']['score_eligible'])

    def test_missing_terminal_marker_cannot_complete(self):
        self.completion()
        (self.folder/'capture_agent_audit/intentional_limit.json').unlink()
        self.assertNotEqual(self.outcome().returncode,0)

    def test_duplicate_or_incomplete_decisions_cannot_complete(self):
        self.completion()
        self.rows[7]['decision_ordinal']=7
        self.save_rows()
        self.assertNotEqual(self.outcome().returncode,0)

    def test_input_mutation_or_missing_control_cannot_complete(self):
        self.completion()
        self.rows[20]['policy_inputs_mutated']=True
        self.save_rows()
        self.assertNotEqual(self.outcome().returncode,0)
        self.rows[20]['policy_inputs_mutated']=False
        self.rows[20]['controls']=[]
        self.save_rows()
        self.assertNotEqual(self.outcome().returncode,0)

    def test_timeout_cannot_complete_even_with_complete_marker(self):
        self.completion()
        self.assertNotEqual(self.outcome(124).returncode,0)

    def test_source_changed_during_run_cannot_complete(self):
        self.completion()
        (self.base/'policy/capture_agent_audit.py').write_text('# changed after launch\n')
        self.assertNotEqual(self.outcome().returncode,0)


if __name__=='__main__':
    unittest.main(verbosity=2)
