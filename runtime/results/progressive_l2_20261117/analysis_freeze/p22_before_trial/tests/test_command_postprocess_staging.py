"""The final actuator normalization is bound to its real unchanged source."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import run_cell


class CommandPostprocessStagingTests(unittest.TestCase):
    def manifest(self):
        return dict(native_command_postprocess=copy.deepcopy(run_cell.COMMAND_POSTPROCESS))

    def test_historical_policy_does_not_add_new_execution_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(run_cell.stage_command_postprocess_evidence(directory, {}))
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_real_parent_is_copied_exactly_without_modifying_or_importing_it(self):
        source = run_cell.ROOT / run_cell.COMMAND_POSTPROCESS_SOURCE
        before = source.read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            record = run_cell.stage_command_postprocess_evidence(directory, self.manifest())
            target = Path(directory) / record['staged_source']
            self.assertEqual(target.read_bytes(), before)
            self.assertEqual(run_cell.digest(target), record['source_sha256'])
            self.assertEqual(record, dict(run_cell.COMMAND_POSTPROCESS,
                staged_source=run_cell.COMMAND_POSTPROCESS_SNAPSHOT))
            with self.assertRaisesRegex(ValueError, 'Preserve existing'):
                run_cell.stage_command_postprocess_evidence(directory, self.manifest())
        self.assertEqual(source.read_bytes(), before)

    def test_changed_manifest_contract_threshold_or_source_is_rejected(self):
        for key, value in [('contract','other'), ('brake_deadband',.01),
                           ('throttle_cutoff',.11), ('strict',False),
                           ('source_relative_path','../elsewhere'), ('source_sha256','0'*64)]:
            with self.subTest(key=key), tempfile.TemporaryDirectory() as directory:
                manifest = self.manifest()
                manifest['native_command_postprocess'][key] = value
                with self.assertRaisesRegex(ValueError, 'Unsupported native'):
                    run_cell.stage_command_postprocess_evidence(directory, manifest)
                self.assertEqual(list(Path(directory).iterdir()), [])

    def test_changed_real_execution_source_is_rejected_before_copying(self):
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as out:
            path = Path(root) / run_cell.COMMAND_POSTPROCESS_SOURCE
            path.parent.mkdir(parents=True)
            path.write_text('different final actuator adapter\n')
            with patch.object(run_cell, 'ROOT', Path(root)):
                with self.assertRaisesRegex(ValueError, 'source identity mismatch'):
                    run_cell.stage_command_postprocess_evidence(out, self.manifest())
            self.assertEqual(list(Path(out).iterdir()), [])

    def test_real_observer_preserves_calls_and_records_final_command_context(self):
        template = run_cell.FREEZE / 'runtime/speed_probe.py'
        before = template.read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            path = out / 'speed_probe.py'
            shutil.copyfile(str(template), str(path))
            run_cell.stage_command_context_observations(out)
            spec = importlib.util.spec_from_file_location('command_context_observer', str(path))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            calls = []
            result = NS(level=1,state='CONTINUE',control_mode='recovery',
                physical_execution=False,command_speed=.3,planner_dt=.2)
            def decision(*args, **kwargs):
                calls.append(('decision',args,kwargs))
                return result
            output = (.1,.2,0.,{1:'target_speed: 0.30'})
            def control(route):
                calls.append(('control',copy.deepcopy(route)))
                return output
            manager = NS(step=decision)
            controller = NS(run_step=control,config=dict(max_speed=8.))
            agent = NS(step=24,infer=NS(trust_risk_decision=[manager],controller=[controller]))
            module.install(agent)
            raw = [[0.,.2],[0.,.4],[0.,.6]]
            self.assertIs(manager.step(raw_waypoints=raw), result)
            route = dict(speed=1.,waypoints=raw,target=[0.,3.],trust_risk_enabled=True,
                trust_risk_physical_execution=True,trust_risk_command_speed=.3,
                trust_risk_control_mode='recovery')
            frozen = copy.deepcopy(route)
            with patch.dict(os.environ,TRUSTRISK_METHOD_LABEL='M2',
                            TRUSTRISK_RSU_TRACE=str(out/'M2_C0_timing.jsonl')):
                self.assertIs(controller.run_step(route), output)
            self.assertEqual(route, frozen)
            self.assertEqual(len(calls), 2)
            record = json.loads((out/'M2_C0_speed_audit.jsonl').read_text())
            self.assertTrue(record['trust_risk_enabled'])
            self.assertEqual(record['trust_risk_control_mode'], 'recovery')
            self.assertEqual(record['decision']['control_mode'], 'recovery')
            self.assertFalse(record['decision']['physical_execution'])
            self.assertTrue(record['physical_execution'])
            self.assertEqual(record['returned_control'], dict(steer=.1,throttle=.2,brake=0.))
        self.assertEqual(template.read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
