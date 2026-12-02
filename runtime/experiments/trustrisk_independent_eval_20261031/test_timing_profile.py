import hashlib
import json
import os
import pathlib
import tempfile
import types
import unittest
from unittest.mock import patch
from decision_timing import observe_step
from timing_runtime import audit_agent, install, IMPORT, INSTALL
from profile_core import select_jobs, build_runtime


class TimingProfileTests(unittest.TestCase):
    def test_original_result_and_arguments_unchanged(self):
        token=object(); calls=[]; logs=[]
        def original(*args,**kwargs):calls.append((args,kwargs));return token
        observed=observe_step(original,logs.append,lambda:{},budget_ms=200.)
        self.assertIs(observed(1,key='value'),token)
        self.assertEqual(calls,[((1,),dict(key='value'))])
        self.assertEqual(len(logs),1)

    def test_same_exception_object_and_broken_sink_preserve_original(self):
        error=RuntimeError('original')
        def fail():raise error
        def bad_sink(record):raise OSError('sink')
        observed=observe_step(fail,bad_sink,lambda:{})
        with self.assertRaises(RuntimeError) as caught:observed()
        self.assertIs(caught.exception,error)
        self.assertEqual(len(observed.observer_errors),1)

    def test_installer_observes_once_and_writes_separate_log(self):
        with tempfile.TemporaryDirectory() as d:
            token=object(); manager=types.SimpleNamespace(step=lambda:token)
            agent=types.SimpleNamespace(step=12,_gho_scene=types.SimpleNamespace(ticks=41),infer=types.SimpleNamespace(trust_risk_decision=[manager]))
            with patch.dict(os.environ,dict(TRUSTRISK_METHOD_LABEL='M2',TRUSTRISK_RSU_TRACE=str(pathlib.Path(d)/'M2_C0_timing.jsonl'),CUDA_LAUNCH_BLOCKING='1')):
                install(agent); first=manager.step; install(agent)
                self.assertIs(manager.step,first);self.assertIs(manager.step(),token)
            records=[json.loads(x) for x in (pathlib.Path(d)/'M2_C0_decision_timing.jsonl').read_text(encoding='utf8').splitlines()]
            self.assertEqual(len(records),1);self.assertFalse(records[0]['context']['staging']);self.assertEqual(records[0]['budget_ms'],200.)

    def test_agent_guard_reverses_only_two_observer_additions(self):
        with tempfile.TemporaryDirectory() as d:
            original='original\n        speed_probe.install(self)\nremaining\n'
            expected=hashlib.sha256(original.encode()).hexdigest()
            p=pathlib.Path(d)/'agent.py';p.write_text(IMPORT+original.replace('        speed_probe.install(self)\n','        speed_probe.install(self)\n'+INSTALL),encoding='utf8')
            self.assertEqual(audit_agent(p,expected)['normalized_frozen_agent_sha256'],expected)
            p.write_text(p.read_text(encoding='utf8')+'unapproved change\n',encoding='utf8')
            with self.assertRaises(ValueError):audit_agent(p,expected)

    def test_selection_uses_fixed_strata_and_order(self):
        matrix=[]
        for family in ['GHO','ULT','IVI','CUT','RTV']:
            for index,risk in [(0,'LOW'),(1,'BOUNDARY'),(2,'HIGH')]:
                for method in ['M1','M2']:
                    matrix.append(dict(family=family,candidate_id=family+str(index),method=method,condition='C0',risk_label=risk))
        jobs=select_jobs(matrix);self.assertEqual(len(jobs),10)
        self.assertTrue(all(j['candidate_id'].endswith('1') for j in jobs))


if __name__=='__main__':unittest.main()
