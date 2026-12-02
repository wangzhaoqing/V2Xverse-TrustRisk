import unittest
from diagnostic_step import profile_call

class DiagnosticTests(unittest.TestCase):
    def test_result_identity_and_arguments_unchanged(self):
        token=object();calls=[];records=[]
        def original(*args,**kwargs):calls.append((args,kwargs));return token
        wrapped=profile_call(original,records.append,lambda:dict(step=1))
        self.assertIs(wrapped(3,key=4),token);self.assertEqual(calls,[((3,),dict(key=4))])
        self.assertEqual(records[0]['status'],'RETURNED');self.assertTrue(records[0]['entries'])
        self.assertTrue(any(e['function']=='original' for e in records[0]['entries']))

    def test_original_exception_preserved_with_broken_sink(self):
        error=RuntimeError('original')
        def original():raise error
        def sink(record):raise OSError('sink')
        wrapped=profile_call(original,sink,lambda:{})
        with self.assertRaises(RuntimeError) as caught:wrapped()
        self.assertIs(caught.exception,error);self.assertEqual(len(wrapped.errors),1)

    def test_profiler_disabled_before_sink(self):
        import sys
        output=[]
        def sink(record):output.append(sys.getprofile())
        profile_call(lambda:None,sink,lambda:{})()
        self.assertEqual(output,[None])

    def test_capture_and_analysis_join_actual_phase(self):
        import tempfile,types,os,json
        from pathlib import Path
        from unittest.mock import patch
        from timing_runtime import install
        from cost_analysis import analyse
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);token=object();manager=types.SimpleNamespace(step=lambda:token)
            agent=types.SimpleNamespace(step=44,_gho_scene=types.SimpleNamespace(ticks=44),infer=types.SimpleNamespace(trust_risk_decision=[manager]))
            env=dict(TRUSTRISK_METHOD_LABEL='M2',TRUSTRISK_RSU_TRACE=str(folder/'M2_C0_timing.jsonl'),CUDA_LAUNCH_BLOCKING='1')
            with patch.dict(os.environ,env):
                install(agent);self.assertIs(manager.step(),token);agent.step=180;agent._gho_scene.ticks=180;self.assertIs(manager.step(),token)
            rows={
                'applied_control':[dict(step=44,frame=144,computed_provider='METHOD',provider='STAGING',fixed_staging_brake=True),dict(step=180,frame=280,computed_provider='METHOD',provider='METHOD',unchanged_method_object=True)],
                'scene':[dict(frame=144,staging=True),dict(frame=280,staging=False)],
                'timing':[dict(step=44,state='INFERENCE_COMPLETED'),dict(step=180,state='INFERENCE_COMPLETED')]}
            for name,data in rows.items():(folder/('M2_C0_'+name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in data),encoding='utf8')
            result=analyse(folder);self.assertEqual(result['active_calls'],1);self.assertEqual(result['coverage']['staging_calls_excluded'],1);self.assertTrue(result['top_self'])

if __name__=='__main__':unittest.main()
