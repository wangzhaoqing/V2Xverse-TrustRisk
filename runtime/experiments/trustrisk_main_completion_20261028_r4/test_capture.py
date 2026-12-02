import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent/'methods'))
from evaluator_capture import launch
from method_contract import audit_mode


class Tests(unittest.TestCase):
    def test_unbuffered_stdout_survives_logger_with_noop_flush(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out=root/'cell';out.mkdir()
            # Mirrors the evaluator's stdout replacement and no-op flush, with
            # a tiny output that otherwise remains in the underlying buffer.
            code="""import sys,os
class Logger:
    def __init__(self): self.terminal=sys.stdout
    def write(self,s): self.terminal.write(s)
    def flush(self): pass
sys.stdout=Logger()
print('[TrustRisk FrozenBridge] enabled=False, mode=perception')
print('[JuneBridge] enabled=False')
assert os.environ['PYTHONUNBUFFERED']=='1'
"""
            proc,text=launch(root,out,root/'results/new',[sys.executable,'-c',code],dict(os.environ))
            self.assertEqual(proc.returncode,0)
            self.assertTrue(audit_mode(text,'M0')['mode_verified'])
            receipt=json.loads((out/'evaluator_process.json').read_text())
            self.assertEqual(receipt['returncode'],0);self.assertEqual(receipt['status'],'EXITED')

    def test_nonzero_exit_is_saved_before_audit(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out=root/'cell';out.mkdir()
            proc,text=launch(root,out,root/'results/new',[sys.executable,'-c',"raise ValueError('actual failure')"],dict(os.environ))
            self.assertNotEqual(proc.returncode,0)
            self.assertIn('ValueError: actual failure',text)
            self.assertFalse(audit_mode(text,'M0')['mode_verified'])
            self.assertEqual(json.loads((out/'evaluator_process.json').read_text())['returncode'],proc.returncode)

    def test_native_log_copy_preserves_original_and_exposes_wrong_mode(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out=root/'cell';out.mkdir();result=root/'results/new'
            content='2026-10-21 15:49:04  [TrustRisk FrozenBridge] enabled=True, mode=perception\n2026-10-21 15:49:04  [JuneBridge] enabled=False\n2026-10-21 15:49:04  RuntimeError: real error\n'
            code="from pathlib import Path;import sys;p=Path(sys.argv[1]);p.mkdir(parents=True);(p/'log.log').write_text(sys.argv[2])"
            proc,text=launch(root,out,result,[sys.executable,'-c',code,str(result/'image/route/log'),content],dict(os.environ))
            self.assertEqual(proc.returncode,0)
            self.assertFalse(audit_mode(text,'M0')['mode_verified'])
            self.assertIn('\nRuntimeError: real error',text)
            self.assertEqual((out/'native_evaluator_log_0.txt').read_bytes(),(result/'image/route/log/log.log').read_bytes())
            self.assertEqual(len(json.loads((out/'native_log_sources.json').read_text())['files']),1)

    def test_preexisting_result_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out=root/'cell';out.mkdir();result=root/'results/old';result.mkdir(parents=True)
            with self.assertRaises(ValueError):launch(root,out,result,[sys.executable,'-c','pass'],dict(os.environ))
            self.assertFalse((out/'evaluator_process.json').exists())


if __name__=='__main__':unittest.main()
