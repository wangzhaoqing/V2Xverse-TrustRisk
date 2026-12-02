import ast
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

TRIAL = Path('/home/wangzhaoqing/V2Xverse/runtime/results/progressive_l2_20261117/trial.py')
tree = ast.parse(TRIAL.read_text())
tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
ns = dict(os=os, json=json, time=time, signal=signal, subprocess=subprocess)
exec(compile(tree, str(TRIAL), 'exec'), ns)


class Clock:
    def __init__(self):
        self.elapsed = 0

    def time(self):
        return 500 + self.elapsed

    def monotonic(self):
        return 100 + self.elapsed


class Process:
    def __init__(self, receipt, clock, stages, done, code):
        self.path = receipt
        self.clock = clock
        self.stages = list(stages)
        self.done = done
        self.code = code

    def wait(self, timeout):
        end = min(self.clock.elapsed + timeout, self.done)
        while self.stages and self.stages[0][0] <= end:
            t, text = self.stages.pop(0)
            self.path.write_text(text)
            os.utime(str(self.path), (500 + t, 500 + t))
        self.clock.elapsed = end
        if end >= self.done:
            return self.code
        raise subprocess.TimeoutExpired('mock runner', timeout)


class Watchdog(unittest.TestCase):
    def run_case(self, stages=(), done=100, code=0, legacy=False):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'evaluator_process.json'
            self.clock = Clock()
            proc = Process(path, self.clock, stages, done, code)
            with patch.dict(ns, time=self.clock):
                return ns['wait_for_runner'](proc, None if legacy else path, 10, 7)

    def test_slow_audit_finishes_after_native_budget(self):
        stages = [(1, '{"status":"STARTED","returncode":null}'),
                  (4, '{"status":"EX'), (9.5, '{"status":"EXITED","returncode":0}')]
        self.assertEqual(self.run_case(stages, done=16), 0)
        self.assertEqual(self.clock.elapsed, 16)

    def test_audit_expires_from_write_time(self):
        with self.assertRaisesRegex(TimeoutError, 'Offline field audit'):
            self.run_case([(9.5, '{"status":"EXITED","returncode":0}')])
        self.assertEqual(self.clock.elapsed, 16.5)

    def test_native_deadline_applies_to_missing_incomplete_or_started_receipts(self):
        for text in [None, '{', '{"status":"STARTED","returncode":null}',
                     '{"status":"EXITED","returncode":null}']:
            with self.subTest(text=text), self.assertRaisesRegex(TimeoutError, 'Native evaluator'):
                self.run_case([(3, text)] if text is not None else [])
            self.assertEqual(self.clock.elapsed, 10)

    def test_quick_native_failure_propagates_runner_exit_code(self):
        self.assertEqual(self.run_case(done=3, code=17), 17)

    def test_legacy_single_deadline(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            self.run_case(legacy=True)
        self.assertEqual(self.clock.elapsed, 10)

    def test_sigterm_resistant_descendant_killed_after_leader_exits(self):
        # Reap the orphan within this test process on Linux.
        self.assertEqual(ctypes.CDLL(None).prctl(36, 1, 0, 0, 0), 0)
        with tempfile.TemporaryDirectory() as directory:
            ready = Path(directory)/'ready'
            descendant = 'import os, signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); open(sys.argv[1], "w").write(str(os.getpid())); time.sleep(30)'
            parent = 'import subprocess, sys; subprocess.Popen([sys.executable, "-c", sys.argv[1], sys.argv[2]])'
            runner = subprocess.Popen([sys.executable, '-c', parent, descendant, str(ready)], start_new_session=True)
            try:
                runner.wait(timeout=3)
                end = time.monotonic() + 3
                while not (ready.exists() and ready.read_text()) and time.monotonic() < end:
                    time.sleep(.02)
                child_pid = int(ready.read_text())
                ns['stop_process_group'](runner)
                _, status = os.waitpid(child_pid, 0)
                self.assertTrue(os.WIFSIGNALED(status))
                self.assertEqual(os.WTERMSIG(status), signal.SIGKILL)
            finally:
                try:
                    os.killpg(runner.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


if __name__ == '__main__':
    unittest.main(verbosity=2)
