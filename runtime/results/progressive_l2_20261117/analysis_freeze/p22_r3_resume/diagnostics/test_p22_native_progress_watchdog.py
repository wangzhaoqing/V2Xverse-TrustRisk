"""Exercise native and offline timeout transitions without starting CARLA."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trial_native_progress import NativeProgress


# trial.py is also the CLI and starts its native scenario at module scope.
def wait_function(clock):
    source = ROOT/'trial.py'
    tree = ast.parse(source.read_text())
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'wait_for_runner']
    namespace = dict(time=clock, json=json, os=os, subprocess=subprocess)
    exec(compile(tree, str(source), 'exec'), namespace)
    return namespace['wait_for_runner']


class Clock:
    def __init__(self):
        self.elapsed = 0

    def monotonic(self):
        return self.elapsed

    def time(self):
        return 500 + self.elapsed


class Runner:
    def __init__(self, folder, clock, events, done, code):
        self.folder = folder
        self.clock = clock
        self.events = list(events)
        self.done = done
        self.code = code

    def wait(self, timeout):
        end = min(self.clock.elapsed + timeout, self.done)
        while self.events and self.events[0][0] <= end:
            stamp, name, data = self.events.pop(0)
            path = self.folder/name
            with path.open('wb' if name == 'receipt' else 'ab') as stream:
                stream.write(data)
            os.utime(str(path), (500 + stamp, 500 + stamp))
        self.clock.elapsed = end
        if end >= self.done:
            return self.code
        raise subprocess.TimeoutExpired('synthetic evaluator', timeout)


def frame(stamp, number):
    return stamp, 'scene', json.dumps(dict(frame=number)).encode() + b'\n'


EXITED = b'{"status":"EXITED","returncode":0}'
WATCHDOG = b'Watchdog exception - Timeout of 599.0 seconds occured\n'


class WatchdogTests(unittest.TestCase):
    def simulate(self, events, done=100, code=0, watchdog=True):
        clock = self.clock = Clock()
        with tempfile.TemporaryDirectory() as directory, patch('trial_native_progress.time', clock):
            folder = Path(directory)
            monitor = NativeProgress(folder/'scene', folder/'log', stall_timeout=5, shutdown_grace=3)
            proc = Runner(folder, clock, events, done, code)
            return wait_function(clock)(proc, folder/'receipt', native_timeout=14,
                                        audit_timeout=8, progress=monitor if watchdog else None)

    def test_sustained_advance_and_separate_audit(self):
        events = [frame(1, 80), frame(4, 81), frame(8, 82), frame(12, 83), (13, 'receipt', EXITED)]
        self.assertEqual(self.simulate(events, done=20), 0)

    def test_native_absolute_cap_even_if_renewed(self):
        with self.assertRaisesRegex(TimeoutError, 'exceeded 14s'):
            self.simulate([frame(stamp, stamp) for stamp in range(1, 15)])
        self.assertEqual(self.clock.elapsed, 14)

    def test_only_complete_increasing_frames_renew_stall_budget(self):
        with self.assertRaisesRegex(TimeoutError, 'last frame 12'):
            self.simulate([frame(1, 12), frame(3, 12), frame(4, 5), (5, 'scene', b'{"frame":13'),
                           (6, 'log', b'planner still running\n')])
        self.assertEqual(self.clock.elapsed, 7)

    def test_partial_frame_retried_on_next_poll(self):
        self.assertEqual(self.simulate([(3, 'scene', b'{"frame":'), (4.5, 'scene', b'78}\n'),
                                       (8, 'receipt', EXITED)], done=12), 0)

    def test_stalled_startup(self):
        with self.assertRaisesRegex(TimeoutError, 'last frame None'):
            self.simulate([(2, 'scene', b'malformed\n'), (4, 'log', b'model loaded\n')])
        self.assertEqual(self.clock.elapsed, 5)

    def test_internal_watchdog_allows_shutdown_then_fails(self):
        with self.assertRaisesRegex(TimeoutError, 'logged its watchdog'):
            self.simulate([frame(2, 22), (2, 'log', WATCHDOG), (3, 'log', WATCHDOG)])
        self.assertEqual(self.clock.elapsed, 5)

    def test_watchdog_superseded_by_actual_recovery(self):
        self.assertEqual(self.simulate([frame(2, 42), (2, 'log', WATCHDOG), frame(4, 43),
                                       (8, 'receipt', EXITED)], done=12), 0)

    def test_exit_receipt_starts_offline_clock_even_during_watchdog_grace(self):
        events = [frame(1, 99), (2, 'log', WATCHDOG), (4.5, 'receipt', EXITED)]
        with self.assertRaisesRegex(TimeoutError, 'Offline field audit exceeded 8s'):
            self.simulate(events)
        self.assertEqual(self.clock.elapsed, 12.5)

    def test_old_revision_keeps_original_absolute_budget(self):
        with self.assertRaisesRegex(TimeoutError, 'exceeded 14s'):
            self.simulate([(2, 'log', WATCHDOG)], watchdog=False)
        self.assertEqual(self.clock.elapsed, 14)

    def test_real_subprocess_reads_incremental_markers_and_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            child = ('import json,pathlib,sys,time; root=pathlib.Path(sys.argv[1]); '
                     '(root/"scene").write_text(\'{"frame":9}\\n\'); '
                     '(root/"receipt").write_text(json.dumps({"status":"EXITED","returncode":0})); '
                     'time.sleep(0.2)')
            proc = subprocess.Popen([sys.executable, '-c', child, str(folder)])
            try:
                self.assertEqual(wait_function(time)(proc, folder/'receipt', native_timeout=5, audit_timeout=3,
                                    progress=NativeProgress(folder/'scene', folder/'log')), 0)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()


if __name__ == '__main__':
    unittest.main(verbosity=2)
