"""Exercise retry orchestration in disposable directories, without CARLA."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN))
import resume_p22 as resume
import continue_p22 as queue


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


class ResumeTests(unittest.TestCase):
    def test_completed_gho_is_reused_and_only_six_fresh_trials_start(self):
        cells = resume.read(CAMPAIGN/'P22_ORDER.json')['cells']
        with tempfile.TemporaryDirectory() as temp:
            r = Path(temp)
            write(r/'P22_ORDER.json', dict(revision='p22', cells=cells))
            write(r/'plan.json', dict(development=cells[:2], regressions=cells[2:]))
            def end(cell):
                trial = r/'trials/p22'/cell[0]/cell[1]
                write(trial/'host_memory.json', dict(returncode=0))
                write(trial/'comparison.json', dict(checks={k:True for k in queue.CHECKS}))
            end(cells[0])
            calls = []
            def native(args):
                cell = args[-3:-1]
                calls.append(cell)
                end(cell)
                return 0
            with patch.object(queue, 'HERE', r), patch.object(subprocess, 'call', side_effect=native):
                self.assertEqual(queue.main(), 0)
            self.assertEqual(calls, cells[1:])
            self.assertEqual(resume.read(r/'progress.json')['passed'], cells)

    def test_previous_and_next_stop_have_separate_receipts(self):
        with tempfile.TemporaryDirectory() as temp:
            r = Path(temp)
            previous = dict(revision='p22', status='STOPPED_FOR_DIAGNOSIS', passed=[resume.FIRST],
                            failed=resume.RETRY, remaining=[resume.RETRY])
            write(r/'progress_p22_stopped.json', previous)
            next_stop = dict(previous, failed=['RTV_Q08','C0'], passed=[resume.FIRST,resume.RETRY])
            write(r/'progress.json', next_stop)
            write(r/'CURRENT_WORK.json', dict(order='P22_ORDER.json'))
            code = subprocess.call([sys.executable, str(CAMPAIGN/'finish_p22.py'), '--root', str(r),
                              '--stop-receipt', 'progress_p22_after_r3_retry_stopped.json'],
                              stdout=subprocess.DEVNULL)
            self.assertEqual(code, 4)
            self.assertEqual(resume.read(r/'progress_p22_stopped.json'), previous)
            self.assertEqual(resume.read(r/'progress_p22_after_r3_retry_stopped.json'), next_stop)

    def test_competing_existing_trial_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            r = Path(temp)
            cells = resume.read(CAMPAIGN/'P22_ORDER.json')['cells']
            write(r/'P22_ORDER.json', dict(revision='p22', cells=cells))
            write(r/'plan.json', dict(development=cells[:2], regressions=cells[2:]))
            first = r/'trials/p22'/cells[0][0]/cells[0][1]
            write(first/'host_memory.json', {'returncode':0})
            write(first/'comparison.json', {'checks':{k:True for k in queue.CHECKS}})
            (r/'trials/p22'/cells[1][0]/cells[1][1]).mkdir(parents=True)
            with patch.object(queue, 'HERE', r), patch.object(subprocess, 'call') as spawn:
                self.assertEqual(queue.main(), 4)
                spawn.assert_not_called()
            self.assertEqual(resume.read(r/'progress.json')['failed'], cells[1])


if __name__ == '__main__':
    unittest.main()
