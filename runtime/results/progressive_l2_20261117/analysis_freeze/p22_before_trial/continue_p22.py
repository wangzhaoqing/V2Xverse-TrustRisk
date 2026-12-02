"""Run the predeclared native conditions serially and preserve every receipt."""
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REVISION = 'p22'
CHECKS = {'execution_exit', 'evidence', 'safe', 'task', 'matched', 'bev'}


def read(path):
    return json.loads(path.read_text())


def progress(status, passed, cells, **details):
    record = dict(status=status, revision=REVISION, passed=passed,
                  remaining=[cell for cell in cells if cell not in passed])
    record.update(details)
    updated = HERE/'progress.p22.tmp'
    updated.write_text(json.dumps(record, indent=2))
    updated.replace(HERE/'progress.json')


def await_first_trial(trial):
    # The trial owns both native and postprocessing timeouts. A healthy audit
    # can still be active at the legacy one-hour whole-cell deadline.
    launch = HERE/'P22_LAUNCH.json'
    started = time.monotonic()
    while not (trial/'host_memory.json').is_file():
        if (trial/'failure.json').is_file():
            raise RuntimeError('First native/audit runner recorded a failure')
        if launch.is_file():
            try:
                first_pid = read(launch)['pids']['trial']
            except json.JSONDecodeError:
                first_pid = None
            if first_pid:
                try:
                    command = (Path('/proc')/str(first_pid)/'cmdline').read_bytes().split(b'\x00')
                except FileNotFoundError:
                    command = []
                if str(HERE/'p22_resources.py').encode() not in command and not (trial/'host_memory.json').is_file():
                    raise RuntimeError('First memory guard exited before its resource receipt')
        elif time.monotonic() - started > 120:
            raise RuntimeError('Launch receipt missing for first trial')
        time.sleep(5)
    if read(trial/'host_memory.json').get('returncode') != 0:
        raise RuntimeError('First trial or its memory guard exited unsuccessfully')


def main():
    order = read(HERE/'P22_ORDER.json')
    plan = read(HERE/'plan.json')
    declared = plan['development'] + plan['regressions']
    cells = order['cells']
    if (order['revision'] != REVISION or len(cells) != 7 or
            sorted(cells) != sorted(declared)):
        raise ValueError('Predeclared seven-condition matrix changed')
    passed = []
    for index, cell in enumerate(cells):
        case, condition = cell
        trial = HERE/'trials'/REVISION/case/condition
        try:
            progress('COUNTEREXAMPLE_RETEST_RUNNING' if index == 0 else 'RUNNING',
                     passed, cells, current=cell)
            if index == 0:
                await_first_trial(trial)
            elif not (trial/'comparison.json').exists():
                if trial.exists():
                    raise RuntimeError('Existing incomplete trial: ' + str(trial))
                code = subprocess.call([sys.executable, '-u', str(HERE/'p22_resources.py'),
                                        REVISION, case, condition, '--show-bev'])
                if code:
                    raise RuntimeError('Trial returned {}'.format(code))
            checks = read(trial/'comparison.json')['checks']
            if read(trial/'host_memory.json').get('returncode') != 0:
                raise RuntimeError('Trial or memory guard exited unsuccessfully')
            if not CHECKS.issubset(checks) or not all(v is True for v in checks.values()):
                raise RuntimeError('Comparison failed: ' + repr(checks))
        except (KeyError, OSError, RuntimeError, ValueError) as error:
            progress('STOPPED_FOR_DIAGNOSIS', passed, cells, failed=cell, reason=str(error))
            print(error, flush=True)
            return 4
        passed.append(cell)
    progress('TRIALS_COMPLETE', passed, cells)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
