"""Mirror the queue state and assemble P22 evidence after the seventh pass."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
parser.add_argument('--stop-receipt', choices=('progress_p22_stopped.json',
                    'progress_p22_after_r3_retry_stopped.json'), default='progress_p22_stopped.json')
args = parser.parse_args()
root = args.root.resolve()
revision = 'p22'


def read(path):
    return json.loads(path.read_text())


def write_new_identical(destination, content):
    if destination.exists():
        if destination.read_bytes() != content:
            raise RuntimeError('Preserving different archived result ' + str(destination))
        return
    with destination.open('xb') as stream:
        stream.write(content)


def state(**changed):
    path = root/'CURRENT_WORK.json'
    data = read(path)
    if data.get('order') != 'P22_ORDER.json':
        raise RuntimeError('CURRENT_WORK does not point to P22')
    data.update(changed)
    temp = root/'CURRENT_WORK.p22.tmp'
    temp.write_text(json.dumps(data, indent=2)+'\n')
    temp.replace(path)


def invoke(name, *flags):
    subprocess.run([sys.executable, str(root/name)] + list(flags), cwd=str(root), check=True)


def main():
    prior = None
    while True:
        progress = read(root/'progress.json')
        if progress.get('revision') != revision:
            raise RuntimeError('Active regression revision changed')
        if progress != prior:
            print(progress, flush=True)
            state(status=progress['status'], native_conditions_completed=len(progress['passed']),
                  remaining=progress['remaining'], failed=progress.get('failed'),
                  current=progress.get('current'))
            prior = progress
        if progress['status'] == 'STOPPED_FOR_DIAGNOSIS':
            write_new_identical(root/args.stop_receipt, (root/'progress.json').read_bytes())
            return 4
        if progress['status'] == 'TRIALS_COMPLETE':
            break
        time.sleep(10)
    # The detached metrics watcher can expire at six hours. The one-shot rebuild
    # uses exactly the same actual traces, does not drive the simulator, and is
    # only necessary when its seven-condition report is still incomplete.
    metric = root/'trajectory_metrics_p22.json'
    if not metric.is_file() or read(metric)['summary']['paired_safe_full_route_conditions'] != 6:
        # Give the live watcher a polling interval to publish its final report.
        time.sleep(25)
        if not metric.is_file() or read(metric)['summary']['paired_safe_full_route_conditions'] != 6:
            invoke('trajectory_metrics.py', '--revision', revision)
    invoke('report_trials.py', '--revision', revision)
    for ext in ('md', 'json'):
        write_new_identical(root/('report_p22.'+ext), (root/('report.'+ext)).read_bytes())
    comparison = root/'p22_vs_p12.json'
    if not comparison.exists():
        result = subprocess.run([sys.executable, str(root/'compare_p22_p12.py'), '--revision', revision],
                                cwd=str(root))
        if result.returncode not in (0, 3):
            result.check_returncode()
    details = read(comparison)
    if details['revision'] != revision or details['safety']['status'] != 'FORMAL_ALL_SEVEN_PASSED':
        raise RuntimeError('Comparison identity/safety status does not match final observations')
    if details['efficiency']['status'] != 'PASSED':
        state(status='EFFICIENCY_FAILED', current_revision='P22 efficiency comparison failed',
              comparison=comparison.name)
        return 3
    state(status='RELEASE_SMOKE_PENDING', current_revision='P22 seven native conditions and efficiency gates passed; verify default smoke',
          comparison=comparison.name)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (KeyError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        if (root/'CURRENT_WORK.json').exists() and read(root/'CURRENT_WORK.json').get('order') == 'P22_ORDER.json':
            state(status='REPORT_STOPPED_FOR_DIAGNOSIS', report_error=str(error))
        raise
