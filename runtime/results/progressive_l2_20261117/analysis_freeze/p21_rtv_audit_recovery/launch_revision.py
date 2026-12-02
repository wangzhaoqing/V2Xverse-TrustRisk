"""Freeze a checked revision and launch its fresh original-CARLA native queue.

Never overwrites a trial or resumes an incomplete one. Each revision requires
its own declared order and completed check log. The queue stops on a failure.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import carla

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'experiments/risk_field_decision'))
from field_campaign import snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('revision')
    args = parser.parse_args()
    revision = args.revision
    if not revision.startswith('p') or not revision[1:].isdigit():
        parser.error('Revision must be p followed by digits')
    order = HERE/(revision.upper()+'_ORDER.json')
    cells = json.loads(order.read_text())['cells']
    check_log = HERE/(revision+'_final_checks.log')
    assert '\nOK\n' in check_log.read_text(), 'Completed passing checks required'
    assert not (HERE/'trials'/revision).exists(), 'Preserve existing native trials'
    assert (HERE/('continue_'+revision+'.py')).is_file()
    client = carla.Client('127.0.0.1', 41000)
    client.set_timeout(80)
    assert client.get_client_version() == client.get_server_version() == '784d9b9f'
    assert not any(actor.type_id.startswith(('vehicle.', 'walker.', 'sensor.'))
                   for actor in client.get_world().get_actors()), 'Original server is busy'
    source = ROOT/'experiments/risk_field_decision/variants/progressive_l2'
    identity = snapshot(source, HERE/'policies'/revision)
    assert all(hashlib.sha256((source/name).read_bytes()).hexdigest() == digest
               for name, digest in identity.items())
    parent = ROOT/'simulation/leaderboard/team_code/trustrisk/multilevel_decision.py'
    assert hashlib.sha256(parent.read_bytes()).hexdigest() == \
        'd3c4e777a20a897cd6031db34cb331784267a506bb4f726a70d145708603f2ac'
    freeze = HERE/'analysis_freeze'/(revision+'_before_trial')
    freeze.mkdir(parents=True, exist_ok=False)
    files = [ROOT/'experiments/risk_field_decision'/name for name in
             ('progressive_audit.py', 'compare.py', 'field_campaign.py', 'observed_surface.py',
              'run_cell.py', 'run_checks.sh')] + [order, check_log, Path(__file__).resolve()]
    for name in ('trial.py','trial_result.py','continue_'+revision+'.py','trajectory_metrics.py',
                 'report_trials.py','test_report_trials.py','compare_'+revision+'_p12.py',
                 'default_smoke.py','prepare_release_docs.py','check_release_parser.py'):
        path=HERE/name
        if path.is_file():files.append(path)
    files.append(ROOT/'experiments/risk_field_decision/bev/audit_capture.py')
    manifest = {}
    for path in files:
        shutil.copyfile(str(path), str(freeze/path.name))
        manifest[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    research = ROOT/'experiments/risk_field_decision'
    tests = (list(research.glob('test_*.py'))+
             list((research/'l2_field').glob('test_*.py'))+
             list((research/'bev').glob('test_*.py')))
    for path in tests:
        saved = freeze/'tests'/path.relative_to(research)
        saved.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(str(path), str(saved))
        manifest[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (freeze/'identity.json').write_text(json.dumps(manifest, indent=2))
    (HERE/'progress.json').write_text(json.dumps(dict(
        status='COUNTEREXAMPLE_RETEST_RUNNING', revision=revision,
        passed=[], remaining=cells), indent=2))
    env = dict(os.environ, PATH=str(Path(sys.executable).parent)+os.pathsep+
               os.environ.get('PATH', ''), DISPLAY=':1')

    def start(script, arguments, log_name):
        with (HERE/log_name).open('x') as log:
            return subprocess.Popen([sys.executable, '-u', str(HERE/script)]+arguments,
                cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL, stdout=log,
                stderr=log, start_new_session=True, close_fds=True).pid

    case, condition = cells[0]
    pids = dict(trial=start('trial.py', [revision, case, condition, '--show-bev'],
                            revision+'_first_driver.log'),
                queue=start('continue_'+revision+'.py', [], revision+'_queue_driver.log'),
                metrics=start('trajectory_metrics.py', ['--revision', revision, '--watch'],
                              revision+'_trajectory_metrics.log'))
    with (HERE/(revision.upper()+'_LAUNCH.json')).open('x') as file:
        json.dump(dict(pids=pids, policy_count=len(identity),
                       check_log=str(check_log), analysis_freeze=str(freeze)), file, indent=2)
    print(json.dumps(pids))


if __name__ == '__main__':
    main()
