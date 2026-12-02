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
from field_campaign import snapshot, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('revision')
    args = parser.parse_args()
    revision = args.revision
    if not revision.startswith('p') or not revision[1:].isdigit():
        parser.error('Revision must be p followed by digits')
    order = HERE/(revision.upper()+'_ORDER.json')
    declaration = json.loads(order.read_text())
    cells = declaration['cells']
    check_log = HERE/(revision+'_final_checks.log')
    assert '\nOK\n' in check_log.read_text(), 'Completed passing checks required'
    assert not (HERE/'trials'/revision).exists(), 'Preserve existing native trials'
    assert (HERE/('continue_'+revision+'.py')).is_file()
    source = ROOT/'experiments/risk_field_decision/variants/progressive_l2'
    supervisor = HERE/('finish_'+revision+'.py')
    if revision == 'p22':
        from p22_resources import cgroup
        cgroup()
        plan = json.loads((HERE/'plan.json').read_text())
        assert (declaration.get('revision') == revision and len(cells) == 7 and
                cells[0] == ['GHO_Q08', 'C1'] and
                sorted(cells) == sorted(plan['development'] + plan['regressions']))
        assert supervisor.is_file() and (HERE/'P21_REJECTED.json').is_file()
        manifest = json.loads((source/'policy_manifest.json').read_text())
        assert manifest.get('longitudinal_response_contract') == 'held_command_with_previous_throttle_carryover_v1'
        assert check_log.read_text().splitlines().count('OK') >= 2, 'Both code and report validation required'
        replay_script = HERE/'diagnostics/p22_carryover_replay.py'
        replay = json.loads(replay_script.with_suffix('.json').read_text())
        assert replay['script_sha256'] == hashlib.sha256(replay_script.read_bytes()).hexdigest()
        assert replay['model_sha256'] == hashlib.sha256((source/'l2_field/execution_prefix.py').read_bytes()).hexdigest()
    client = carla.Client('127.0.0.1', 41000)
    client.set_timeout(80)
    assert client.get_client_version() == client.get_server_version() == '784d9b9f'
    assert not any(actor.type_id.startswith(('vehicle.', 'walker.', 'sensor.'))
                   for actor in client.get_world().get_actors()), 'Original server is busy'
    identity = snapshot(source, HERE/'policies'/revision)
    if revision == 'p22':
        assert len(identity) == declaration['source_policy_count'] == 36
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
                 'default_smoke.py','prepare_release_docs.py','check_release_parser.py',
                 supervisor.name):
        path=HERE/name
        if path.is_file():files.append(path)
    if revision == 'p22':
        files.extend([HERE/'p22_resources.py', HERE/'guarded_p22.sh', HERE/'P21_REJECTED.json'])
        for basename in ('p21_gho_q08_prefix_cause','p22_carryover_replay'):
            files.extend(HERE/'diagnostics'/(basename+suffix) for suffix in ('.py','.json'))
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
    save(HERE/'progress.json',dict(
        status='COUNTEREXAMPLE_RETEST_RUNNING', revision=revision,
        passed=[], remaining=cells))
    if revision == 'p22':
        current = json.loads((HERE/'CURRENT_WORK.json').read_text())
        if current.get('r3_result') and current.get('order') == 'P21_ORDER.json':
            current['prior_p21_r3_result'] = current['r3_result']
        for key in ('recovery','recovery_launch','r3_result','failed','report_error'):
            current.pop(key, None)
        current.update(task='R3 corridor and GHO_Q08/C1 first-command response regression',
            current_revision='P22 original-CARLA seven-condition regression',
            order=order.name, previous_attempt='P21_REJECTED.json', launch='P22_LAUNCH.json',
            policy='policies/p22/identity.json', checks=check_log.name,
            counterexample=declaration['failed_predecessor_measurement'],
            native_conditions_completed=0,status='COUNTEREXAMPLE_RETEST_RUNNING',
            remaining=cells,current=cells[0],report_driver='p22_report_driver.log')
        save(HERE/'CURRENT_WORK.json',current)
    env = dict(os.environ, PATH=str(Path(sys.executable).parent)+os.pathsep+
               os.environ.get('PATH', ''), DISPLAY=':1')

    children = []

    def start(script, arguments, log_name):
        with (HERE/log_name).open('x') as log:
            process = subprocess.Popen([sys.executable, '-u', str(HERE/script)]+arguments,
                cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL, stdout=log,
                stderr=log, start_new_session=True, close_fds=True)
            children.append(process)
            return process.pid

    case, condition = cells[0]
    runner = 'p22_resources.py' if revision == 'p22' else 'trial.py'
    pids = dict(trial=start(runner, [revision, case, condition, '--show-bev'],
                            revision+'_first_driver.log'),
                queue=start('continue_'+revision+'.py', [], revision+'_queue_driver.log'),
                metrics=start('trajectory_metrics.py', ['--revision', revision, '--watch'],
                              revision+'_trajectory_metrics.log'))
    if supervisor.is_file():
        pids['report'] = start(supervisor.name, [], revision+'_report_driver.log')
    with (HERE/(revision.upper()+'_LAUNCH.json')).open('x') as file:
        json.dump(dict(pids=pids, policy_count=len(identity),
                       check_log=str(check_log), analysis_freeze=str(freeze)), file, indent=2)
    print(json.dumps(pids))
    if revision == 'p22':
        # systemd normally terminates a service's entire cgroup as soon as its
        # main process exits. Keep ownership through the report/last watcher.
        codes = [process.wait() for process in children]
        return next((code for code in codes if code), 0)


if __name__ == '__main__':
    raise SystemExit(main())
