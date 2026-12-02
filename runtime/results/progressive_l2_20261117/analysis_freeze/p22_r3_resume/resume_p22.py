"""Resume the frozen P22 queue after archiving the first R3 infrastructure timeout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from continue_p22 import CHECKS
from p22_resources import cgroup, save

HERE = Path(__file__).resolve().parent
ORIGINAL_FREEZE = 'ca90e224a0fdfc9b86e3068af8971f0ca48c2e63cd08ca0f0feefc649ca88236'
POLICY_IDENTITY = '9296e7d6461812a4ee250a461dabc54d190d0579b183b2bd70c9b39c26f6532f'
FIRST = ['GHO_Q08', 'C1']
RETRY = ['R3A_F01', 'C0']
ARCHIVE = Path('interrupted_attempts/p22/R3A_F01/C0/attempt_01')
ARCHIVE_IDENTITY = '6eddf8e29f7afeefbebbded7d0117d8c6321bdb9c3d4da83a42ea8b319db32ed'
PREVIOUS_PASS = {
    'comparison.json': '005975b1ce56c5d9e7129d2e287636631f6e44ebe31d0337b8b13e85ebf86dbf',
    'host_memory.json': '43a0da4db89afc920136adfc95bb9ff426d5c125ab49df1c106885ae0e0b1102',
    'command.json': '288a4637417efd7140fd9931c4d5aaab6fa9249b6660e82c63380818ea7c1159',
    'run/measurement.json': '674c573ac32d990e4d1dbba5695eb8bdba7b19d5936fb057b1e603f9211274a2',
    'run/field_audit.json': '4487898e4947750e38bfaccfe220c792b215497f447259de412510f01c3becd3',
    'run/development_identity.json': '5cbb0904cb74dab9e29e959224eb374e6627788181cf076f8fa06edba1077b9d',
    'run/evaluator_process.json': '07bb12fdab0b0b258bb0e7716886c6ebe94c6773cfe59d9d4aefba88dbdabbcc',
}
OPERATIONS = ('trial.py', 'p22_resources.py', 'guarded_p22.sh', 'finish_p22.py')
ADDITIONS = ('resume_p22.py', 'trial_native_progress.py',
             'diagnostics/test_p22_native_progress_watchdog.py', 'diagnostics/p22_native_progress_checks.log',
             'diagnostics/test_resume_p22.py')


def read(path):
    return json.loads(path.read_text())


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            result.update(chunk)
    return result.hexdigest()


def require(value, description):
    if not value:
        raise RuntimeError(description)


def verify_hashes(folder, hashes):
    for name, expected in hashes.items():
        require(digest(folder/name) == expected, 'Evidence hash mismatch: ' + str(folder/name))


def verify(root):
    runtime = root.parents[1]
    freeze = root/'analysis_freeze/p22_before_trial'
    require(digest(freeze/'identity.json') == ORIGINAL_FREEZE, 'P22 pre-trial manifest changed')
    originals = read(freeze/'identity.json')
    allowed = {str((root/name).relative_to(runtime)) for name in OPERATIONS}
    for name, expected in originals.items():
        p = Path(name)
        stored = (freeze/'tests'/p.relative_to('experiments/risk_field_decision')
                  if p.name.startswith('test_') and p.parts[0] == 'experiments' else freeze/p.name)
        require(digest(stored) == expected, 'Original frozen file changed: ' + name)
        if name not in allowed:
            require(digest(runtime/p) == expected, 'Working inputs differ from original P22: ' + name)
    policy = root/'policies/p22'
    require(digest(policy/'identity.json') == POLICY_IDENTITY, 'Frozen P22 policy manifest changed')
    verify_hashes(policy, read(policy/'identity.json'))
    progress = read(root/'progress_p22_stopped.json')
    order = read(root/'P22_ORDER.json')['cells']
    require(order[:2] == [FIRST, RETRY] and len(order) == 7 and
            progress.get('revision') == 'p22' and progress.get('status') == 'STOPPED_FOR_DIAGNOSIS'
            and progress.get('passed') == [FIRST] and progress.get('failed') == RETRY and
            progress.get('remaining') == order[1:], 'Archived stop differs from the P22 R3 interruption')
    failed = root/ARCHIVE
    archive_manifest = failed.parent/'attempt_01_metadata/identity.json'
    require(digest(archive_manifest) == ARCHIVE_IDENTITY, 'Original R3 interruption manifest changed')
    archived = read(archive_manifest)
    require(archived['archive_path'] == str(failed) and archived['case_accepted'] is False,
            'Interrupted R3 archive identity differs')
    verify_hashes(failed, archived['files'])
    verify_hashes(Path(archived['external_native_result_root']), archived['external_files'])
    previous = root/'trials/p22'/FIRST[0]/FIRST[1]
    verify_hashes(previous, PREVIOUS_PASS)
    verify_hashes(previous/'run', read(previous/'run/development_identity.json')['sha256'])
    checks = read(previous/'comparison.json')['checks']
    require(CHECKS <= set(checks) and all(v is True for v in checks.values()) and
            read(previous/'host_memory.json')['returncode'] == 0 and
            read(previous/'command.json')['policy_identity'] == read(policy/'identity.json'),
            'The previous GHO pass cannot be reused')
    for case, condition in order[1:]:
        require(not (root/'trials/p22'/case/condition).exists(),
                'Preserve existing trial: ' + case + '/' + condition)
    return order


def run():
    cgroup()
    order = verify(HERE)
    require(read(HERE/'progress.json') == read(HERE/'progress_p22_stopped.json'),
            'Live queue no longer at original R3 stop')
    snapshot = HERE/'analysis_freeze/p22_r3_resume'
    sources = {name: digest(HERE/name) for name in OPERATIONS + ADDITIONS}
    require('OK' in (HERE/'diagnostics/p22_native_progress_checks.log').read_text().splitlines(),
            'Completed watchdog tests are required for resumption')
    snapshot.mkdir(exist_ok=False)
    for name, expected in sources.items():
        destination = snapshot/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(str(HERE/name), str(destination))
        require(digest(destination) == expected, 'Failed to snapshot ' + name)
    save(snapshot/'identity.json', sources)
    current = read(HERE/'CURRENT_WORK.json')
    current.update(status='RUNNING', current_revision='P22 R3 infrastructure retry on original CARLA',
                   native_conditions_completed=1, current=RETRY, remaining=order[1:], failed=None,
                   retry_launch='P22_R3_RESUME_LAUNCH.json', interrupted_native_attempt=str(ARCHIVE),
                   report_driver='p22_r3_resume_report.log')
    save(HERE/'progress.json', dict(revision='p22', status='RUNNING', passed=[FIRST],
                                    remaining=order[1:], current=RETRY))
    save(HERE/'CURRENT_WORK.json', current)
    commands = (
        ('queue', ['continue_p22.py']),
        ('metrics', ['trajectory_metrics.py', '--revision', 'p22', '--watch']),
        ('report', ['finish_p22.py', '--stop-receipt', 'progress_p22_after_r3_retry_stopped.json']),
    )
    env = dict(os.environ, DISPLAY=':1', PATH=str(Path(sys.executable).parent)
               + os.pathsep + os.environ.get('PATH',''))
    children = {}
    for role, (script, *args) in commands:
        with (HERE/('p22_r3_resume_'+role+'.log')).open('x') as log:
            children[role] = subprocess.Popen([sys.executable, '-u', str(HERE/script)] + args,
                stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=env, cwd=str(HERE.parents[1]))
    receipt = dict(revision='p22', reused=[FIRST], fresh=order[1:], interrupted=str(ARCHIVE),
                   interrupted_identity_sha256=ARCHIVE_IDENTITY,
                   original_freeze_sha256=ORIGINAL_FREEZE, policy_identity_sha256=POLICY_IDENTITY,
                   prior_pass_sha256=PREVIOUS_PASS, harness_identity_sha256=digest(snapshot/'identity.json'),
                   pids={role: process.pid for role, process in children.items()})
    save(HERE/'P22_R3_RESUME_LAUNCH.json', receipt)
    codes = [child.wait() for child in children.values()]
    return next((code for code in codes if code), 0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    if parser.parse_args().verify_only:
        print(json.dumps(verify(HERE)))
    else:
        raise SystemExit(run())
