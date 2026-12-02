"""Promote the accepted field planner and exercise its implicit native entry point."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from p22_resources import available, CAP, DESKTOP_RESERVE, save
from prepare_release_docs import require_release_efficiency

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]/'experiments/risk_field_decision'
RECOVERY = HERE/'analysis_freeze/p22_r2_junction_reaudit/recovery.json'
BACKUP = HERE/'analysis_freeze/p22_default_promotion'


def read(path):
    return json.loads(path.read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def state(**updates):
    path = HERE/'CURRENT_WORK.json'
    current = read(path)
    if current['order'] != 'P22_ORDER.json':
        raise ValueError('A different regression has taken ownership')
    current.update(updates)
    save(path, current)


def next_runner(before):
    source = before.decode('utf-8')
    edits = [
        ("p.add_argument('--policy-dir', type=Path, default=HERE,",
         "p.add_argument('--policy-dir', type=Path, default=None,"),
        ("help='Immutable policy snapshot for a multi-cell campaign'",
         "help='Select an explicit policy directory for this evaluation'"),
        ("    policy_manifest=read(a.policy_dir/",
         "    if a.policy_dir is None:\n"
         "        a.policy_dir = HERE/'variants/progressive_l2' if a.field_planner else HERE\n"
         "    a.policy_dir = a.policy_dir.resolve()\n"
         "    policy_manifest=read(a.policy_dir/"),
        ("dict(variant=variant_name,\n", "dict(variant=variant_name, policy_directory=str(a.policy_dir),\n"),
    ]
    for original, updated in edits:
        if source.count(original) != 1:
            raise ValueError('Unexpected evaluator source near '+original)
        source = source.replace(original, updated)
    compile(source, str(RESEARCH/'run_cell.py'), 'exec')
    return source.encode()


def replace_bytes(path, data):
    temp = path.with_suffix(path.suffix+'.p22.tmp')
    with temp.open('xb') as stream:
        stream.write(data)
    shutil.copymode(str(path), str(temp))
    os.replace(str(temp), str(path))


def wait_for_recovery():
    while True:
        status = read(RECOVERY).get('status') if RECOVERY.is_file() else None
        if status == 'RELEASE_SMOKE_PENDING':
            return
        active = subprocess.run(['systemctl','--user','is-active','--quiet',
                                 'v2xverse-p22-r2-audit.service']).returncode == 0
        if status == 'FAILED' or not active:
            # The worker publishes its final receipt immediately before exit.
            if RECOVERY.is_file() and read(RECOVERY).get('status') == 'RELEASE_SMOKE_PENDING':
                return
            raise RuntimeError('R2 recovery did not complete')
        time.sleep(10)


def main():
    wait_for_recovery()
    require_release_efficiency('p22', HERE/'report_p22.json')
    if read(HERE/'report_p22.json')['status'] != 'TARGETED_REGRESSION_PASSED':
        raise ValueError('Missing complete seven-condition report')
    policy = HERE/'policies/p22/identity.json'
    variant = RESEARCH/'variants/progressive_l2'
    runner = RESEARCH/'run_cell.py'
    identity = variant/'identity.json'
    sources = read(policy)
    if len(sources)!=36 or any(digest((variant/name).read_bytes())!=value for name,value in sources.items()):
        raise ValueError('Working policy differs from frozen P22')
    old_runner, old_identity = runner.read_bytes(), identity.read_bytes()
    if old_runner != (HERE/'analysis_freeze/p22_before_trial/run_cell.py').read_bytes():
        raise ValueError('Working evaluator changed since regression')
    proposed, pinned_identity = next_runner(old_runner), policy.read_bytes()
    state(status='DEFAULT_SMOKE_QUEUED', current=['GHO_Q09','C1'], native_conditions_completed=7,
          failed=None, remaining=[])
    while available() < CAP + DESKTOP_RESERVE:
        time.sleep(15)
    BACKUP.mkdir(exist_ok=False)
    for target in (runner, identity, Path(__file__), HERE/'default_smoke.py'):
        shutil.copy2(str(target), str(BACKUP/target.name))
    if runner.read_bytes()!=old_runner or identity.read_bytes()!=old_identity:
        raise ValueError('Working files changed while waiting for memory')
    try:
        replace_bytes(runner, proposed)
        replace_bytes(identity, pinned_identity)
        state(status='DEFAULT_SMOKE_RUNNING', current_revision='P22 seven conditions accepted; checking implicit GHO_Q09/C1 command')
        with (BACKUP/'parser.json').open('x') as out:
            subprocess.run([sys.executable, str(HERE/'check_release_parser.py'),
                            '--expected-default','progressive'], stdout=out, check=True)
        subprocess.run([sys.executable, '-u', str(HERE/'default_smoke.py'), 'p22'], check=True)
        checks = read(HERE/'release/p22/validation.json')
        if checks['status']!='PASSED' or not all(checks['checks'].values()):
            raise ValueError('Implicit default entry did not pass')
    except BaseException:
        if runner.read_bytes()==proposed:
            replace_bytes(runner, old_runner)
        if identity.read_bytes()==pinned_identity:
            replace_bytes(identity, old_identity)
        state(status='DEFAULT_SMOKE_FAILED', default_policy='r19', candidate_default_changed=False)
        raise
    state(status='DOCUMENTATION_REVIEW_PENDING', default_policy='p22', candidate_default_changed=True,
          current=None, current_revision='P22 native regression, efficiency and implicit default command passed',
          default_validation='release/p22/validation.json')
    subprocess.run([sys.executable,str(HERE/'prepare_release_docs.py'),'--revision','p22','--final',
                    '--report-json',str(HERE/'report_p22.json'),'--report-md',str(HERE/'report_p22.md'),
                    '--release-receipt',str(HERE/'release/p22/validation.json')], check=True)


if __name__ == '__main__':
    main()
