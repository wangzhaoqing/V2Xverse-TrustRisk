"""Run the P26 junction pilot after the P25 native results are sealed."""

from pathlib import Path
import subprocess
import sys
import time
import traceback


HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent / 'p22_m2_paired_20261126'
PREDECESSOR = HERE.parent / 'p25_terminal_centering_20261127'
PREDECESSOR_SERVICE = 'v2xverse-p25-native-20261127.service'
sys.path.insert(0, str(BASELINE))
import run_matrix


def state(stage, **values):
    run_matrix.save(HERE/'state.json', dict(stage=stage, updated_at=time.time(), **values))


def wait_for_predecessor():
    state('WAITING_FOR_P25')
    planned = len(run_matrix.read(PREDECESSOR/'pilot.json')['regression_conditions'])
    while True:
        prior = run_matrix.read(PREDECESSOR/'state.json')
        status = subprocess.run(['systemctl', '--user', 'is-active', '--quiet', PREDECESSOR_SERVICE],
                                check=False).returncode
        if status != 0:
            if prior['stage'] != 'PILOT_COMPLETE' or prior['measured'] != planned:
                raise RuntimeError('P25 stopped before all native conditions were recorded')
            return
        time.sleep(30)


def main():
    import carla

    if run_matrix.read(BASELINE/'state.json')['stage'] != 'RECOVERY_COMPLETE':
        raise RuntimeError('The frozen P22 matrix is incomplete')
    pilot = run_matrix.read(HERE/'pilot.json')
    for name, digest in pilot['sha256'].items():
        if run_matrix.sha(HERE/name) != digest:
            raise RuntimeError('P26 pilot input changed: ' + name)
    if run_matrix.sha(PREDECESSOR/'policy/identity.json') != pilot['p25_identity_sha256']:
        raise RuntimeError('The P25 predecessor identity changed')
    run_matrix.RUN = HERE
    run_matrix.POLICY = HERE/'policy'
    locked = run_matrix.frozen_plan()
    chosen = [tuple(case) for case in pilot['regression_conditions']]
    permitted = {tuple(case) for queue in locked['schedules'].values() for case in queue}
    if len(set(chosen)) != len(chosen) or not set(chosen) <= permitted:
        raise RuntimeError('The P26 pilot differs from the locked campaign conditions')
    wait_for_predecessor()
    client = carla.Client('127.0.0.1', 41000)
    client.set_timeout(80)
    run_matrix.require_empty(client)
    results = []
    for case, condition in chosen:
        try:
            result = run_matrix.run_cell(client, case, condition, 'P26')
        except Exception:
            state('NEEDS_DIAGNOSIS', case=case, condition=condition, reason=traceback.format_exc())
            raise
        results.append(result)
        run_matrix.save(HERE/'pilot_report.json',
            dict(method='P26', planned=len(chosen), measured=len(results), results=results))
        print(case, condition, result['native_status'], 'passage', result['safe_full_passage'],
            'hold', result['safe_hold'], 'collisions', result['collision_events'],
            'failed_checks', result['failed_safety_checks'], flush=True)
    accepted = all(result['collision_events']==0 and (result['safe_full_passage'] or result['safe_hold'])
                   for result in results)
    state('PILOT_COMPLETE', accepted=accepted, measured=len(results))
    return 0 if accepted else 2


if __name__ == '__main__':
    sys.exit(main())
