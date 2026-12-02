"""Run a separately frozen P24 pilot against the project's native CARLA server."""
import json
from pathlib import Path
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
BASELINE_CAMPAIGN = HERE.parent / 'p22_m2_paired_20261126'
sys.path.insert(0, str(BASELINE_CAMPAIGN))
import run_matrix


def main():
    import carla

    if run_matrix.read(BASELINE_CAMPAIGN/'state.json')['stage'] != 'RECOVERY_COMPLETE':
        raise RuntimeError('Finish the frozen P22 campaign before acquiring the simulator')
    predecessor = HERE.parent/'p23_pedestrian_yield_20261127'
    prior_state = run_matrix.read(predecessor/'state.json')
    if prior_state['stage'] != 'PILOT_COMPLETE' or not prior_state['accepted']:
        raise RuntimeError('The P23 predecessor pilot is incomplete')
    baseline = run_matrix.read(BASELINE_CAMPAIGN/'report.json')
    if baseline['p22_historical_matrix']['measured'] != 46:
        raise RuntimeError('The frozen P22 comparator is incomplete')
    run_matrix.RUN = HERE
    run_matrix.POLICY = HERE/'policy'
    locked = run_matrix.frozen_plan()
    pilot = run_matrix.read(HERE/'pilot.json')
    if run_matrix.sha(HERE/'policy/identity.json') != pilot['policy_identity_sha256']:
        raise RuntimeError('The pilot policy identity no longer matches')
    if run_matrix.sha(HERE/'rtv_bootstrap_witness.json') != pilot['calibration_receipt_sha256']:
        raise RuntimeError('The archived calibration witness differs from the pilot declaration')
    chosen = [tuple(case) for case in pilot['regression_conditions']]
    cases = {tuple(c) for schedule in locked['schedules'].values() for c in schedule}
    if len(set(chosen)) != len(chosen) or not set(chosen) <= cases:
        raise RuntimeError('Pilot conditions differ from the locked campaign')

    client = carla.Client('127.0.0.1', 41000)
    client.set_timeout(80)
    run_matrix.require_empty(client)
    results = []
    for case, condition in chosen:
        try:
            receipt = run_matrix.run_cell(client, case, condition, 'P24')
        except Exception:
            run_matrix.save(HERE/'state.json',dict(stage='NEEDS_DIAGNOSIS', case=case,
                condition=condition, reason=traceback.format_exc(), updated_at=time.time()))
            raise
        results.append(receipt)
        run_matrix.save(HERE/'pilot_report.json', dict(method='P24', planned=len(chosen),
            measured=len(results), results=results))
        print(case, condition, receipt['native_status'], 'passage', receipt['safe_full_passage'],
              'hold', receipt['safe_hold'], 'collisions', receipt['collision_events'],
              'failed_checks', receipt['failed_safety_checks'], flush=True)
    accepted = all(result['collision_events']==0 and (result['safe_full_passage'] or result['safe_hold'])
                   for result in results)
    run_matrix.save(HERE/'state.json', dict(stage='PILOT_COMPLETE', accepted=accepted,
        measured=len(results), updated_at=time.time()))
    return 0 if accepted else 2


if __name__ == '__main__':
    sys.exit(main())
