"""Start the locked historical P26 matrix after both native pilots pass."""

import subprocess
import time
import traceback

from run_pilot import HERE, PREDECESSOR, PREDECESSOR_SERVICE, run_matrix


PILOT_SERVICE = 'v2xverse-p26-native-20261127.service'
STATE = HERE/'full_state.json'
REPORT = HERE/'full_report.json'


def update(stage, **detail):
    run_matrix.save(STATE, dict(stage=stage, updated_at=time.time(), **detail))


def await_pilots():
    update('WAITING_FOR_KEY_SCENARIOS')
    for folder, service in ((PREDECESSOR, PREDECESSOR_SERVICE), (HERE, PILOT_SERVICE)):
        while subprocess.run(['systemctl', '--user', 'is-active', '--quiet', service]).returncode == 0:
            time.sleep(15)
        state = run_matrix.read(folder/'state.json')
        planned = run_matrix.read(folder/'pilot.json')
        if state['stage'] != 'PILOT_COMPLETE' or state['accepted'] is not True:
            update('KEY_SCENARIOS_NOT_ACCEPTED', revision=planned['revision'], pilot_state=state)
            return False
        report = run_matrix.read(folder/'pilot_report.json')
        actual = [[r['case'], r['condition']] for r in report['results']]
        if actual != planned['regression_conditions'] or not all(
            r['collision_events']==0 and not r['offroad_frames'] and not r['overlap_frames']
            and not r['failed_safety_checks'] and (r['safe_full_passage'] or r['safe_hold'])
            for r in report['results']
        ):
            raise ValueError('Pilot evidence does not match the passing schedule')
        for name, digest in planned['sha256'].items():
            if run_matrix.sha(folder/name) != digest:
                raise ValueError('Frozen pilot component changed: '+name)
    return True


def key(row):
    return row['case'], row['condition']


def historical_expectations(schedule):
    passed, holds = set(), set()
    for case, condition in schedule:
        old = run_matrix.read(run_matrix.HISTORICAL/case/condition/'r19/measurement.json')
        if old['task_complete'] and old['task'] and old['task']['task']=='SAFE_HOLD':
            holds.add((case, condition))
        elif old['task_complete'] and old['native_status']=='Completed':
            passed.add((case, condition))
    if len(passed)!=37 or len(holds)!=4:
        raise ValueError('The frozen r19 task definitions did not reproduce 37 passages and 4 holds')
    return passed, holds


def report_results(results, schedule, required_pass, p22_pass, holds, pilot_keys):
    by_key = {key(row): row for row in results}
    passes = {key(row) for row in results if row['safe_full_passage']}
    waits = {key(row) for row in results if row['safe_hold']}
    zero = sum(row['collision_events']==0 for row in results)
    unsafe = sorted(key(row) for row in results
                    if row['collision_events'] or row['offroad_frames'] or row['overlap_frames'])
    evidence_failures = sorted(key(row) for row in results if row['failed_safety_checks'])
    regressions = sorted((by_key.keys() & required_pass)-passes)
    accepted = (len(results)==len(schedule) and len(passes)>37 and zero==46 and waits==holds
                and not unsafe and not evidence_failures and not regressions)
    run_matrix.save(REPORT, dict(method='P26', planned=len(schedule), measured=len(results),
        safe_full_passage=len(passes), zero_collision=zero, prescribed_holds=sorted(waits),
        required_holds=sorted(holds), regressed_passages=regressions, unsafe=unsafe,
        regressed_p22_passages=sorted((by_key.keys() & p22_pass)-passes),
        evidence_failures=evidence_failures, accepted=accepted, pilot_conditions=sorted(pilot_keys),
        results=results))
    return accepted


def main():
    if not await_pilots():
        return
    import carla

    baseline_dir = run_matrix.RUN
    run_matrix.RUN, run_matrix.POLICY = HERE, HERE/'policy'
    locked = run_matrix.frozen_plan()
    schedule = [tuple(cell) for phase in ('paired','recovery') for cell in locked['schedules'][phase]]
    if len(schedule)!=46 or len(set(schedule))!=46:
        raise ValueError('The historical matrix must have 46 distinct conditions')
    required_pass, holds = historical_expectations(schedule)
    p22_pass = set()
    for case, condition in schedule:
        baseline = run_matrix.read(baseline_dir/'cells'/case/condition/'P22_receipt.json')
        if baseline['safe_full_passage']:
            p22_pass.add((case, condition))
    pilot_keys = {key(row) for row in run_matrix.read(HERE/'pilot_report.json')['results']}
    priority = [tuple(cell) for cell in run_matrix.read(PREDECESSOR/'pilot.json')['regression_conditions']]
    order = list(dict.fromkeys(priority+schedule))
    if set(order)!=set(schedule):
        raise ValueError('A priority condition falls outside the locked full matrix')
    client = carla.Client('127.0.0.1', 41000)
    client.set_timeout(80)
    run_matrix.require_empty(client)
    save = run_matrix.save
    run_matrix.save = lambda path, value: save(STATE if path == HERE/'state.json' else path, value)
    results = []
    try:
        for case, condition in order:
            # Existing P26 receipts use the identical policy, runner and input pins.
            result = run_matrix.run_cell(client, case, condition, 'P26')
            results.append(result)
            report_results(results, schedule, required_pass, p22_pass, holds, pilot_keys)
            print(case, condition, result['native_status'], result['collision_events'], flush=True)
    finally:
        run_matrix.save = save
    accepted = report_results(results, schedule, required_pass, p22_pass, holds, pilot_keys)
    update('FULL_REGRESSION_COMPLETE', measured=len(results), accepted=accepted)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        update('NEEDS_DIAGNOSIS', reason=traceback.format_exc())
        raise
