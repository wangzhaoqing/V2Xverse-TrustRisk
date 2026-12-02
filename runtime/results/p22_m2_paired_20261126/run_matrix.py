"""Run immutable paired native cells and save an evidence-bound comparison."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
EXPERIMENT = ROOT / 'experiments/risk_field_decision'
PREVIOUS = ROOT / 'results/progressive_l2_20261117'
HISTORICAL = ROOT / 'results/field_planning_20261113_r19'
FROZEN = ROOT / 'results/trustrisk_main_completion_r4_20261028_021930/freeze'
POLICY = PREVIOUS / 'policies/p22'
NATIVE_VERSION = '784d9b9f'
sys.path.insert(0, str(EXPERIMENT))
sys.path.insert(1, str(PREVIOUS))
from campaign import read, rows, save, stop_bouts
from compare import summarize
from field_campaign import body_surface, measure
from trial_native_progress import NativeProgress


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def plan():
    original = read(HISTORICAL / 'evaluation_plan.json')
    order = original['development'] + original['validation']
    first = ['CUT_Q01', 'RTV_Q07', 'GHO_Q08']
    cases = first + [case for case in order if case not in first]
    recovery = {'R1A', 'R2A', 'R3A'}
    schedules = {
        'paired': [[case, condition] for case in cases
                   if case.split('_')[0] not in recovery
                   for condition in original['conditions']],
        'recovery': [[case, condition] for case in cases
                      if case.split('_')[0] in recovery
                      for condition in original['conditions']],
    }
    assert len(schedules['paired']) == 32 and len(schedules['recovery']) == 14
    files = [HISTORICAL/'evaluation_plan.json', HISTORICAL/'report_r19_all.json',
             POLICY/'identity.json', FROZEN/'runtime/CASE_MANIFEST.json',
             FROZEN/'runtime/run_method_cell.py', EXPERIMENT/'run_cell.py',
             EXPERIMENT/'progressive_audit.py', EXPERIMENT/'field_campaign.py',
             ROOT/'simulation/leaderboard/team_code/trustrisk/multilevel_decision.py',
             ROOT/'simulation/leaderboard/team_code/pnp_infer_action_e2e.py']
    pins = {str(path.relative_to(ROOT)): sha(path) for path in files}
    return dict(port=41000, carla_build=NATIVE_VERSION, map='Town05', schedules=schedules,
                reference_safe_passages=37, frozen_sha256=pins)


def frozen_plan():
    path = RUN/'plan.json'
    expected = plan()
    if not path.exists():
        save(path, expected)
    locked = read(path)
    if locked != expected:
        raise RuntimeError('Frozen campaign inputs changed')
    for name, digest in read(POLICY/'identity.json').items():
        if sha(POLICY/name) != digest:
            raise RuntimeError('P22 policy changed: ' + name)
    return locked


def require_empty(client):
    if client.get_client_version() != NATIVE_VERSION or client.get_server_version() != NATIVE_VERSION:
        raise RuntimeError('Invalid CARLA server or client build')
    actors = client.get_world().get_actors()
    if any(actor.type_id.startswith(('vehicle.', 'walker.', 'sensor.')) for actor in actors):
        raise RuntimeError('CARLA still has actors. Check for another client or an incomplete shutdown.')


def run_subprocess(command, folder, condition, method):
    # Independent idle-output watchdog. Do not terminate a healthy long P22 run.
    watch = NativeProgress(folder/('M2_'+condition+'_scene.jsonl'), folder/'evaluator.log',
                           stall_timeout=1200, shutdown_grace=45)
    environment = dict(os.environ, FAST_EVAL='1', CUDA_LAUNCH_BLOCKING='0',
                       PATH=str(Path(sys.executable).parent)+os.pathsep+os.environ.get('PATH',''),
                       OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
    with (folder.parent/(folder.name+'.log')).open('x') as log:
        child = subprocess.Popen(command, cwd=str(ROOT), env=environment,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while True:
                try:
                    return child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    receipt = folder/'evaluator_process.json'
                    if receipt.exists():
                        try:
                            native = read(receipt)
                        except ValueError:
                            native = {}
                        if native.get('status') == 'EXITED':
                            if time.time()-receipt.stat().st_mtime > 7200:
                                raise TimeoutError('Two-hour audit deadline expired for ' + method)
                            continue
                    watch.remaining(time.monotonic())
        finally:
            if child.poll() is None:
                from signal import SIGTERM, SIGKILL
                os.killpg(child.pid, SIGTERM)
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, SIGKILL)
                    child.wait(timeout=10)


def normalize(folder, world, method, case, condition, returncode):
    if method == 'M2':
        endpoint = folder/'formal_endpoint.json'
        if returncode != 0 or not endpoint.exists():
            failed = folder/'cell_failure.txt'
            detail = failed.read_text().splitlines()[-1] if failed.exists() else 'no terminal receipt'
            raise RuntimeError('Frozen M2 runner exit {}: {}'.format(returncode, detail))
        report = summarize(folder)
        if not report['checks'].get('frozen_runtime_checks'):
            raise RuntimeError('Frozen M2 runtime checks failed')
        ep = read(folder/'formal_endpoint.json')
        if not ep.get('endpoint_complete'):
            raise RuntimeError('Native M2 terminal evidence incomplete')
        report['physical_offroad'] = body_surface(folder, world.get_map())
        report['task'] = None
    else:
        report = read(folder/'measurement.json')
        if report['field_audit_sha256'] != sha(folder/'field_audit.json') or returncode not in (0, 2, 3):
            raise RuntimeError('P22 runner evidence missing, exit {}'.format(returncode))
        ident = read(folder/'development_identity.json')
        if Path(ident['policy_directory']) != POLICY or ident.get('field_planner') is not True:
            raise RuntimeError('P22 staged identity did not match the campaign')
    checks = report['checks']
    core = ('evaluator_exit', 'method_inputs_and_controls', 'native_route_record')
    if not all(checks.get(key) is True for key in core):
        raise RuntimeError('Missing native terminal, control or renderer evidence')
    prefix = 'M2_'+condition
    state = read(folder/(prefix+'_scene_end.json'))
    reason = (state.get('terminal') or {}).get('reason') or ''
    if str(reason).startswith('INVALID_'):
        raise RuntimeError('Invalid scenario terminal: ' + reason)
    if (report['case'], report['condition']) != (case, condition):
        raise RuntimeError('Staged case or delay label differs')
    scene = rows(folder/(prefix+'_scene.jsonl'))
    bouts = stop_bouts(scene)
    if not scene or not any(not row['staging'] for row in scene):
        raise RuntimeError('No active driving samples')
    # Collisions and overlap are outcomes, never ground for excluding a case.
    events = sum(report['collisions'].values())
    complete = report['native_status']=='Completed' and report['route_pct']>=99.99
    safe = not events and report['overlap_frames']==0 and not report['physical_offroad']
    evidence_failures = sorted(name for name, ok in checks.items()
                               if ok is not True and name != 'overlap_free')
    identity = {key:report[key] for key in ('site_sha256','route_sha256','model_hashes')}
    historical = read(HISTORICAL/case/condition/'r19/measurement.json')
    for key in ('site_sha256','route_sha256','model_hashes'):
        if identity[key] != historical[key]:
            raise RuntimeError('Identity mismatch vs historical matrix: ' + key)
    task = report.get('task') or {}
    task_allows_passage = not task or (task.get('task')!='SAFE_HOLD'
                                      and task.get('prescribed_task_completed') is True)
    return dict(method=method, case=case, condition=condition, identity=identity,
                native_status=report['native_status'], route_pct=report['route_pct'],
                native_full_passage=complete, safe_full_passage=bool(complete and safe and task_allows_passage and not evidence_failures),
                safe_hold=bool(safe and not evidence_failures and task.get('task')=='SAFE_HOLD'
                               and task.get('prescribed_task_completed')),
                collision_events=events, collision_by_type=report['collisions'],
                overlap_frames=report['overlap_frames'],
                offroad_frames=len({r['frame'] for r in report['physical_offroad']}),
                stop_s=report['stationary_after_staging_s'], stop_count=len(bouts),
                game_s=report['game_s'], wall_s=report['wall_s'],
                failed_safety_checks=evidence_failures, returncode=returncode,
                source=str(folder.relative_to(RUN)),
                data_sha256={'native_execution':sha(folder/'evaluator_process.json'),
                             'trajectory':sha(folder/(prefix+'_scene.jsonl'))})


def recover_completed_p22(folder, world, case, condition):
    """Continue offline verification of a completed native trial, with no sim ticks."""
    from bounded_p22_audit import bounded_rejected_proofs
    native = read(folder/'evaluator_process.json')
    assert native['status']=='EXITED' and native['returncode']==0
    assert native['stdout_sha256']==sha(folder/'evaluator.log')
    recordings = list((folder/'carla_recording').glob('*.log'))
    assert any(f.stat().st_size for f in recordings)
    prefix = 'M2_'+condition
    road_map = world.get_map()
    assert hashlib.sha256(road_map.to_opendrive().encode()).hexdigest() == sha(
        folder/'Town05_geometry.xodr')
    ident = read(folder/'development_identity.json')
    assert ident['runner_sha256']==sha(EXPERIMENT/'run_cell.py')
    assert Path(ident['policy_directory'])==POLICY
    assert (folder/(prefix+'_scene_end.json')).exists()
    results = sorted(Path(native['result_root']).rglob('results.json'))
    native_records = [r for f in results for r in read(f)['_checkpoint']['records']]
    assert len(native_records)==1
    files = (list(folder.glob('*.jsonl')) + results + recordings +
             [folder/name for name in ('evaluator.log','evaluator_process.json',
                                        'site.json','navigation_route.json',
                                        'development_identity.json','Town05_geometry.xodr',
                                        prefix+'_scene_end.json')])
    original = {str(f):sha(f) for f in files}
    path = folder/'audit_recovery.json'
    evidence = dict(status='AUDITING_COMPLETED_NATIVE_RECORD', case=case, condition=condition,
                    native_status=native_records[0]['status'], native_simulation_repeated=False,
                    raw_sha256=original, frozen_auditor_sha256=sha(EXPERIMENT/'progressive_audit.py'),
                    audit_wrapper_sha256=sha(RUN/'bounded_p22_audit.py'))
    save(path,evidence)
    with bounded_rejected_proofs():
        summary = summarize(folder)
    report = measure(folder,road_map,summary=summary)
    assert {str(f):sha(f) for f in files} == original
    audit = folder/'field_audit.json'
    if audit.exists():
        assert read(audit)==json.loads(json.dumps(summary)), 'Existing partial audit differs from the new reconstruction'
    else:
        save(audit,summary)
    report['field_audit_sha256'] = sha(audit)
    save(folder/'measurement.json',report)
    save(path,dict(evidence,status='AUDIT_COMPLETE',inputs_reverified=True,
                   field_audit_sha256=sha(audit)))
    return 2 if not all(summary['checks'].values()) else (
        3 if summary['native_status']!='Completed' or any(summary['collisions'].values()) else 0)


def run_cell(client, case, condition, method):
    parent = RUN/'cells'/case/condition
    parent.mkdir(parents=True, exist_ok=True)
    receipt = parent/(method+'_receipt.json')
    if receipt.exists():
        return read(receipt)
    attempts = {int(path.name.rsplit('_',1)[1]):path for path in parent.glob(method+'_attempt_*')
                if path.is_dir() and path.name.rsplit('_',1)[1].isdigit()}
    require_empty(client)
    if method=='P22' and attempts:
        latest=attempts[max(attempts)]
        native=latest/'evaluator_process.json'
        if native.is_file() and (latest/('M2_'+condition+'_scene_end.json')).is_file():
            launched=read(native)
            if launched['status']=='EXITED' and launched['returncode']==0:
                save(RUN/'state.json', dict(stage='RECOVERING_AUDIT',case=case,condition=condition,
                           method=method,folder=str(latest),updated_at=time.time()))
                world=client.get_world()
                if (latest/'measurement.json').is_file():
                    measured=read(latest/'measurement.json')
                    code=2 if not all(measured['checks'].values()) else (
                        3 if measured['native_status']!='Completed' or any(measured['collisions'].values()) else 0)
                else:
                    code=recover_completed_p22(latest,world,case,condition)
                result=normalize(latest,world,method,case,condition,code)
                save(receipt,result)
                return result
    folder = parent/(method+'_attempt_'+str(max(attempts,default=0)+1))
    world = client.load_world('Town05')
    source = FROZEN/'cases'/(case+'.json')
    command = ['bash', str(ROOT/'scripts/with_legacy_paths.sh'), sys.executable, '-u']
    if method == 'M2':
        command += [str(FROZEN/'runtime/run_method_cell.py'), '--root', str(ROOT),
                    '--site', str(source), '--method', 'M2']
    else:
        command += [str(RUN/'bounded_p22_audit.py'), '--l2-field','--no-field-window',
                    '--measure-field','--policy-dir',str(POLICY),'--case',case]
        if case.startswith('R3A_'):
            command.append('--adaptive-bypass')
    command += ['--port','41000','--condition',condition,'--out',str(folder)]
    save(parent/(folder.name+'_launch.json'), dict(argv=command, method=method, start=time.time()))
    save(RUN/'state.json', dict(stage='RUNNING',case=case,condition=condition,method=method,
                               folder=str(folder), updated_at=time.time()))
    code = run_subprocess(command, folder, condition, method)
    result = normalize(folder, world, method, case, condition, code)
    save(receipt, result)
    return result


def collect(locked):
    pairs, results = [], []
    for case,condition in locked['schedules']['paired'] + locked['schedules']['recovery']:
        directory = RUN/'cells'/case/condition
        left, right = directory/'M2_receipt.json', directory/'P22_receipt.json'
        a = read(left) if left.exists() else None
        b = read(right) if right.exists() else None
        if b:
            results.append(b)
        if a and b:
            if a['identity'] != b['identity']:
                raise RuntimeError('Baseline and P22 identities diverged')
            pairs.append(dict(case=case,condition=condition,M2=a,P22=b))
    complete_pairs = [p for p in pairs if all(p[m]['safe_full_passage'] for m in ('M2','P22'))]
    stats = {}
    for m in ('M2', 'P22'):
        arms = [p[m] for p in pairs]
        selected = [p[m] for p in complete_pairs]
        stats[m] = dict(zero_collision=sum(a['collision_events']==0 for a in arms),
                        collisions=sum(a['collision_events'] for a in arms),
                        native_full_passage=sum(a['native_full_passage'] for a in arms),
                        safe_full_passage=sum(a['safe_full_passage'] for a in arms),
                        paired_stop_s=sum(a['stop_s'] for a in selected),
                        paired_stop_median_s=statistics.median(a['stop_s'] for a in selected) if selected else None,
                        paired_stop_count=sum(a['stop_count'] for a in selected),
                        paired_game_s=sum(a['game_s'] for a in selected))
    report = dict(planned_pairs=len(locked['schedules']['paired']), measured_pairs=len(pairs),
                  common_safe_passages=len(complete_pairs), results=stats, pairs=pairs,
                  p22_historical_matrix=dict(measured=len(results), planned=46,
                      safe_full_passage=sum(b['safe_full_passage'] for b in results),
                      zero_collision=sum(b['collision_events']==0 for b in results),
                      safe_hold=sum(b['safe_hold'] for b in results),
                      failures=[b for b in results if not b['safe_full_passage'] and not b['safe_hold']]))
    save(RUN/'report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('paired', 'recovery'), required=True)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    locked = frozen_plan()
    import carla
    client = carla.Client('127.0.0.1', 41000)
    client.set_timeout(80)
    queue = locked['schedules'][args.phase]
    for case,condition in queue[:args.limit]:
        try:
            for method in ('M2','P22') if args.phase=='paired' else ('P22',):
                result = run_cell(client, case, condition, method)
                print(case, condition, method, result['native_status'], result['collision_events'], flush=True)
            collect(locked)
        except Exception:
            save(RUN/'state.json', dict(stage='NEEDS_DIAGNOSIS',phase=args.phase,case=case,
                                       condition=condition,reason=traceback.format_exc(),updated_at=time.time()))
            raise
    aggregate = collect(locked)
    save(RUN/'state.json',dict(stage=args.phase.upper()+'_COMPLETE' if len(queue[:args.limit])==len(queue)
                              else 'PILOT_COMPLETE', measured_pairs=aggregate['measured_pairs'],
                              measured_p22=aggregate['p22_historical_matrix']['measured'], updated_at=time.time()))


if __name__ == '__main__':
    main()
