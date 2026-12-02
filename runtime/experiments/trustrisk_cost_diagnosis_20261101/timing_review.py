"""Join timing calls to actual applied-control/scene phases, including long start delays."""
import math
from pathlib import Path
from artifact_io import read, rows, sha, verify, write
from decision_timing import summarize

FROZEN_AGENT = '655cfde8a12fafc8cda30007c6b6e8f5f91319f187b118e53786299068def42e'


def select_samples(raw, controls, scene, completed):
    by_frame = {r['frame']: r for r in scene}
    if len(by_frame) != len(scene): raise ValueError('Duplicate scene frames')
    method = [r for r in controls if r.get('computed_provider') == 'METHOD']
    by_step = {r['step']: r for r in method}
    if len(by_step) != len(method): raise ValueError('Duplicate computed method controls')
    calls = {r['context']['step']: r for r in raw}
    if len(calls) != len(raw): raise ValueError('Duplicate decision timer calls')
    done = [r for r in completed if r.get('state') == 'INFERENCE_COMPLETED']
    if len(done) != len({r['step'] for r in done}) or set(calls) != set(by_step) or set(calls) != {r['step'] for r in done}:
        raise ValueError('Full timer/control/inference step coverage differs')
    selected = []; staging = []; disagreements = []
    for record in raw:
        step = record['context']['step']; control = by_step[step]
        row = by_frame.get(control['frame'])
        if row is None: raise ValueError('Timer control has no exact scene frame')
        if record.get('status') != 'RETURNED' or record['context'].get('cuda_launch_blocking') != '1' or record['context'].get('manager_index') != 0:
            raise ValueError('Decision failure or changed measurement context')
        ms = record.get('wall_ms')
        if not isinstance(ms, (float, int)) or not math.isfinite(ms) or ms < 0 or record.get('budget_ms') != 200. or record.get('deadline_missed') != (ms > 200.):
            raise ValueError('Invalid raw wall-clock/deadline record')
        if control['provider'] == 'STAGING' and row.get('staging') is True:
            if not control.get('fixed_staging_brake'): raise ValueError('Unexplained staging control replacement')
            staging.append(step)
        elif control['provider'] == 'METHOD' and row.get('staging') is False:
            if not control.get('unchanged_method_object'): raise ValueError('Active returned method object replaced')
            selected.append(record)
        else: raise ValueError('Actual scene/control phase disagrees')
        actual_staging = row['staging']
        if record['context'].get('staging') != actual_staging: disagreements.append(step)
    if not selected: raise ValueError('No actual nonstaging decision samples')
    return selected, dict(full_calls=len(raw), active_calls=len(selected), staging_calls_excluded=len(staging),
        raw_context_phase_disagreement_steps=disagreements,
        phase_basis='Same-frame scene.staging and actual control.provider; raw ticks<=40 context retained unchanged',
        full_step_coverage_verified=True)


def analyse_cell(folder, job):
    folder = Path(folder); prefix = job['method']+'_C0'
    checks = read(folder/'runtime_checks.json')
    if not checks['checks'] or not all(checks['checks'].values()) or checks['failed']: raise ValueError('Cell runtime checks failed')
    verify(folder, read(folder/'staged_lock.json'))
    receipt = read(folder/'TIMING_AGENT_DERIVATION.json')
    if receipt['normalized_frozen_agent_sha256'] != FROZEN_AGENT or receipt['actual_agent_sha256'] != sha(folder/'tr_rsu_agent.py'):
        raise ValueError('Timing agent identity mismatch')
    text = (folder/'tr_rsu_agent.py').read_text(encoding='utf8')
    import hashlib
    marker = '        timing_runtime.install(self)\n'
    if not text.startswith('import timing_runtime\n') or text.count(marker) != 1 or hashlib.sha256(text[len('import timing_runtime\n'):].replace(marker, '').encode('utf8')).hexdigest() != FROZEN_AGENT:
        raise ValueError('Timing-only agent normalization differs')
    if sha(folder/'site.json') != job['case_sha256']: raise ValueError('Frozen scenario changed')
    endpoint = read(folder/'formal_endpoint.json'); completion = read(folder/'prescribed_completion.json')
    if not endpoint['endpoint_complete'] or endpoint['errors'] or completion['errors']: raise ValueError('Incomplete original endpoint')
    raw = rows(folder/(prefix+'_decision_timing.jsonl'))
    selected, coverage = select_samples(raw, rows(folder/(prefix+'_applied_control.jsonl')), rows(folder/(prefix+'_scene.jsonl')), rows(folder/(prefix+'_timing.jsonl')))
    return dict(job=job, timing=summarize(selected), coverage=coverage, staging_calls_excluded=coverage['staging_calls_excluded'],
        endpoint=endpoint, completion=completion, samples=selected, timing_agent=receipt)


def import_prior(prior, helper):
    prior = Path(prior).resolve(); helper = Path(helper)
    verify(prior, read(helper/'PRIOR_PROFILE_PINS.json'))
    manifest = read(prior/'EVIDENCE.sha256.json'); omitted = set(read(prior/'BUNDLE_SCOPE.json')['excluded_raw_point_files'])
    if not all(n in manifest and '_native_points/' in n and n.endswith('.npz') for n in omitted): raise ValueError('Unexpected declared omission')
    for name, digest in manifest.items():
        path = (prior/name).resolve()
        if prior not in path.parents: raise ValueError('Unsafe prior path')
        if not path.exists() and name in omitted: continue
        if not path.is_file() or sha(path) != digest: raise ValueError('Changed prior evidence: '+name)
    plan = read(prior/'PROFILE_PLAN.json'); attempts = read(prior/'attempts.json'); summary = read(prior/'SUMMARY.json')
    if summary['attempted'] != 5 or summary['completed'] != 4 or summary['error'] != "ValueError('Decision timing coverage differs from actual nonstaging method returns')":
        raise ValueError('Unexpected prior interruption; requires a new audit')
    if [a['job_id'] for a in attempts] != [j['job_id'] for j in plan['jobs'][:5]] or not all(a['sealed'] and a['returncode'] == 0 for a in attempts):
        raise ValueError('Prior five cells did not complete successfully')
    records = []
    for attempt, job in zip(attempts, plan['jobs'][:5]):
        folder = prior/job['job_id']
        for name, digest in attempt['files'].items():
            if manifest[job['job_id']+'/'+name] != digest: raise ValueError('Attempt/global seal differs')
        if manifest[job['job_id']+'.log'] != sha(prior/(job['job_id']+'.log')): raise ValueError('Launcher log differs')
        value = analyse_cell(folder, job); value['source'] = 'IMPORTED_PRIOR_NO_RERUN'; records.append(value)
    old = read(prior/'RESULTS.json')
    for before, after in zip(old, records):
        for key in ['job', 'timing', 'staging_calls_excluded', 'endpoint', 'completion', 'samples', 'timing_agent']:
            if before[key] != after[key]: raise ValueError('Previously accepted four cells changed: '+key)
    return plan, records


def aggregate(records):
    return [dict(method=m, completed_cells=sum(r['job']['method'] == m for r in records),
        pooled_calls=summarize([s for r in records if r['job']['method'] == m for s in r['samples']]),
        scope='Call-weighted observed subset of planned ten-cell engineering profile; not whole-stack latency or50-instance population guarantee') for m in ['M1', 'M2']]
