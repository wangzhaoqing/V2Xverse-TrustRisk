"""Ten separately labelled engineering timing cells, no old results overwritten."""
import argparse
import os
import subprocess
import sys
import traceback
from pathlib import Path
from artifact_io import read, write, sha, verify, rows
from profile_core import build_runtime, select_jobs
from decision_timing import summarize

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(); p.add_argument('--root', required=True); p.add_argument('--origin-run', required=True); p.add_argument('--out', required=True)
    p.add_argument('--port', type=int, default=41000); p.add_argument('--execute', action='store_true'); p.add_argument('--exclusive-world', action='store_true'); a = p.parse_args()
    verify(HERE, read(HERE/'MANIFEST.sha256.json'))
    origin = Path(a.origin_run).resolve(); root = Path(a.root).resolve(); out = Path(a.out).resolve()
    verify(origin, read(HERE/'PARENT_BINDING.json')['origin_pins'])
    freeze = origin/'freeze'; qualification = read(freeze/'MAIN_QUALIFICATION.json'); verify(freeze, qualification['evidence_files'])
    matrix = read(freeze/qualification['matrix_file']); matrix = matrix['jobs'] if isinstance(matrix, dict) else matrix
    jobs = select_jobs(matrix)
    if not(a.execute and a.exclusive_world):
        print('Plan only:10 separate timing cells, five first-declared BOUNDARY instances x M1/M2 at C0. No CARLA connection.');print([j['job_id'] for j in jobs]);return
    out.mkdir(parents=True, exist_ok=False); runtime = build_runtime(freeze/'runtime', out/'timing_runtime', HERE)
    sys.path.insert(0, str(runtime)); from run_check import snapshot
    from world_session import Session
    from suite_io import archive, files
    initial = snapshot(root); attempts = []; results = []; error = None
    write(out/'PROFILE_PLAN.json', dict(jobs=jobs, selection='First BOUNDARY per family in frozen matrix order; no method outcomes used',
        budget_ms=200., old_runs_repeated_as_formal=0, timing_only=True, formal_outcomes_replaced=False,
        generalization='Ten engineering trajectories, not full50-instance timing coverage or end-to-end real-time proof'))
    try:
        with Session(a.port) as world:
            for job in jobs:
                world.idle(); folder = out/job['job_id']; print('Decision timing '+job['job_id'], flush=True)
                command = [sys.executable, str(runtime/'run_method_cell.py'), '--root', str(root), '--out', str(folder), '--site', str(freeze/job['case_file']),
                    '--method', job['method'], '--condition', 'C0', '--m1-id', 'T0', '--port', str(a.port)]
                att = dict(job_id=job['job_id'], sealed=False); attempts.append(att); write(out/'attempts.json', attempts)
                env = {k: v for k, v in os.environ.items() if not k.startswith(('TRUSTRISK_', 'JUNE_'))}; env.pop('LD_LIBRARY_PATH', None); env['PYTHONUNBUFFERED'] = '1'
                with (out/(job['job_id']+'.log')).open('x', encoding='utf8') as log: proc = subprocess.run(command, cwd=str(root), env=env, stdout=log, stderr=subprocess.STDOUT)
                att.update(sealed=True, returncode=proc.returncode, files=files(folder)); write(out/'attempts.json', attempts)
                if proc.returncode != 0: raise RuntimeError('Timing cell failed; evidence retained, no retry: '+job['job_id'])
                prefix = job['method']+'_C0'; raw = rows(folder/(prefix+'_decision_timing.jsonl'))
                if any(r['context']['cuda_launch_blocking'] != '1' for r in raw): raise ValueError('Timing environment changed')
                if any(r['status'] != 'RETURNED' for r in raw): raise ValueError('Decision exception recorded')
                active = [r for r in raw if not r['context']['staging']]
                applied = rows(folder/(prefix+'_applied_control.jsonl'))
                scene = rows(folder/(prefix+'_scene.jsonl')); scene_by = {r['frame']: r for r in scene}
                expected_steps = {r['step'] for r in applied if r.get('computed_provider') == 'METHOD' and r['frame'] in scene_by and not scene_by[r['frame']].get('staging')}
                if {r['context']['step'] for r in active} != expected_steps or len(active) != len(expected_steps): raise ValueError('Decision timing coverage differs from actual nonstaging method returns')
                checks = read(folder/'runtime_checks.json')
                if not all(checks['checks'].values()) or checks['failed']: raise ValueError('Shared runtime checks failed')
                results.append(dict(job=job, timing=summarize(active), staging_calls_excluded=len(raw)-len(active),
                    endpoint=read(folder/'formal_endpoint.json'), completion=read(folder/'prescribed_completion.json'),
                    samples=active, timing_agent=read(folder/'TIMING_AGENT_DERIVATION.json')))
                write(out/'RESULTS.json', results); world.idle()
        if snapshot(root) != initial: raise ValueError('Original source/model changed')
        verify(freeze, qualification['evidence_files'])
    except Exception as exc:
        error = repr(exc); (out/'failure.txt').write_text(traceback.format_exc(), encoding='utf8')
    finally:
        aggregate = []
        for method in ['M1', 'M2']:
            group = [r for r in results if r['job']['method'] == method]
            aggregate.append(dict(method=method, completed_cells=len(group), pooled_calls=summarize([s for r in group for s in r['samples']]),
                caution='Call-weighted engineering sample; per-family/cell results retained; not a population timing guarantee'))
        write(out/'SUMMARY.json', dict(scope='DEDICATED_DECISION_TIMING_ENGINEERING_ONLY', planned=10, attempted=len(attempts), completed=len(results), error=error,
            pending=10-len(attempts), automatic_retries=0, original_formal_runs_modified=0, original_source_modified=False,
            aggregate=aggregate, full_stack_latency_measured=False, freeze_thresholds_retuned=False))
        print(str(archive(out)), flush=True)
    if error: raise SystemExit(2)


if __name__ == '__main__': main()
