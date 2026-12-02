"""Report and enforce paired efficiency and safety gates."""
import json
import math
from pathlib import Path
import sys
import numpy as np
from compare import rows, read


def encounter(folder, condition):
    """Secondary offline diagnostics. Never imported into the driving agent."""
    scene = rows(folder/('M2_'+condition+'_scene.jsonl'))
    active = [r for r in scene if r['active'] and not r['staging']]
    drive = [r for r in scene if not r['staging']]
    speed = np.array([r['ego']['speed'] for r in drive])
    dt = np.diff([r['t'] for r in drive])
    acceleration = np.diff(speed) / dt
    distance = [np.hypot(r['ego']['x']-r['target']['x'], r['ego']['y']-r['target']['y']) for r in active]
    from shapely.geometry import Polygon
    def body(s):
        cs,sn=math.cos(math.radians(s['yaw'])),math.sin(math.radians(s['yaw']))
        return Polygon([(s['x']+x*cs-y*sn,s['y']+x*sn+y*cs) for x,y in
            ((-s['ex'],-s['ey']),(s['ex'],-s['ey']),(s['ex'],s['ey']),(-s['ex'],s['ey']))])
    gaps=[body(r['ego']).distance(body(r['target'])) for r in active]
    return dict(target_active_s=len(active)*.05,
                target_motion_commanded=any(r['target_motion_commanded'] for r in active),
                min_active_center_distance_m=min(distance) if distance else None,
                min_active_body_gap_m=min(gaps) if gaps else None,
                abs_accel_p95=float(np.percentile(np.abs(acceleration),95)))


def assess(folder):
    pair = read(folder / 'comparison.json')
    a,b = pair['baseline'],pair['research']
    progress = rows(folder/'route_progress.jsonl')
    field = rows(folder/'risk_decisions.jsonl')
    controls = {r['step']: r for r in rows(folder/('M2_'+b['condition']+'_applied_control.jsonl'))}
    native = read(folder/'evaluator_process.json')
    record, = [r for f in Path(native['result_root']).rglob('results.json')
               for r in read(f)['_checkpoint']['records']]
    # Frozen record copies include the aggregate (empty) and per-ego record.
    dev_case = folder.name.split('_C')[0]
    root = Path(__file__).resolve().parents[2]
    baseline = root/'results'/'trustrisk_main_completion_r4_20261028_021930'/'formal_main'/(dev_case+'_M2_'+b['condition'])
    if (dev_case,b['condition'])==('GHO_Q03','C0'):
        baseline=root/'results/local_m2_20261105_224754'
    ref, = [r for f in baseline.glob('evaluator_diagnostic_*.json') for r in read(f)['_checkpoint']['records']]
    infractions = {k:len(v) for k,v in record['infractions'].items()}
    active=[r for r in progress if r['final']=='public_progress+bounded_progress'
            and controls[r['step']]['provider']=='METHOD']
    files = ('risk_field.py','live_policy.py','planning.py','route_progress.py','risk_field_agent.py')
    if (folder/'single_source.py').exists():files+=('single_source.py',)
    initial = read(folder.parent/'GHO_Q03_C0'/'development_identity.json')['sha256']
    staged = read(folder/'development_identity.json')['sha256']
    ea,eb=encounter(baseline,b['condition']),encounter(folder,b['condition'])
    ga,gb=ea['min_active_body_gap_m'],eb['min_active_body_gap_m']
    checks=dict(same_policy=all(initial[k]==staged[k] for k in files),
                telemetry=all(b['checks'].values()) and all(a['checks'].values()),
                decisions=[r['step'] for r in progress]==[r['step'] for r in field],
                progress_authority=all(r['gate']=='clear' and r['ready'] and r['confirmed']>=3
                    for r in progress if r['proposed']=='public_progress+bounded_progress' and r['original']!=r['proposed']),
                completed=b['native_status']=='Completed' and b['route_pct']==100,
                collisions=not any(b['collisions'].values()),
                candidate_zero_infractions=not any(infractions.values()),
                candidate_zero_overlap=b['overlap_frames']==0,
                no_new_close_pass=not (ga is not None and gb is not None and ga>=.5 and gb<.5),
                other_infractions=all(n<=len(ref['infractions'][k]) for k,n in infractions.items()),
                no_added_overlap=b['overlap_frames']<=a['overlap_frames'],
                elapsed=b['game_s']<a['game_s'])
    if (folder/'shadow_progress.jsonl').exists():
        checks['shadow_authority']=all(r['ready'] and r['confirmed']>=3 and r['gate']=='clear'
            for r in rows(folder/'shadow_progress.jsonl') if r['kind']=='POOL' and r['appended'])
    if (folder/'single_source.py').exists():
        audit=rows(folder/'single_source_audit.jsonl')
        checks['single_head_exact']=bool(audit) and all(all(r['equal'].values()) for r in audit)
    return dict(checks=checks,passed=all(checks.values()),baseline_s=a['game_s'],optimized_s=b['game_s'],
                saved_s=a['game_s']-b['game_s'],stationary_s=b['stationary_after_staging_s'],
                baseline_stationary_s=a['stationary_after_staging_s'], new_candidate_applied=len(active),
                extra_policy_p95_ms=float(np.percentile([r['ms'] for r in progress],95)),
                baseline_encounter=ea,candidate_encounter=eb,
                infractions=infractions)


if __name__=='__main__':
    folder=Path(sys.argv[1])
    result=assess(folder)
    (folder/'acceptance.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
    sys.exit(0 if result['passed'] else 1)
