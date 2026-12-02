"""Join independent native sensor, prediction, controller and vehicle records by decision step."""
from collections import Counter
import hashlib
import json

import numpy as np


def verify(result, folder, identity, done, timing, controls, speed):
    def read(name):
        with next(folder.glob(name)).open() as source:
            for line in source:
                yield json.loads(line)
    frames = list(read('field_frames.jsonl'))
    steps = [r['step'] for r in frames]
    field = [r for r in frames if r['field_built']]
    proposed = [r for r in frames if r['gate'] == 'selected']
    applied = {r['step']: r for r in controls if r['provider']=='METHOD'}
    nav = {r['step']: r for r in read('*_navigation_control.jsonl')}
    audit = {r['step']: r for r in speed}
    predictions = {r['context']['step']: {p['track_id']: p for p in r['predictions']}
                   for r in read('*_perception.jsonl')}
    packets = {r['step']: r for r in timing if r['state']=='DELIVERED'}
    checks = result['checks']
    checks.update(decision_frames=bool(frames) and steps == [r['step'] for r in done]
                  and len(steps)==len(set(steps)),
                  gate=all((r['trigger_level']==2)==r['field_built'] and
                           (r['trigger_level']==r['level'] or r['gate']=='field_emergency')
                           for r in frames),
                  staged_identity=all(hashlib.sha256((folder/f).read_bytes()).hexdigest()==v
                                          for f,v in identity['sha256'].items()),
                  dual_input=any(r['contributors']==2 for r in frames),
                  rsu_clock=all(('rsu' in r['stamps'])==(r['step'] in packets)
                                and ('rsu' not in r['stamps'] or
                                abs(r['stamps']['rsu']-packets[r['step']]['sensors'][0]['source_time'])<1e-5)
                                for r in frames),
                  controls=all(r['level']==audit[r['step']]['decision']['level']
                               and abs(r['speed']-audit[r['step']]['command_speed_mps'])<1e-4
                               for r in frames),
                  overlap_free=result['overlap_frames']==0)
    forecast_ok = True
    for r in field:
        original = predictions[r['step']]
        actual = {t['id']:t for t in r['tracks'] if t['source']=='fused'}
        forecast_ok &= set(original)==set(actual) and all(
            t['predictor']==original[i]['source'] and np.allclose(t['xy'][1:], original[i]['positions'])
            for i,t in actual.items())
    checks['exact_fused_forecasts'] = forecast_ok
    delay = 0.4 if result['condition'] == 'C1' else 0.
    checks['requested_delay'] = all(r['now']-r['stamps']['rsu'] >= delay-1e-5
                                    for r in frames if 'rsu' in r['stamps'])
    checks['loads_observed'] = len(result['model_hashes']) == 2
    emergency = [r for r in frames if r['gate']=='field_emergency']
    checks['field_emergency_brake'] = all(r['level']==3 and
        applied[r['step']]['returned_controls'][0]['brake'] >= .99 and
        applied[r['step']]['returned_controls'][0]['throttle'] == 0. for r in emergency)
    executed = []
    def matches(r):
        step = r['step']
        if step not in applied:
            return False
        xy = np.array(r['xy'])
        xy[:,1] *= -1  # This frozen controller accepts right / negative-forward.
        return (r['final'].startswith('field_') and nav[step]['authority']=='SELECTED_LATERAL'
                and np.allclose(xy, audit[step]['input_waypoints'])
                and all(abs(applied[step]['returned_controls'][0][k]-nav[step][v])<1e-5
                        for k,v in [('steer','applied_steer'),('brake','brake'),('throttle','throttle')]))
    for r in proposed:
        if matches(r):
            executed.append(r['step'])
    checks['selected_control_chain'] = len(executed)==len(proposed)
    ms = [r['plan_ms'] for r in field]
    result['field'] = dict(levels=dict(Counter(r['level'] for r in frames)), built=len(field),
        searched=sum(bool(r['candidates']) for r in field), applied=len(executed), applied_steps=executed,
        nonzero_offset_applied=sum(r['step'] in executed and abs(r['shift'])>.01 for r in proposed),
        cooperative_forecast_frames=sum(r['contributors']==2 and any(t['source']=='fused'
                                        for t in r['tracks']) for r in field),
        gates=dict(Counter(r['gate'] for r in frames)), plan_p50_p95_ms=np.percentile(ms,[50,95]).tolist() if ms else [],
        plan_max_ms=max(ms,default=0.), source_inference_p95_ms=float(np.percentile([r['sensor_ms'] for r in frames],95)))
    cycle = [r['sensor_to_control_ms'] for r in frames if 'sensor_to_control_ms' in r]
    if cycle:
        result['field']['sensor_to_control_p50_p95_ms'] = np.percentile(cycle,[50,95]).tolist()
    return result


def suite(folders):
    cells = []
    versions = set()
    model_sets = set()
    for folder in folders:
        report = json.loads((folder/'field_audit.json').read_text())
        identity = json.loads((folder/'development_identity.json').read_text())
        versions.add(tuple(sorted((k,v) for k,v in identity['sha256'].items()
                                  if k.startswith('l2_field/') or k in ('single_source.py','live_policy.py','risk_field.py'))))
        model_sets.add(tuple(report['model_hashes']))
        f = report['field']
        with (folder/'field_frames.jsonl').open() as log:
            search_ms = [r['plan_ms'] for r in map(json.loads,log) if r['candidates']]
        cells.append(dict(directory=folder.name, case=report['case'], condition=report['condition'],
            completed=report['native_status']=='Completed' and report['route_pct']==100.,
            collisions=sum(report['collisions'].values()), overlaps=report['overlap_frames'],
            checks=all(report['checks'].values()), decisions=report['decisions'], game_s=report['game_s'],
            wall_s=report['wall_s'], built=f['built'], searched=f['searched'], applied=f['applied'],
            shifted=f['nonzero_offset_applied'], plan_p95_ms=f['plan_p50_p95_ms'][-1] if f['built'] else None,
            search_p95_ms=float(np.percentile(search_ms,95)) if search_ms else None,
            sensor_to_control_p95_ms=f['sensor_to_control_p50_p95_ms'][-1]))
    checks = dict(shared_policy=len(versions)==1, shared_models=len(model_sets)==1,
                  distinct_cells=len({(r['case'],r['condition']) for r in cells})==len(cells),
                  native_routes=all(r['completed'] and not r['collisions'] and not r['overlaps'] for r in cells),
                  per_frame=all(r['checks'] for r in cells), selected_in_vehicle=any(r['applied'] for r in cells),
                  lateral_in_vehicle=any(r['shifted'] for r in cells))
    return dict(checks=checks, cells=cells, totals={key:sum(r[key] for r in cells)
                for key in ('decisions','built','searched','applied','shifted','collisions','overlaps')})


if __name__=='__main__':
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser(description='Verify a coherent closed-loop L2 suite')
    parser.add_argument('cells',type=Path,nargs='+')
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    report=suite(args.cells)
    args.out.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    raise SystemExit(0 if all(report['checks'].values()) else 2)
