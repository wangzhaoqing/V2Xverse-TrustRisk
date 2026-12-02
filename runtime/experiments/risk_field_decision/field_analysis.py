"""Offline diagnostics from recorded scenes; never imported by the driving policy."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from compare import rows
from field_campaign import save, diagnostic_file
from l2_field.corridor import stationary_group, outside_candidate_corridor
from l2_field.field import OccupancyField


def body(actor):
    angle=math.radians(actor['yaw'])
    cs,sn=math.cos(angle),math.sin(angle)
    return Polygon([(actor['x']+x*cs-y*sn,actor['y']+x*sn+y*cs)
                    for x,y in ((-actor['ex'],-actor['ey']),(actor['ex'],-actor['ey']),
                                (actor['ex'],actor['ey']),(-actor['ex'],actor['ey']))])


def percentiles(values):
    return np.percentile(values,[50,95,100]).tolist() if values else []


def corridor_evidence(row):
    """Independently audit the stronger proof required for a roadside hold exit."""
    proof=row.get('hold_recovery',{})
    chosen=[c for c in row.get('candidates',[]) if c.get('gate')=='accepted'
            and c.get('path')==row.get('final') and np.allclose(c['xy'],row['xy'])]
    if len(chosen)!=1:
        return False
    candidate=chosen[0]
    spatial=candidate.get('spatial_check',{})
    stamps=row.get('stamps',{})
    corroborated=stationary_group(OccupancyField(row.get('tracks',[]),row.get('dt',.2)),proof.get('actor_id'))
    reproduced=(outside_candidate_corridor(corroborated,proof['reference_xy'],proof['ego_extent'],row['shift'])
                if 'reference_xy' in proof and 'ego_extent' in proof else {})
    return bool(proof.get('ok') and proof.get('ready') and proof.get('confirmed',0)>=3
        and len(corroborated)==3
        and reproduced.get('ok') and abs(reproduced['lateral_margin_m']-proof.get('lateral_margin_m',0.))<1e-6
        and reproduced.get('nominal_body_margin_m',0.)>.05
        and abs(proof.get('reference_offset_m',2.)-row['shift'])<1e-6
        and proof.get('lateral_margin_m',0.)>.05
        and set(proof.get('sources',[]))=={'ego','rsu','fused'}
        and 0.<row.get('speed',0.)<=proof.get('speed_limit',0.)<=1.
        and candidate.get('native_admissible') and candidate.get('execution_bounds_ok')
        and candidate.get('road',{}).get('ok') and spatial.get('ok')
        and spatial.get('full_static_clearance_m',-1.)>=.5
        and spatial.get('full_potential_peak',1.)<.95
        and row.get('contributors')==2 and 'ego' in stamps and 'rsu' in stamps
        and abs(stamps['ego']-row['now'])<1e-5
        and -.00001<=row['now']-stamps['rsu']<=.45001)


def corridor_confirmation(frames):
    previous=None;last=None;count=0
    for row in frames:
        proof=row.get('hold_recovery')
        if proof is None:
            continue
        candidates=[c for c in row.get('candidates',[]) if c.get('gate')=='accepted'
                    and c.get('path')==proof.get('candidate_path')]
        group=stationary_group(OccupancyField(row.get('tracks',[]),row.get('dt',.2)),proof.get('actor_id'))
        reproduced=(outside_candidate_corridor(group,proof['reference_xy'],proof['ego_extent'],proof['reference_offset_m'])
                    if all(k in proof for k in ('reference_xy','ego_extent','reference_offset_m')) else {})
        valid=(len(candidates)==1 and reproduced.get('ok') and candidates[0].get('native_admissible')
               and candidates[0].get('execution_bounds_ok') and candidates[0].get('road',{}).get('ok')
               and candidates[0].get('spatial_check',{}).get('ok'))
        signature=(proof.get('actor_id'),tuple(proof.get('lane_key',[])),proof.get('side'))
        consecutive=(last is not None and 0.<row['now']-last<=.31 and signature==previous)
        count=(count+1 if consecutive else 1) if valid else 0
        last,previous=row['now'],signature
        if proof.get('ready') and (count<3 or count!=proof.get('confirmed')):
            return False
    return True


def selected_pool_field(frames,pool):
    """An executed continuation must use the exact field sent to the BEV."""
    recorded={r['step']:r for r in pool}
    for row in frames:
        if (row.get('gate')=='selected' and row.get('origin') in
                ('active_continuation','confirmed_continuation_pool')):
            if (row['step'] not in recorded or not row.get('tracks') or
                    row['tracks']!=recorded[row['step']].get('tracks')):
                return False
    return True


def diagnose(folder):
    frames=rows(folder/'field_frames.jsonl')
    scene=rows(next(folder.glob('*_scene.jsonl')))
    field=[r for r in frames if r['field_built']]
    searched=[r for r in field if r['candidates']]
    selected=[r for r in field if r['gate']=='selected']
    corridor=[r for r in selected if r.get('origin')=='stationary_corridor_recovery']
    protected_protocol=True
    for row in selected:
        reason=row.get('native_reason',row['reason'])
        if (reason.startswith(('ghost_vru_','fresh_safe_gap_follow_replaces_obsolete_stop'))
                or 'l3_side_vru_reserve_shadow' in reason):
            protected_protocol=False
        if reason.startswith(('persistent_blocker_l2_keep_until_bypass:',
                              'blocker_shadow_preserve_bypass_space','blocker_shadow_reserve_decel_only')):
            protected_protocol &= row.get('origin')=='stationary_corridor_recovery' and corridor_evidence(row)
    active=[r for r in scene if r['active'] and not r['staging']]
    gaps=[body(r['ego']).distance(body(r['target'])) for r in active if r.get('target')]
    l3_s=sum(b['now']-a['now'] for a,b in zip(frames,frames[1:]) if a['level']==3)
    source=Path(json.loads((folder/'evaluator_process.json').read_text())['result_root'])
    records=[r for f in source.rglob('results.json')
             for r in json.loads(f.read_text())['_checkpoint']['records']]
    accepted=[c for r in selected for c in r['candidates']
              if c['gate']=='accepted' and c['path'].startswith('field_')]
    actual_shifts=[];shift_discrepancies=[]
    for row in selected:
        chosen=[c for c in row['candidates'] if c.get('gate')=='accepted'
                and c['path']==row['final'] and np.allclose(c['xy'],row['xy'])]
        if len(chosen)==1:
            actual_shifts.append(chosen[0]['shift'])
            if abs(chosen[0]['shift']-row['shift'])>1e-6:
                shift_discrepancies.append(row['step'])
    pool=rows(folder/'field_pool.jsonl') if (folder/'field_pool.jsonl').exists() else []
    forecasts={r['context']['step']:{p['track_id']:p for p in r['predictions']}
               for r in rows(next(folder.glob('*_perception.jsonl')))}
    forecast_match=True
    for row in pool:
        if not row.get('tracks'):
            continue
        fused={t['id']:t for t in row['tracks'] if t['source']=='fused'}
        original=forecasts[row['step']]
        forecast_match &= set(fused)==set(original) and all(
            np.allclose(t['xy'][1:],original[k]['positions']) for k,t in fused.items())
    pool_admitted=[c for r in pool if r['appended'] for c in r['candidates'] if c['gate']=='accepted']
    pool_safety=all(c.get('native_admissible') and c.get('execution_bounds_ok')
                    and c.get('road',{}).get('ok') and c['peak']<1.
                    and c['peak']<=c.get('risk_budget',1.) for c in pool_admitted)
    return dict(level_decisions=dict(Counter(r['level'] for r in frames)),l3_time_s=l3_s,
        min_active_body_gap_m=min(gaps) if gaps else None,
        active_scene_frames=len(active),
        infractions={k:len(v) for k,v in records[0]['infractions'].items()},
        field_plan_p50_p95_max_ms=percentiles([r['plan_ms'] for r in field]),
        field_search_p50_p95_max_ms=percentiles([r['plan_ms'] for r in searched]),
        field_and_continuation_p50_p95_max_ms=percentiles([r['plan_ms']+r.get('pool_ms',0.)
                                                        for r in frames if r['field_built'] or r.get('pool_ms',0.)>1.]),
        sensor_to_control_p50_p95_max_ms=percentiles([r['sensor_to_control_ms'] for r in frames
                                                   if 'sensor_to_control_ms' in r]),
        candidate_gates=dict(Counter(c['gate'] for r in field for c in r['candidates'])),
        actual_field_selected=len(selected),
        lateral_field_selected=sum(abs(shift)>.01 for shift in actual_shifts),
        selected_geometry_matched=len(actual_shifts)==len(selected),
        field_shift_log_discrepancy_steps=shift_discrepancies,
        accepted_native_rechecks=len(accepted),
        accepted_native_safe=all(c.get('native_admissible') and c.get('execution_bounds_ok')
                                and c.get('road',{}).get('ok') for c in accepted),
        protected_native_protocol=bool(protected_protocol),
        stationary_corridor_selected=len(corridor),
        stationary_corridor_evidence=all(corridor_evidence(r) for r in corridor),
        stationary_corridor_confirmation=corridor_confirmation(frames),
        continuation_appended=sum(r['appended'] for r in pool),
        continuation_confirmation=all(r['active'] and r['confirmed']>=3 and r['contributors']==2
                                      and r['gate']=='safe' for r in pool if r['appended']),
        continuation_native_safety=pool_safety,
        continuation_exact_fused_forecasts=forecast_match and all(r.get('tracks') for r in pool if r['appended']),
        continuation_display_field=selected_pool_field(frames,pool),
        continuation_clock=all(r['step'] in forecasts and 'rsu' in r['stamps']
            and abs(r['stamps']['ego']-r['now'])<1e-5
            and r['now']-r['stamps']['rsu']>=(.4 if folder.parent.name=='C1' else 0.)-1e-5
            for r in pool if r['appended']),
        selected_steps=[r['step'] for r in selected])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--revision',required=True)
    a=p.parse_args()
    output=[]
    for measurement in sorted(a.root.glob('*/C?/*/measurement.json')):
        report=json.loads(measurement.read_text())
        if report['revision'] not in ('baseline',a.revision) or not report.get('evidence_ok'):
            continue
        diagnostic=diagnose(measurement.parent)
        save(diagnostic_file(measurement.parent,a.revision),diagnostic)
        output.append(dict(case=report['case'],condition=report['condition'],
                           revision=report['revision'],**diagnostic))
    save(a.root/('diagnostics_'+a.revision+'.json'),output)
    print(json.dumps(dict(cells=len(output),selected=sum(r['actual_field_selected'] for r in output
                                                      if r['revision']==a.revision))))


if __name__=='__main__':
    main()
