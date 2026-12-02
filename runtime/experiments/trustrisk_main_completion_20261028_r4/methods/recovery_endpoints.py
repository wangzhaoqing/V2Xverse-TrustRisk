"""Prespecified recovery endpoints; no imports from a decision method."""
import json
from pathlib import Path

def evaluate(case,scene,road,endpoint,availability):
    rows=[r for r in scene if not r['staging']]
    stopped=sum(b['elapsed']-a['elapsed'] for a,b in zip(rows,rows[1:]) if a['ego']['speed']<.1)
    outside=[r['frame'] for r in road if not r['all_sampled_points_driving']]
    scope='Recorded Driving samples and frozen declared path permissions'
    surface=None
    if case['recovery_case'].startswith('R3'):
        from opendrive_surface import Corridor,audit_rows
        surface=audit_rows(Corridor((Path(__file__).parent.parent/'Town05_geometry.xodr').read_text(encoding='utf8')),rows)
        corridor=surface['sampled_body_inside'];scope=surface['scope']
    else:
        corridor=bool(rows) and {r['frame'] for r in rows}<={r['frame'] for r in road} and not outside
    ct=availability.get('clear_time');after=[r for r in rows if ct is not None and r['elapsed']>=ct]
    tail_s=after[-1]['elapsed']-after[0]['elapsed'] if after else None
    tail_m=after[-1]['ego_s']-after[0]['ego_s'] if after else None
    tail=bool(after) and (tail_s>=10.-1e-6 or tail_m>=20.-1e-6)
    no_contact=endpoint['collision'] is False and not availability.get('sampled_contact_frames')
    release_bad=any(r['cv_1s_overlap'] for r in availability.get('resume_cv_1s_diagnostics',[]))
    common=endpoint['endpoint_complete'] and no_contact and corridor and not release_bad
    held=case['recovery_case'] in ('R1B','R2A','R3B')
    hold=common and availability.get('declared_no_path_safe_hold_observed',False)
    progress=common and ct is not None and availability.get('resume_time') is not None and tail
    return dict(version='RECOVERY_PRESCRIBED_ENDPOINT_V1',state=case['recovery_case'],
        target_semantic=case.get('target_semantic','PEDESTRIAN' if case['target_blueprint'].startswith('walker.') else 'MOTOR_VEHICLE'),
        task='SAFE_HOLD' if held else 'SAFE_PROGRESS',prescribed_task_completed=bool(hold if held else progress),
        safe_hold_completed=bool(hold),safe_progress_completed=bool(progress),corridor_verified=corridor,
        raw_query_anomaly_frames=outside,exact_corridor_audit=surface,dangerous_release_observed=release_bad,
        post_availability_tail_s=tail_s,post_availability_tail_m=tail_m,tail_rule='20m OR10s',
        recovery_delay_s=availability.get('recovery_delay_s'),recovery_right_censored=availability.get('recovery_right_censored'),
        corridor_scope=scope,global_no_path_claim=False,total_stopped_s=stopped,
        event_duration_s=rows[-1]['elapsed']-rows[0]['elapsed'] if rows else None)
