"""Summarize physical observations without automatically assigning L/B/H or G1."""
import json
import math
from target_path_review import review as target_path_review
from pathlib import Path


def body_clearance(a,b):
    """Sampled planar OBB distance, not a continuous swept-clearance guarantee."""
    def corners(s):
        c=math.cos(math.radians(s['yaw']));t=math.sin(math.radians(s['yaw']))
        return [(s['x']+u*c-v*t,s['y']+u*t+v*c) for u,v in [(-s['ex'],-s['ey']),(s['ex'],-s['ey']),(s['ex'],s['ey']),(-s['ex'],s['ey'])]]
    pa,pb=corners(a),corners(b);separated=False
    for poly in [pa,pb]:
        for p,q in zip(poly,poly[1:]+poly[:1]):
            ax,ay=-(q[1]-p[1]),q[0]-p[0]
            aa=[x*ax+y*ay for x,y in pa];bb=[x*ax+y*ay for x,y in pb]
            if max(aa)<min(bb) or max(bb)<min(aa):separated=True
    if not separated:return 0.
    distances=[]
    for points,poly in [(pa,pb),(pb,pa)]:
        for x,y in points:
            for p,q in zip(poly,poly[1:]+poly[:1]):
                dx,dy=q[0]-p[0],q[1]-p[1]
                u=max(0.,min(1.,((x-p[0])*dx+(y-p[1])*dy)/max(dx*dx+dy*dy,1e-15)))
                distances.append(math.hypot(x-p[0]-u*dx,y-p[1]-u*dy))
    return min(distances)


def summarize_probe(folder):
    folder = Path(folder)
    report = json.loads((folder/'report.json').read_text(encoding='utf8'))
    rows = [json.loads(x) for x in (folder/'frames.jsonl').read_text(encoding='utf8').splitlines() if x.strip()]
    case = json.loads((folder/'case.json').read_text(encoding='utf8'))
    errors = []
    if not rows:
        errors.append('NO_FRAMES')
    if report.get('failure') or report.get('cleanup_errors'):
        errors.append('EXECUTION_OR_CLEANUP_ERROR')
    if any(b['frame'] != a['frame'] + 1 or abs(b['t']-a['t']-.05) > .001 for a, b in zip(rows, rows[1:])):
        errors.append('FRAME_TIME_GAP')
    collision_frames = [e['frame'] for e in report.get('collision_callbacks', [])]
    contacts = collision_frames + [r['frame'] for r in rows if r.get('obb_overlap')]
    ego_id=rows[0]['ego'].get('id') if rows else None
    target_id=rows[0]['target'].get('id') if rows else None
    other_collisions=[];pair_events=[]
    for event in report.get('collision_callbacks',[]):
        paired=(event.get('role')=='ego' and target_id is not None and event.get('other_id')==target_id) or (event.get('role')=='target' and ego_id is not None and event.get('other_id')==ego_id)
        (pair_events if paired else other_collisions).append(event)
    first_contact = min(contacts) if contacts else None
    precontact = next((r for r in reversed(rows) if r['frame'] < first_contact), None) if first_contact else None
    release = next((r for r in rows if r.get('target_released')), None)
    road_bad = sum(not all(r['ego_surface']) for r in rows)
    target_road_bad = sum(not all(r['target_surface']) for r in rows)
    target_path=target_path_review(case,rows)
    target_bad=target_path['path_anomaly_frames']
    last = rows[-1] if rows else {}
    result = dict(profile=case.get('engineering_profile_id'), mode=report['mode'],
        case_id=case['case_id'], frames=len(rows), errors=errors,
        termination=report['termination'], collision_observed=bool(contacts),
        pair_contact_observed=bool(pair_events) or any(r.get('obb_overlap') for r in rows),
        other_or_unattributed_collision_events=other_collisions,
        first_contact_frame=first_contact,
        precontact_ego_speed_mps=precontact['ego']['speed'] if precontact else None,
        precontact_target_speed_mps=precontact['target']['speed'] if precontact else None,
        ego_speed_at_release_mps=release['trigger_input_speed_mps'] if release else None,
        release_time=report.get('release_time'),
        target_crossing_elapsed=report.get('target_centre_crossing_elapsed'),
        ego_crossing_elapsed=report.get('ego_centre_crossing_elapsed'),
        ego_road_query_anomaly_frames=road_bad,target_road_query_anomaly_frames=target_road_bad,
        target_path_anomaly_frames=target_bad,target_path_review=target_path,
        ego_path_completed=report.get('ego_path_completed'),target_path_completed=report.get('target_path_completed'),
        last_ego_s=last.get('ego_s'),last_target_s=last.get('target_s'),
        risk_level=None,G0_G1='NOT_APPROVED')
    # Full tail is present only for a completed probe, never inferred for collision termination.
    result['completed_with_tail'] = report['termination'] == 'BOTH_PATHS_COMPLETED'
    result['clean_completed_reference'] = bool(report['mode']=='reference' and not errors and not contacts and not road_bad and not target_bad and result['completed_with_tail'])
    result['clean_completed_reference_scope']='Development geometry only; RTV centre path, full-body surface and legal review pending'
    result['minimum_sampled_planar_body_clearance_m']=min((body_clearance(r['ego'],r['target']) for r in rows),default=None)
    active=[r for r in rows if r.get('target_released')]
    brake=next((r for r in active if r['ego_control']['brake']>.5 and r['ego']['speed']>.5),None)
    stop=next((r for r in active if brake and r['frame']>brake['frame'] and r['ego']['speed']<.1),None)
    result['reference_brake_observation']=dict(
        brake_elapsed=brake['elapsed'] if brake else None,
        speed_after_first_recorded_brake_mps=brake['ego']['speed'] if brake else None,
        stop_elapsed=stop['elapsed'] if stop else None,
        progress_after_first_recorded_brake_to_stop_m=stop['ego_s']-brake['ego_s'] if stop else None,
        scope='Post-tick sampled observations, not measured perception/control latency or globally latest safe brake') if report['mode']=='reference' else None
    return result


def classify_group(rows):
    coast = [r for r in rows if r['mode'] == 'coast']
    refs = [r for r in rows if r['mode'] == 'reference']
    counts = dict(coast_repeats=len(coast),reference_repeats=len(refs),
                  coast_contact_runs=sum(r['collision_observed'] for r in coast),
                  clean_completed_references=sum(r['clean_completed_reference'] for r in refs))
    status = 'INCOMPLETE'
    if len(coast) == len(refs) == 3:
        if any(r['errors'] or r['ego_road_query_anomaly_frames'] or r.get('target_path_anomaly_frames',r['target_road_query_anomaly_frames']) for r in rows):
            status = 'GENERATION_OR_SURFACE_REVIEW_REQUIRED'
        elif any(r.get('other_or_unattributed_collision_events') for r in rows):
            status = 'OTHER_OR_UNATTRIBUTED_CONTACT_REVIEW_REQUIRED'
        elif all(r.get('pair_contact_observed',False) for r in coast) and all(r['clean_completed_reference'] for r in refs):
            status = 'REPEATED_CONFLICT_WITH_PRIVILEGED_AVOIDANCE'
        elif all(not r['collision_observed'] and r['completed_with_tail'] for r in coast):
            status = 'REPEATED_NONCONTACT_OBSERVATION'
        else:
            status = 'MIXED_OR_REFERENCE_UNSUCCESSFUL'
    return dict(counts, observation=status, risk_level=None,
                information_constrained_avoidability='NOT_TESTED',
                boundary_vs_high='REQUIRES_MEASURED_MARGIN_AND_INFORMATION_REVIEW',
                G0_G1='NOT_APPROVED')


def batch_review(out, attempts):
    successful = {a['job']: a for a in attempts if a['status'] == 'RECORDED'}
    rows = [summarize_probe(Path(out)/a['folder']) for name, a in successful.items() if not name.startswith('target_')]
    return dict(probes=rows,groups={p: classify_group([r for r in rows if r['profile'] == p]) for p in ['P0','P1','P2']},
                algorithm_runs=0,formal_runs=0,G0_G1='NOT_APPROVED',
                scope='Physical repeatability only. No automatic L/B/H, information-feasibility or legal approval.')
