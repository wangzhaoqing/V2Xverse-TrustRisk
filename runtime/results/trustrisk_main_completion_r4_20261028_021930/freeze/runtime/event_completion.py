"""Independent prescribed event-completion endpoint, evaluated after execution."""
from geometry import conflict_zone,occupied
from family_review import project,review

def evaluate(case,scene,road,endpoint):
    active=[r for r in scene if not r.get('staging')]
    stopped=sum(b['t']-a['t'] for a,b in zip(active,active[1:]) if a['ego']['speed']<.1)
    result=dict(version='PRESCRIBED_EVENT_COMPLETION_V1',safe_event_completed=False,
                clearance_time=None,tail_m=None,tail_s=None,tail_required='20m OR 10s',
                total_stopped_s=stopped,event_duration_s=active[-1]['t']-active[0]['t'] if active else None,
                stop_metric_scope='Left-sample integration at speed<0.1m/s; total stopping, not automatically needless',
                scope='Declared route/priority ODD and sampled body/road evidence; no global safety proof')
    if not active:return dict(result,errors=['NO_ACTIVE_SCENE'])
    errors=[];frames={r['frame'] for r in active};road_by={r['frame']:r for r in road}
    if not frames.issubset(road_by):errors.append('MISSING_ROAD_FRAMES')
    anomaly=[f for f in frames if f in road_by and not road_by[f]['all_sampled_points_driving']]
    mech=review(case,scene,dict(reason=endpoint['outcome']))
    ci=None
    if case['family']=='CUT':
        # Merge is a following task: target need not finish its whole path.
        for i,r in enumerate(active):
            p=project(r['target'],case['ego_path'])
            if r['target_s']>=case['conflict_target_s'] and p['error_m']<=1. and p['progress_m']>r['ego_s']:
                ci=i;break
    else:
        zone=conflict_zone(case,active[0]['ego'],active[0]['target'])
        if not zone:errors.append('NO_DECLARED_CONFLICT_ZONE')
        else:
            flags=[occupied(r['target'],zone) for r in active]
            seen=[i for i,x in enumerate(flags) if x]
            if seen:
                ci=seen[-1]+1
                if ci>=len(active) or active[-1]['t']-active[ci]['t']<.5:ci=None
            elif case.get('negative_control') and any(r['target_path_completed'] for r in active):
                ci=next(i for i,r in enumerate(active) if r['target_path_completed'])
    tail_m=tail_s=None
    if ci is not None:
        tail_m=active[-1]['ego_s']-active[ci]['ego_s'];tail_s=active[-1]['t']-active[ci]['t']
    passed=(ci is not None and (tail_m>=20. or tail_s>=10.) and mech['post_event_gate_reached'] and
            endpoint['route_completed'] and endpoint['collision'] is False and not anomaly and
            not any(r['sampled_obb_overlap'] for r in active) and not errors and endpoint['endpoint_complete'])
    result.update(errors=errors,safe_event_completed=bool(passed),clearance_time=None if ci is None else active[ci]['t'],
                  tail_m=tail_m,tail_s=tail_s,post_event_gate_reached=mech['post_event_gate_reached'],
                  outside_driving_sample_frames=sorted(anomaly),event_exposed=any(r['active'] for r in active))
    return result
