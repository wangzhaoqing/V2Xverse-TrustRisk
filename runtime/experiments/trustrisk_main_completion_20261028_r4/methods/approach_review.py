"""Calibration-only moving-approach check; never reject proactive method slowing."""


def audit(case,scene):
    spec=case.get('approach_protocol')
    if not spec:return dict(applicable=False,verified=True,errors=[])
    active=[r for r in scene if not r['staging']]
    if case['family']=='CUT':
        event=next((i for i,r in enumerate(active) if r['target_s']>=case['cut']['nominal_approach_m']),None)
        anchor='ACTUAL_MERGE_APPROACH_STATION'
    else:
        event=next((i for i,r in enumerate(active) if r.get('target_motion_commanded')),None)
        anchor='LATCHED_TARGET_RELEASE'
    n=spec['minimum_samples'];errors=[]
    before=active[max(0,event-n):event] if event is not None else []
    if len(before)!=n:errors.append('INSUFFICIENT_MOVING_APPROACH')
    if before:
        speeds=[r['ego']['speed'] for r in before]
        goal=case.get('turn_speed_mps',case['ego_speed_mps']) if case.get('turn_range_s') and case['turn_range_s'][0]<=before[-1]['ego_s']<=case['turn_range_s'][1] else case['ego_speed_mps']
        if min(speeds)<spec['minimum_speed_fraction']*goal or max(speeds)-min(speeds)>spec['maximum_speed_range_mps']:errors.append('MOVING_APPROACH_NOT_STABLE')
        if any(r.get('ego_error_m',0)>1. for r in before):errors.append('APPROACH_PATH_ERROR')
        if any(b['frame']!=a['frame']+1 or abs(b['t']-a['t']-.05)>.001 for a,b in zip(before,before[1:])):errors.append('APPROACH_CLOCK_GAP')
    return dict(applicable=True,verified=not errors,errors=errors,samples=len(before),anchor=anchor,
        approach_begin_frame=before[0]['frame'] if before else None,event_frame=active[event]['frame'] if event is not None else None,
        scope='Reference calibration only;1s of measured pre-event motion, complete original turn retained; static warmup and pre-trial initialization separately disclosed')
