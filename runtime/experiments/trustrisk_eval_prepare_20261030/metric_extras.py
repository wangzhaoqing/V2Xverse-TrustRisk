"""Independent post-run metrics; labels/proxies never enter a control path."""
import math
from gt_geometry import corners,touches,clip,area,hull

def episodes(scene):
    active=[r for r in scene if not r.get('staging') and r.get('active')];events=[];stop=None;armed=False;moving=None;last=None
    for r in active:
        if last is not None and (r['frame']!=last['frame']+1 or r['t']-last['t']>.075):stop=None;armed=False;moving=None
        speed=r['ego']['speed']
        if speed<.1:
            if stop is None:stop=r
            if r['t']-stop['t']>=.5-1e-5:armed=True
            moving=None
        elif armed and speed>.5:
            if moving is None:moving=r
            if r['t']-moving['t']>=.5-1e-5 and r['ego_s']>moving['ego_s']+.1:
                events.append(dict(frame=moving['frame'],t=moving['t'],stop_started=stop['t'] if stop else None));armed=False;stop=None;moving=None
        else:
            moving=None
            if not armed:stop=None
        last=r
    return events

def release_proxy(scene):
    by={r['frame']:r for r in scene};events=episodes(scene)
    for e in events:
        r=by[e['frame']];overlap=False
        for i in range(11):
            dt=i*.1;ego=dict(r['ego']);target=dict(r['target'])
            for obj in [ego,target]:obj.update(x=obj['x']+obj.get('vx',0)*dt,y=obj['y']+obj.get('vy',0)*dt)
            if abs(ego['z']-target['z'])<=ego['ez']+target['ez'] and touches(corners(ego),corners(target)):overlap=True
        e['target_cv1s_overlap']=overlap
    return dict(scope='Sampled1s constant-velocity overlap against the declared target only; not legal clearance or strict dangerous release',
        release_events=len(events),proxy_overlap_events=sum(e['target_cv1s_overlap'] for e in events),events=events)

def event_observation(scene,perception,timing,controls):
    active=next((r for r in scene if r.get('active') and not r.get('staging')),None);by={r['frame']:r for r in scene};matches=[];ambiguous=0;aligned=0;active_samples=0
    for p in perception:
        r=by.get(p.get('context',{}).get('frame'))
        if not r or not r.get('active'):continue
        active_samples+=1;target=r['target'];expected=1 if target['type_id'].startswith('walker.') else 3 if 'diamondback' in target['type_id'] or 'crossbike' in target['type_id'] or 'omafiets' in target['type_id'] else 0
        ids=[];aligned+=1
        for track in p.get('tracker_state',{}).values():
            polygon=track.get('world_polygon',[])
            if track.get('label')!=expected or len(polygon)<3:continue
            # Spatial association for evaluation only; no claim about deployed actor ID.
            overlap=area(clip(hull([tuple(q) for q in polygon]),corners(target)))
            if overlap>1e-5:ids.append(track['track_id'])
        if len(ids)==1:matches.append(dict(frame=r['frame'],t=r['t'],track_id=ids[0]))
        elif len(ids)>1:ambiguous+=1
    method_frames={r['step']:r['frame'] for r in controls if r.get('computed_provider')=='METHOD'}
    warned=[]
    for row in timing:
        if row.get('state')!='INFERENCE_COMPLETED' or not any(x>=1 for x in row.get('risk_levels',[])):continue
        scene_row=by.get(method_frames.get(row.get('step')))
        if scene_row:warned.append(scene_row['t'])
    start=active['t'] if active else None
    return dict(scope='Same-frame semantic class plus target OBB overlap proxy, ambiguous associations excluded; warning is any logged risk>=1, not target-attributed hazard recall',
        event_trigger_world_time=start,active_perception_samples=active_samples,associated_samples=len(matches),ambiguous_samples=ambiguous,
        association_coverage=len(matches)/active_samples if active_samples else None,
        first_associated_target_relative_trigger_s=min(m['t'] for m in matches)-start if matches and start is not None else None,
        first_any_warning_relative_trigger_s=min(warned)-start if warned and start is not None else None,
        fixed_false_alarm_hazard_recall=None,event_miss_count=None,reason='Independent event/negative labels and fixed false-alarm operating point not yet supplied')

def legal_metrics(scene,road,witness,hashes):
    active=[r for r in scene if not r.get('staging') and r.get('active')]
    base=dict(status='NO_INDEPENDENT_LEGAL_WITNESS',needless_stopping_s=None,legal_coverage=0.,recovery_delay_s=None,right_censored=None,
        dangerous_release_events=None,release_events=None,scope='Conditional on supplied independent DECLARED_ODD path-availability labels, not global legal proof')
    if witness is None:return base
    if not witness.get('approved') or witness.get('derived_from_controller') is not False or not witness.get('reviewer') or not witness.get('independent_source'):raise ValueError('Independent approved legal witness required')
    for name,h in hashes.items():
        if witness.get(name)!=h:raise ValueError('Legal witness belongs to different evidence: '+name)
    by={r['frame']:r for r in active};road_by={r['frame']:r for r in road};states={};previous=None
    for interval in witness.get('intervals',[]):
        lo=interval['start_frame'];hi=interval['end_frame'];state=interval['state']
        if state not in ['FREE','BLOCKED','UNKNOWN'] or not interval.get('evidence') or not isinstance(lo,int) or not isinstance(hi,int) or lo>hi or previous is not None and lo<=previous:raise ValueError('Invalid/overlapping label interval')
        previous=hi
        if lo not in by or hi not in by or any(frame not in by for frame in range(lo,hi+1)):raise ValueError('Witness interval is outside continuous active scene')
        for frame in range(lo,hi+1):
            if state=='FREE' and (frame not in road_by or not road_by[frame]['all_sampled_points_driving'] or by[frame].get('sampled_obb_overlap')):raise ValueError('FREE label contradicts sampled footprint/contact evidence')
            states[frame]=state
    if not active:return dict(base,status='NO_ACTIVE_SCENE')
    free=[];known_s=0.;free_stop=0.;total=0.
    for a,b in zip(active,active[1:]):
        dt=b['t']-a['t']
        if b['frame']!=a['frame']+1 or not 0<dt<=.075:continue
        total+=dt;sa=states.get(a['frame'],'UNKNOWN');sb=states.get(b['frame'],'UNKNOWN')
        if sa==sb and sa!='UNKNOWN':known_s+=dt
        if sa==sb=='FREE' and a['ego']['speed']<.1:free_stop+=dt
    since=None;ci=None
    for i,r in enumerate(active):
        continuous=i==0 or r['frame']==active[i-1]['frame']+1 and r['t']-active[i-1]['t']<=.075
        if states.get(r['frame'])=='FREE' and continuous:
            if since is None:since=i
            if r['t']-active[since]['t']>=.5-1e-5:ci=since;break
        else:since=None
    rs=episodes(scene);known=[e for e in rs if states.get(e['frame'],'UNKNOWN')!='UNKNOWN'];bad=[e for e in known if states[e['frame']]=='BLOCKED']
    base.update(status='CONDITIONAL_INDEPENDENT_WITNESS_EVALUATED',needless_stopping_s=free_stop if known_s>0 else None,
        legal_coverage=known_s/total if total else 0.,known_interval_s=known_s,unknown_interval_s=total-known_s,
        dangerous_release_events=len(bad),release_events=len(known),release_unknown_events=len(rs)-len(known),
        dangerous_release_rate=len(bad)/len(known) if known else None,dangerous_release_observed_in_known_intervals=bool(bad),
        t_clear=None if ci is None else active[ci]['t'])
    if ci is not None:
        # Do not censor across a new obstruction or unknown labels.
        end=ci
        while end+1<len(active) and states.get(active[end+1]['frame'])=='FREE' and active[end+1]['frame']==active[end]['frame']+1 and active[end+1]['t']-active[end]['t']<=.075:end+=1
        from efficiency_proxy import stable_motion
        ri=stable_motion(active[ci:end+1],0)
        prior_blocked=any(states.get(r['frame'])=='BLOCKED' for r in active[:ci])
        if not prior_blocked:
            base.update(recovery_status='INITIAL_OR_UNVERIFIED_PRIOR_AVAILABILITY; not recovery after blockage',
                availability_to_progress_s=None if ri is None else active[ci+ri]['t']-active[ci]['t'],availability_right_censored=ri is None)
            return base
        prior=active[max(0,ci-10):ci+1]
        stopped=len(prior)>1 and prior[-1]['t']-prior[0]['t']>=.5-1e-5 and all(r['ego']['speed']<.1 for r in prior)
        if stopped:
            base.update(right_censored=ri is None,recovery_delay_s=None if ri is None else active[ci+ri]['t']-active[ci]['t'],observation_window_s=active[end]['t']-active[ci]['t'],
                censor_reason=None if ri is not None else 'WINDOW_ENDED_OR_NEW_OBSTRUCTION_OR_UNKNOWN')
        else:base['recovery_status']='NO_STABLE_STOP_AT_CLEAR; availability-to-progress is not relabeled recovery'
    return base
