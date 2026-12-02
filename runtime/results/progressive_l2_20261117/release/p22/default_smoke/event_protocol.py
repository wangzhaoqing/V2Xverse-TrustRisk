"""Scenario-only release/tail protocol. No ego controls or method identity input."""
import copy,math,hashlib,json

def release(trigger,front,now,elapsed,deadline):
    if trigger.time is None:
        if front >= -trigger.distance:
            trigger.time=now;trigger.reason='DISTANCE'
        elif deadline is not None and elapsed >= deadline:
            trigger.time=now;trigger.reason='COMMON_DEADLINE'
    return trigger.time is not None and now >= trigger.time+trigger.delay

def extend_tail(m,carla,case):
    revised=copy.deepcopy(case);path=revised['target_path'];old_count=len(path)
    end=path[-1];wp=m.get_waypoint(carla.Location(x=end['x'],y=end['y'],z=end['z']),project_to_road=False,lane_type=carla.LaneType.Driving)
    if wp is None or wp.is_junction:raise RuntimeError('CUT tail anchor is not a nonjunction Driving lane')
    lane=(wp.road_id,wp.lane_id);added=0.;records=[]
    while added < case['target_tail_extension_m']:
        choices=wp.next(1.)
        if len(choices)!=1:raise RuntimeError('CUT tail extension has missing/ambiguous continuation')
        nxt=choices[0];q=nxt.transform.location
        if nxt.is_junction or nxt.lane_type!=carla.LaneType.Driving or (nxt.road_id,nxt.lane_id)!=lane or nxt.lane_width<3.:
            raise RuntimeError('CUT tail extension reaches junction/lane change/narrow lane; no run started')
        prev=path[-1];step=math.hypot(q.x-prev['x'],q.y-prev['y'])
        if not .1<step<1.5:raise RuntimeError('CUT tail discontinuity')
        yaw=nxt.transform.rotation.yaw
        if abs((yaw-prev['yaw']+180)%360-180)>5:raise RuntimeError('CUT tail curvature exceeds development contract')
        path.append(dict(x=q.x,y=q.y,z=q.z,yaw=yaw));added+=step;wp=nxt
        records.append(dict(road_id=wp.road_id,lane_id=wp.lane_id,s=wp.s,lane_width=wp.lane_width))
    gap=math.hypot(path[-1]['x']-case['ego_path'][-1]['x'],path[-1]['y']-case['ego_path'][-1]['y'])
    if gap<30:raise RuntimeError('CUT tail endpoint clearance insufficient')
    assert path[:old_count]==case['target_path']
    digest=hashlib.sha256(json.dumps(path,sort_keys=True).encode()).hexdigest()
    return revised,dict(accepted=True,original_points=old_count,added_length_m=added,endpoint_distance_from_ego_end_m=gap,path_sha256=digest,waypoints=records,scope='Map lane continuity only; runtime tracking and body occupancy still require review')

def event_review(case,rows):
    moving=[r for r in rows if r['target']['speed']>.15]
    first=next((r for r in rows if r.get('active')),None)
    return dict(revision=case.get('event_revision'),trigger_observed=first is not None,trigger_reason=first.get('trigger_reason') if first else None,trigger_elapsed=first['elapsed'] if first else None,target_motion_observed=bool(moving),target_max_progress=max([r['target_s'] for r in rows] or [0]),target_endpoint_completed=any(r.get('target_path_completed') for r in rows),scope='Event exposure diagnostics, not collision risk or safety approval',automatic_safety_pass=False)
