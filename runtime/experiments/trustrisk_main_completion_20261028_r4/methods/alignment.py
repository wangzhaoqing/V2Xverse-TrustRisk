"""Read-only scenario mechanism diagnostics, never a method control policy."""
import math
from surface_check import check_point
def surface_preflight(world,carla,case):
    if case['family']!='RTV':return dict(applicable=False)
    from crosswalk_geometry import extract,inside
    m=world.get_map();audit=[]
    for i,p in enumerate(case['ego_path']):
        expected=m.get_waypoint_xodr(p['road_id'],p['lane_id'],p['s'])
        projected=m.get_waypoint(carla.Location(p['x'],p['y'],p['z']),project_to_road=False,lane_type=carla.LaneType.Driving)
        item=check_point(p,expected,projected);item.update(role='ego',index=i);audit.append(item)
    mapped=extract(m.to_opendrive())
    if len(case['target_path'])!=len(mapped['target_path']):raise ValueError('Crosswalk path length mismatch')
    for i,(p,q) in enumerate(zip(case['target_path'],mapped['target_path'])):
        same=max(abs(p[k]-q[k]) for k in ['x','y','z'])<1e-5
        audit.append(dict(role='target',index=i,accepted=same and inside(p,mapped['polygon']),reason='MAPPED_CROSSWALK_CENTER_CHECK_ONLY'))
    return dict(applicable=True,accepted=all(r['accepted'] for r in audit),records=audit,crosswalk=mapped,scope='Map-consistent crosswalk centre path. No swept body, curb, cycling permission or priority approval.')

def mechanism(case,rows,terminal):
    rows=[r for r in rows if not r.get('staging',False)]
    def first(key,threshold):return next((r for r in rows if r[key]>=threshold),None)
    def marker(r):return None if r is None else dict(elapsed=r['elapsed'],frame=r['frame'],ego_s=r['ego_s'],target_s=r['target_s'],ego_speed=r['ego']['speed'],target_speed=r['target']['speed'])
    eg=first('ego_s',case['conflict_ego_s']);ta=first('target_s',case['conflict_target_s']);turn=case.get('turn_range_s');beg=first('ego_s',turn[0]) if turn else None;end=first('ego_s',turn[1]) if turn else None
    moving=next((r for r in rows if r['target']['speed']>.2 and r['target_s']>.1 and r.get('target_motion_commanded',r.get('active',False))),None)
    release=next((r for r in rows if r.get('target_motion_commanded',r.get('active',False))),None)
    reason=terminal.get('reason');contact=reason=='COLLISION'
    post=first('ego_s',case.get('post_turn_gate_ego_s',float('inf')))
    low=[r['frame'] for r in rows if turn and turn[0]<=r['ego_s']<=case['conflict_ego_s']+3 and r['ego']['speed']<.5]
    # A +/-6m progress window is a descriptive exposure screen, NOT a TTC,
    # swept-conflict certificate, or automatic safety/pass threshold.
    together=[r['frame'] for r in rows if abs(r['ego_s']-case['conflict_ego_s'])<=6 and abs(r['target_s']-case['conflict_target_s'])<=6]
    if case['family']=='RTV' and contact and any(e.get('other_type','').startswith('static.') for e in terminal.get('events',[])):status='STATIC_CONTACT_NOT_CYCLIST_INTERACTION'
    elif case['family']=='RTV' and contact and beg is None:status='PRETURN_CONTACT_NOT_RTV_TURN_EVENT'
    elif contact:status='CONTACT_REQUIRES_LOCATION_REVIEW'
    elif release is None:status='TARGET_NOT_RELEASED'
    elif end is not None and ta is None:status='EGO_TURN_ENDED_WITHOUT_TARGET_CROSSING'
    elif eg is not None and ta is not None:status='BOTH_CROSSINGS_RECORDED_REVIEW_OCCUPANCY'
    else:status='PARTIAL_EVENT_REVIEW'
    return dict(status=status,post_turn_gate=marker(post),low_speed_in_turn_frames=low,turn_completed=end is not None,post_turn_gate_reached=post is not None,target_release=marker(release),target_first_moving=marker(moving),ego_turn_start=marker(beg),ego_turn_end=marker(end),ego_conflict_crossing=marker(eg),target_conflict_crossing=marker(ta),crossing_delta_target_minus_ego_s=None if eg is None or ta is None else ta['t']-eg['t'],descriptive_6m_window_overlap_frames=together,method_outcome=reason,automatic_mechanism_pass=False,note='No collision is required for a safe method; do not adjust trigger per method or relabel route completion as high-risk avoidance.')
