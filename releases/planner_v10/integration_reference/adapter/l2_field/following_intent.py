"""Recognize a stopped in-route leader before treating it as a bypass obstacle.

Inputs are current perception tracks, the public route and own measured
motion. A short, close, controlled following stop establishes yielding;
afterwards the ordinary legal lateral search may consider a persistent
obstruction. No benchmark event, actor identity or scenario class is read.
"""
import math
import numpy as np


GAP_M = 3.
STOP_BAND_M = .5
APPROACH_DECELERATION_MPS2 = 2.
YIELD_SECONDS = 1.5
STOP_SPEED_MPS = .01
LEADER_SPEED_MPS = .5


def update(session, tracks, reference, actor):
    route = np.asarray(reference, dtype=float)
    delta = np.diff(route, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    valid = lengths > 1e-6
    starts,delta,lengths = route[:-1][valid],delta[valid],lengths[valid]
    if not len(lengths):
        return dict(required=False, reason='no_public_route_segment')
    arc = np.r_[0.,np.cumsum(lengths)]
    origin = np.clip(np.sum(-starts*delta,axis=1)/lengths**2,0.,1.)
    closest = int(np.argmin(np.linalg.norm(starts+origin[:,None]*delta,axis=1)))
    own_station = float(arc[closest]+origin[closest]*lengths[closest])
    own_length,own_width = session._effective_extent
    choices = []
    for track in tracks:
        if (track.get('source') == 'low_lidar' or track.get('label') != 0
                or track.get('hits',0) < 3 or track.get('age',float('inf')) > .4
                or track.get('confidence',0.) < .5):
            continue
        xy = np.asarray(track['xy'],dtype=float)
        duration = (len(xy)-1)*session.manager.prediction_dt
        speed = float(np.linalg.norm(xy[-1]-xy[0])/duration) if duration>0. else float('inf')
        if speed > LEADER_SPEED_MPS:
            continue
        fraction = np.clip(np.sum((xy[0]-starts)*delta,axis=1)/lengths**2,0.,1.)
        projected = starts+fraction[:,None]*delta
        index = int(np.argmin(np.linalg.norm(projected-xy[0],axis=1)))
        tangent = delta[index]/lengths[index]
        direction = np.asarray([math.sin(track['yaw']),math.cos(track['yaw'])])
        if abs(float(direction@tangent)) < math.cos(math.radians(30.)):
            continue
        station = float(arc[index]+fraction[index]*lengths[index]-own_station)
        lateral = float(np.linalg.norm(projected[index]-xy[0]))
        half_length,half_width = map(float,track['extent'])
        if (station <= 0. or lateral > own_width+half_width
                or half_length < 1.2):
            continue
        gap = station-float(own_length)-half_length
        if gap < -STOP_BAND_M:
            continue
        choices.append((station,lateral,-int(track['hits']),track,xy[0],gap))
    if not choices:
        return dict(required=False, reason='no_observed_stopped_in_route_leader')
    _,lateral,_,track,local,gap = min(choices,key=lambda item:item[:3])
    # Yielding is a driving preference, never authority to ignore an unsafe
    # stopping position. A closing actor behind can make the proposed wait
    # infeasible; retain the full legal motion search in that situation.
    rear_conflicts = []
    wait_horizon = 2.+YIELD_SECONDS
    for other in tracks:
        if other.get('source')=='low_lidar' or other.get('hits',0)<2:
            continue
        xy = np.asarray(other['xy'],dtype=float)
        duration = (len(xy)-1)*session.manager.prediction_dt
        velocity = (xy[-1]-xy[0])/duration if duration>0. else np.zeros(2)
        if xy[0,1]>=0. or velocity[1]<=.1:
            continue
        cosine,sine = abs(math.cos(other['yaw'])),abs(math.sin(other['yaw']))
        length,width = other['extent']
        longitudinal = length*cosine+width*sine
        transverse = width*cosine+length*sine
        if abs(xy[0,0])>own_width+transverse:
            continue
        rear_gap = -float(own_length)-float(xy[0,1]+longitudinal)
        arrival = max(0.,rear_gap)/float(velocity[1])
        if arrival<=wait_horizon:
            rear_conflicts.append(dict(source=other['source'],id=other['id'],
                stationary_wait_ttc_s=arrival,rear_gap_m=rear_gap,
                observed_approach_mps=float(velocity[1])))
    if rear_conflicts:
        return dict(required=False,reason='closing_rear_actor_conflicts_with_yield_wait',
            recovery_required=True,rear_conflicts=rear_conflicts,
            scope='relax_behavior_preference_only; unchanged road/contact checks decide actual motion')
    pose = actor.get_transform()
    world = session.manager._local_to_world(local[None,:],pose)[0]
    memory = getattr(session,'_round_leader_yields',[])
    memory = [item for item in memory if np.linalg.norm(item['world_xy']-world)<60.]
    matched = next((item for item in memory if np.linalg.norm(item['world_xy']-world)<2.),None)
    now = float(session.manager._current_timestamp)
    if matched is None:
        matched = dict(world_xy=world.copy(), stopped_since=None,last_seen=now, yielded=False)
        memory.append(matched)
    close = gap <= GAP_M+STOP_BAND_M
    stopped = float(session.manager._current_ego_speed) < STOP_SPEED_MPS
    if close and stopped:
        if matched['stopped_since'] is None or now-matched['last_seen']>.3:
            matched['stopped_since'] = now
        if now-matched['stopped_since'] >= YIELD_SECONDS-1e-6:
            matched['yielded'] = True
    else:
        matched['stopped_since'] = None
    matched['last_seen'] = now
    session._round_leader_yields = memory[-8:]
    remaining = max(0.,gap-GAP_M)
    cap = 0. if remaining<=STOP_BAND_M else math.sqrt(2.*APPROACH_DECELERATION_MPS2*remaining)
    return dict(required=not matched['yielded'],reason='yield_before_lateral_bypass',
        source='observed_perception_vehicle_and_public_route_only',
        perceived_source=track['source'],perceived_id=track['id'],gap_m=gap,
        lateral_route_error_m=lateral,desired_gap_m=GAP_M,target_cap_mps=cap,
        yield_observed=matched['yielded'],
        stopped_seconds=0. if matched['stopped_since'] is None else now-matched['stopped_since'],
        required_stopped_seconds=YIELD_SECONDS,
        legal_bypass_after_yield='ordinary_unchanged_road_and_contact_search')
