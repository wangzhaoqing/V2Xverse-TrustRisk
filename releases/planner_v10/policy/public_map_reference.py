"""Append a unique public lane continuation at the published route endpoint.

No simulator connection or actor enumeration is performed. The caller
supplies the already published world route, own measured transform, public
map and the same world-to-local function used by planning. Map ``next`` is
topological continuation, not a navigation choice: multiple successors
end support rather than selecting a branch or extrapolating.
Every returned extension point is an actual public-map waypoint. The normal
whole-body road, kinematic and timed-contact gates must still check any plan.
"""
import hashlib
import json
import math

import numpy as np


TRIGGER_REMAINING_M = 16.
MAX_EXTENSION_M = 15.
STEP_M = .25
ENDPOINT_TOLERANCE_M = .5
INITIAL_DIRECTION_DOT = math.cos(math.radians(20.))
SUCCESSOR_DIRECTION_DOT = math.cos(math.radians(20.))
RECOVERY_REFERENCE_DISTANCE_M = 28.
RECOVERY_MINIMUM_SUPPORT_M = .1
RECOVERY_FIRST_TANGENT_FORWARD = .2


def reference_array_sha256(value):
    """Shape JSON, NUL, C-order little-endian float64, as road_horizon."""
    array=np.asarray(value,dtype='<f8',order='C')
    shape=json.dumps(list(array.shape),separators=(',',':')).encode('ascii')
    return hashlib.sha256(shape+b'\0'+array.tobytes(order='C')).hexdigest()


def _points(value):
    result=np.asarray(value,dtype=float)
    if (result.ndim!=2 or result.shape[1]!=2 or len(result)<2
            or not np.isfinite(result).all()):
        raise ValueError('Finite Nx2 local reference required')
    return result


def _world_route(value):
    if len(value)<2:raise ValueError('Published world route requires two points')
    if isinstance(value[0],dict):
        result=np.asarray([[float(p['x']),float(p['y']),float(p.get('z',0.))] for p in value])
    else:
        result=np.asarray(value,dtype=float)
        if result.ndim==2 and result.shape[1]==2:
            result=np.column_stack((result,np.zeros(len(result))))
    if result.ndim!=2 or result.shape[1]!=3 or not np.isfinite(result).all():
        raise ValueError('Finite published world xyz route required')
    keep=np.r_[True,np.linalg.norm(np.diff(result[:,:2],axis=0),axis=1)>1e-6]
    result=result[keep]
    if len(result)<2:raise ValueError('Published route has no nonzero segment')
    return result


def _xy(waypoint):
    location=waypoint.transform.location
    value=np.asarray([float(location.x),float(location.y)])
    if not np.isfinite(value).all():raise ValueError('Nonfinite public map waypoint')
    return value


def _forward(waypoint):
    direction=waypoint.transform.get_forward_vector()
    value=np.asarray([float(direction.x),float(direction.y)])
    length=float(np.linalg.norm(value))
    if not np.isfinite(value).all() or length<.9:
        raise ValueError('Invalid public map heading')
    return value/length


def _driving(waypoint):
    value=getattr(waypoint,'lane_type',None)
    text=str(value).lower()
    return text=='driving' or text.endswith('.driving') or (not isinstance(value,bool) and value==1)


def _junction(waypoint):
    # Missing public junction metadata is unknown, not permission to continue.
    return bool(getattr(waypoint,'is_junction',getattr(waypoint,'is_intersection',True)))


def _key(waypoint):
    return [getattr(waypoint,name,None) for name in ('road_id','section_id','lane_id')]


def _remaining(route,position):
    delta=np.diff(route[:,:2],axis=0);lengths=np.linalg.norm(delta,axis=1)
    u=np.clip(np.sum((position-route[:-1,:2])*delta,axis=1)/lengths**2,0.,1.)
    nearest=route[:-1,:2]+u[:,None]*delta
    index=int(np.argmin(np.linalg.norm(nearest-position,axis=1)))
    return float(lengths[index:].sum()-u[index]*lengths[index])


def _projection(points,position):
    delta=np.diff(points,axis=0);lengths=np.linalg.norm(delta,axis=1)
    if len(lengths)==0 or np.min(lengths)<=1e-6:
        raise ValueError('Nondegenerate public support segments required')
    raw=np.sum((position-points[:-1])*delta,axis=1)/lengths**2
    clipped=np.clip(raw,0.,1.)
    projected=points[:-1]+clipped[:,None]*delta
    index=int(np.argmin(np.linalg.norm(projected-position,axis=1)))
    arc=np.r_[0.,np.cumsum(lengths)]
    return dict(segment_index=index,unclamped_u=float(raw[index]),clipped_u=float(clipped[index]),
        station_m=float(arc[index]+clipped[index]*lengths[index]),
        closest_world_xy=projected[index].tolist(),
        distance_m=float(np.linalg.norm(projected[index]-position))),arc


def recover_terminal_reference(public_route_world,ego_transform,road_map,transform_fn,
                               origin_road_support=None, lateral_rejoin=False):
    """Recover exhausted *current* navigation support near its fixed endpoint.

    The caller must use this only after its same-frame valid navigation
    provider returned None/fewer than two points, never after a stale/invalid
    provider exception. We retain the original route's final 16 m suffix,
    call the existing unique .25 m map continuation (at most 15 m), and then
    apply the same projection/forward sampling convention as public NAV.
    In the risk-active continuous-road-cost planner, lateral_rejoin makes
    reference availability independent of ego lateral distance and heading.
    A published objective need not already align with the measured vehicle;
    the SE(2) search solves that transition with its actual steering dynamics. The
    reference is a navigation objective, not a certified executable path.
    The optimizer scores deviation and checks measured-body contact itself.
    Behind-ego source points remain provenance only, never returned planning
    support. All interpolation is inside an already published/map polyline;
    no straight extrapolation, new route goal or prediction time is created.
    """
    route=_world_route(public_route_world)
    position=np.asarray([float(ego_transform.location.x),float(ego_transform.location.y)])
    if not np.isfinite(position).all():raise ValueError('Invalid own transform')
    direction=route[-1,:2]-route[-2,:2];direction/=np.linalg.norm(direction)
    raw_forward=ego_transform.get_forward_vector()
    forward=np.asarray([float(raw_forward.x),float(raw_forward.y)])
    norm=float(np.linalg.norm(forward))
    if not np.isfinite(forward).all() or norm<.9:raise ValueError('Invalid own public reference heading')
    forward/=norm
    route_projection,route_arc=_projection(route[:,:2],position)
    endpoint_distance=float(np.linalg.norm(position-route[-1,:2]))
    remaining=float(route_arc[-1]-route_projection['station_m'])
    heading_dot=float(np.dot(forward,direction))
    proof=dict(method='terminal_published_route_recovery_v2',attempted=True,recovered=False,
        reason='terminal_reference_not_recovered',
        inputs='fixed_published_world_route_own_transform_public_map_only',
        scope='bounded_spatial_map_support_not_navigation_goal_or_prediction_extension',
        published_route_sha256=reference_array_sha256(route),published_route_points=len(route),
        published_endpoint_world=route[-1].tolist(),
        endpoint_distance_m=endpoint_distance,
        route_projection=route_projection,projected_remaining_m=remaining,
        trigger_remaining_m=TRIGGER_REMAINING_M,own_heading_dot=heading_dot,
        minimum_heading_dot=INITIAL_DIRECTION_DOT,reference_distance_limit_m=RECOVERY_REFERENCE_DISTANCE_M,
        minimum_support_m=RECOVERY_MINIMUM_SUPPORT_M,step_m=STEP_M,
        first_tangent_minimum_forward=RECOVERY_FIRST_TANGENT_FORWARD,
        map_extension=None)
    def reject(reason):
        proof['reason']=reason
        return None,proof
    # The unique public continuation is the actual support boundary. A 2 m
    # endpoint ball incorrectly discarded that support while the vehicle
    # was still on it during encounter clearance. This cheap outer bound
    # only avoids querying topology for an obviously unrelated own pose.
    if endpoint_distance>TRIGGER_REMAINING_M+MAX_EXTENSION_M:
        return reject('own_pose_outside_terminal_support_outer_bound')
    if remaining>=TRIGGER_REMAINING_M:
        return reject('published_route_not_terminal')
    if heading_dot<INITIAL_DIRECTION_DOT and not lateral_rejoin:
        return reject('own_heading_not_forward_on_terminal_route')
    base_index=max(0,int(np.searchsorted(route_arc,route_arc[-1]-TRIGGER_REMAINING_M,side='left'))-1)
    base=route[base_index:].copy()
    base_local=np.asarray(transform_fn(base[:,:2],ego_transform),dtype=float)
    if base_local.shape!=(len(base),2) or not np.isfinite(base_local).all():
        raise ValueError('Invalid shared recovery world-to-local conversion')
    proof.update(base_start_index=base_index,base_world_xyz=base.tolist(),
        base_world_sha256=reference_array_sha256(base),base_local=base_local.tolist(),
        base_local_sha256=reference_array_sha256(base_local))
    _,extension=extend_terminal_reference(base_local,route,ego_transform,road_map,transform_fn)
    proof['map_extension']=extension
    if (not extension['extended'] or extension['reason'] not in
            ('maximum_extension_reached','public_lane_ended')):
        return reject('terminal_map_extension_unavailable_or_ambiguous')
    appended=np.asarray(extension['appended_world'],dtype=float)
    support=np.vstack((base[:,:2],appended))
    projection,arc=_projection(support,position)
    width=float(extension.get('anchor_lane_width_m',0.))
    if not math.isfinite(width) or width<=0.:
        return reject('terminal_public_lane_width_unavailable')
    # Projection must be inside the finite published/map polyline and its
    # public lane corridor. Clamping a far-past pose to the last point is
    # never permission to extrapolate further.
    proof.update(support_projection=projection,maximum_cross_track_m=.5*width)
    if ((projection['segment_index']==0 and projection['unclamped_u'] < -1e-6)
            or (projection['segment_index']==len(support)-2 and projection['unclamped_u'] > 1.+1e-6)):
        return reject('own_pose_beyond_finite_terminal_support')
    proof['lateral_admission'] = ('optimizer_continuous_road_cost' if lateral_rejoin
                                  else 'legacy_directed_corridor')
    if projection['distance_m']>.5*width and not lateral_rejoin:
        # The fixed route permits marked adjacent lanes as well as its
        # centre lane. A current whole-body directed-corridor road result
        # allows a legal lateral rejoin from that permitted lane. The finite
        # endpoint/map support, direction and all path safety checks remain.
        legal_origin = (isinstance(origin_road_support,dict)
            and origin_road_support.get('ok') is True
            and origin_road_support.get('contract')=='public_pavement_nonexpanding_body_reentry_v5'
            and origin_road_support.get('reason')=='directed_route_center_wheel_support_and_physical_body_pavement')
        if not legal_origin:
            return reject('own_pose_outside_terminal_public_lane_corridor')
        proof['permitted_adjacent_origin_road_support']=origin_road_support
    available=float(arc[-1]-projection['station_m'])
    supported=min(RECOVERY_REFERENCE_DISTANCE_M,available)
    proof.update(support_world_xy=support.tolist(),support_world_sha256=reference_array_sha256(support),
        support_projection=projection,support_arc_m=float(arc[-1]),available_ahead_m=available,
        sampled_support_m=supported)
    if supported<RECOVERY_MINIMUM_SUPPORT_M:
        return reject('insufficient_forward_terminal_map_support')
    offset=min(STEP_M,supported/3.)
    count=max(3,int(math.ceil(supported/STEP_M)))
    stations=projection['station_m']+np.linspace(offset,supported,count)
    sampled=np.column_stack([np.interp(stations,arc,support[:,axis]) for axis in range(2)])
    local=np.asarray(transform_fn(sampled,ego_transform),dtype=float)
    if local.shape!=(len(sampled),2) or not np.isfinite(local).all():
        raise ValueError('Invalid shared sampled terminal world-to-local conversion')
    first=local[1]-local[0];length=float(np.linalg.norm(first))
    tangent_forward=float(first[1]/length) if length>1e-6 else 0.
    proof.update(sample_start_offset_m=offset,sample_count=count,sample_stations_m=stations.tolist(),
        sampled_world_xy=sampled.tolist(),sampled_world_sha256=reference_array_sha256(sampled),
        reference_sha256=reference_array_sha256(local),
        first_tangent_forward=tangent_forward,first_local_forward_m=float(local[0,1]),
        sample_rule='projection_s_plus_linspace_min_step_or_support_over_3_to_support',
        behind_source_is_provenance_only=True,original_navigation_goal_unchanged=True,
        original_prediction_horizon_unchanged=True)
    if tangent_forward<=RECOVERY_FIRST_TANGENT_FORWARD and not lateral_rejoin:
        return reject('terminal_reference_first_tangent_not_forward')
    proof.update(recovered=True,reason='terminal_public_map_reference_recovered')
    return local,proof


def extend_terminal_reference(reference,public_route_world,ego_transform,road_map,transform_fn,
                              remaining_m=None,extension_m=MAX_EXTENSION_M,step_m=STEP_M):
    """Return ``(local_reference_copy, JSON_provenance)`` without side effects.

    ``transform_fn(world_xy, ego_transform)`` must be the caller's existing
    [right, positive-forward] transform. ``road_map.get_waypoint`` receives a
    location constructed with the same class as ``ego_transform.location``;
    this avoids importing CARLA and supports simple map doubles in tests.
    An optional remaining distance may narrow, never widen, eligibility:
    both it and remaining arc from the published route must be below 16 m.
    The map query is for the actual published endpoint, never the ego's
    adjacent bypass lane. Extension is at most 15 m and uses .25 m next().
    """
    local=_points(reference).copy();route=_world_route(public_route_world)
    extension_m=float(extension_m);step_m=float(step_m)
    if (not math.isfinite(extension_m+step_m) or not 0.<extension_m<=MAX_EXTENSION_M
            or abs(step_m-STEP_M)>1e-9):
        raise ValueError('Terminal support requires .25 m steps and at most 15 m extension')
    position=np.asarray([float(ego_transform.location.x),float(ego_transform.location.y)])
    if not np.isfinite(position).all():raise ValueError('Invalid own transform')
    actual_remaining=_remaining(route,position)
    requested_remaining=actual_remaining if remaining_m is None else float(remaining_m)
    if not math.isfinite(requested_remaining) or requested_remaining<0.:
        raise ValueError('Invalid remaining public route distance')
    proof=dict(method='unique_directed_public_lane_endpoint_continuation_v2',
        extended=False,reason='remaining_route_not_terminal',remaining_m=requested_remaining,
        projected_remaining_m=actual_remaining,trigger_remaining_m=TRIGGER_REMAINING_M,
        maximum_extension_m=extension_m,step_m=step_m,extension_arc_m=0.,
        published_endpoint_world=route[-1].tolist(),appended_world=[],waypoint_lane_keys=[],
        inputs='published_world_route_own_transform_public_map_only',
        scope='spatial_map_support_not_new_navigation_or_prediction_horizon')
    def finish(reason,points=None,distance=0.):
        proof.update(reason=reason,extended=bool(points),extension_arc_m=float(distance))
        if not points:return local,proof
        extra=np.asarray(transform_fn(np.asarray(points,dtype=float),ego_transform),dtype=float)
        if extra.shape!=(len(points),2) or not np.isfinite(extra).all():
            raise ValueError('Invalid shared world-to-local conversion')
        return np.vstack((local,extra)),proof
    if max(actual_remaining,requested_remaining)>=TRIGGER_REMAINING_M:
        return finish('remaining_route_not_terminal')
    endpoint_local=np.asarray(transform_fn(route[-2:,:2],ego_transform),dtype=float)
    if endpoint_local.shape!=(2,2) or not np.isfinite(endpoint_local).all():
        raise ValueError('Invalid shared endpoint transform')
    endpoint_error=float(np.linalg.norm(local[-1]-endpoint_local[-1]))
    proof['reference_endpoint_error_m']=endpoint_error
    if endpoint_error>ENDPOINT_TOLERANCE_M:return finish('reference_does_not_reach_published_endpoint')
    reference_tangent=local[-1]-local[-2]
    expected_tangent=endpoint_local[-1]-endpoint_local[-2]
    if min(np.linalg.norm(reference_tangent),np.linalg.norm(expected_tangent))<1e-6:
        return finish('endpoint_direction_unavailable')
    direction_dot=float(np.dot(reference_tangent,expected_tangent)/
                        (np.linalg.norm(reference_tangent)*np.linalg.norm(expected_tangent)))
    proof['reference_endpoint_direction_dot']=direction_dot
    if direction_dot<INITIAL_DIRECTION_DOT:return finish('reference_endpoint_direction_mismatch')
    endpoint=route[-1,:2];route_direction=route[-1,:2]-route[-2,:2]
    route_direction/=np.linalg.norm(route_direction)
    try:
        location=type(ego_transform.location)(x=float(route[-1,0]),y=float(route[-1,1]),z=float(route[-1,2]))
        cursor=road_map.get_waypoint(location,project_to_road=False)
    except (AttributeError,RuntimeError,TypeError,ValueError) as error:
        proof['map_error']=type(error).__name__+': '+str(error)
        return finish('published_endpoint_map_query_failed')
    if cursor is None:return finish('published_endpoint_has_no_waypoint')
    if not _driving(cursor):return finish('published_endpoint_not_driving')
    cursor_xy=_xy(cursor);forward=_forward(cursor)
    anchor_error=float(np.linalg.norm(cursor_xy-endpoint))
    proof.update(anchor_error_m=anchor_error,anchor_lane_key=_key(cursor),
                 anchor_lane_width_m=float(getattr(cursor,'lane_width',0.)),
                 anchor_direction_dot=float(np.dot(forward,route_direction)))
    if anchor_error>ENDPOINT_TOLERANCE_M:return finish('map_anchor_far_from_published_endpoint')
    if np.dot(forward,route_direction)<INITIAL_DIRECTION_DOT:
        return finish('map_anchor_direction_mismatch')
    points=[];distance=0.;seen={tuple(np.round(cursor_xy,6))};reason='maximum_extension_reached'
    # A junction flag is not a branch. next() still has to supply exactly
    # one directed continuation; no turn is chosen beyond the published goal.
    # next() supplies legal longitudinal topology. Never choose among even
    # one driving and one non-driving alternative: a branch is ambiguous.
    for _ in range(int(math.ceil(extension_m/step_m))+2):
        try:options=list(cursor.next(step_m) or [])
        except (AttributeError,RuntimeError,TypeError,ValueError) as error:
            proof['map_error']=type(error).__name__+': '+str(error)
            reason='public_successor_query_failed';break
        if len(options)!=1:
            reason='ambiguous_public_successor' if options else 'public_lane_ended';break
        following=options[0]
        if not _driving(following):reason='successor_not_driving';break
        following_xy=_xy(following);following_forward=_forward(following)
        if (np.dot(forward,following_forward)<SUCCESSOR_DIRECTION_DOT
                or np.dot(route_direction,following_forward)<=0.):
            reason='successor_direction_mismatch';break
        chord=following_xy-cursor_xy;chord_length=float(np.linalg.norm(chord))
        if (chord_length<1e-6 or chord_length>2.*step_m+1e-6
                or np.dot(chord,forward)<=0.):
            reason='disconnected_or_backward_successor';break
        key=tuple(np.round(following_xy,6))
        if key in seen:reason='public_successor_loop';break
        # Include the actual seam from published endpoint in the budget. Do
        # not interpolate a synthetic last point if the next real point is
        # outside the remaining support budget.
        increment=float(np.linalg.norm(following_xy-(endpoint if not points else np.asarray(points[-1]))))
        if distance+increment>extension_m+1e-7:break
        points.append(following_xy.tolist());distance+=increment;seen.add(key)
        proof['appended_world'].append(following_xy.tolist())
        proof['waypoint_lane_keys'].append(_key(following))
        cursor,cursor_xy,forward=following,following_xy,following_forward
        if distance>=extension_m-1e-6:break
    return finish(reason,points,distance)
