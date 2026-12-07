"""Release bypass steering only to the route that actually owns the controller."""
import copy
import math

import numpy as np

from .lattice import make_candidate, _own_limits


NOMINAL_EXECUTION_SOURCE = 'NAV_PP_V1_held_nominal_steer_v1'


def nominal_execution_candidate(manager, module, selected, actor):
    """Model NAV's actual current steer independently of native diagnostics.

    NAV_PP supplies manager._nominal_steer/_nominal_curvature from its real
    public-route preview. The dense analytic circle removes a coarse chord
    representation artifact, not the native geometry or its diagnosis. This
    is a held-steer two-second model, NOT a prediction that NAV feedback will
    keep this steer after the first .2 s decision interval. The caller must
    separately check road/contact and bind the returned NAV control.

    Return None when the exact native command speed is physically infeasible.
    Invalid current execution data raises ValueError; no guessed controller
    physics or neural-waypoint identity is substituted.
    """
    if actor is None or actor is not getattr(manager,'_current_ego_actor',None):
        raise ValueError('Current ego actor required for nominal execution')
    try:
        steer=float(manager._nominal_steer)
        curvature=float(manager._nominal_curvature)
        raw_speed=float(manager._current_ego_speed)
        target=float(selected.command_speed)
    except (AttributeError,TypeError,ValueError) as error:
        raise ValueError('Missing actual NAV preview: '+str(error))
    if (not np.isfinite(steer+curvature+raw_speed+target)
            or not -1.<=steer<=1. or target<=0.):
        raise ValueError('Invalid actual NAV execution state')
    _,physics=_own_limits(manager)
    if physics is None:
        raise ValueError('Actual NAV physics unavailable')
    wheelbase,maximum,curve=physics
    speed=max(0.,raw_speed)
    scale=float(np.interp(speed*3.6,[p[0] for p in curve],[p[1] for p in curve])) if curve else 1.
    mapped=math.tan(steer*maximum*scale)/wheelbase
    error=abs(mapped-curvature)
    if not np.isfinite(mapped) or error>1e-12:
        raise ValueError('Nominal steer/curvature differs from actual NAV physical mapping')
    raw_xy=np.asarray(selected.waypoints,dtype=float)
    raw_geometry=np.asarray(selected.path.points,dtype=float)
    raw_bounds=[np.asarray(p,dtype=float) for p in selected.execution_bounds]
    if (raw_xy.shape!=(10,2) or raw_geometry.ndim!=2 or raw_geometry.shape[1]!=2
            or len(raw_bounds)!=2 or any(p.shape!=(10,2) for p in raw_bounds)
            or not all(np.isfinite(p).all() for p in [raw_xy,raw_geometry]+raw_bounds)):
        raise ValueError('Complete unchanged native diagnostic arrays required')
    horizon=10.*float(manager.planner_dt)
    if abs(horizon-2.)>1e-6:
        raise ValueError('Nominal execution requires the two-second original clock')
    # All declared profiles are bounded by this speed. The extra .25 m is
    # geometric support, not an obstacle or comfort padding.
    support=max(1.,horizon*max(speed,target+8.*float(manager.planner_dt))+.25)
    stations=np.unique(np.r_[.01,.02,np.arange(.1,support,.1),support])
    geometry=module.curvature_path(stations,curvature)
    candidate=make_candidate(manager,module,geometry,target)
    if candidate is None or candidate.command_speed!=target:
        return None
    candidate.path.name='nav_nominal_execution'
    candidate.profile.name=selected.profile.name
    own_physics=dict(wheelbase_m=wheelbase,maximum_steer_angle_rad=maximum,
                     steering_curve_kmh=[[float(x),float(y)] for x,y in curve])
    proof=dict(execution_source=NOMINAL_EXECUTION_SOURCE,
        nominal_steer=steer,nominal_curvature=curvature,
        mapped_curvature_inv_m=mapped,curvature_mapping_error_inv_m=error,
        initial_speed_mps=speed,raw_initial_speed_mps=raw_speed,
        exact_native_target_speed_mps=target,own_physics=own_physics,
        support_distance_m=support,geometry_spacing_m=.1,near_origin_stations_m=[.01,.02],
        geometry_model='analytic_constant_executed_nominal_curvature',
        horizon_steps=10,horizon_s=horizon,dt=float(manager.planner_dt),
        nominal_acceleration_mps2=float(getattr(manager,'progressive_nominal_acceleration',1.5)),
        nominal_deceleration_mps2=float(manager.comfortable_deceleration),
        nominal_response_latency_s=float(manager.response_latency),
        fast_target_speed_mps=target+8.*float(manager.planner_dt),
        fast_acceleration_mps2=8.,fast_deceleration_mps2=float(manager.comfortable_deceleration),
        fast_response_latency_s=0. if target+8.*float(manager.planner_dt)>=speed else .3,
        slow_target_speed_mps=0.,slow_deceleration_mps2=13.,slow_response_latency_s=0.,
        controller_input_xy_is_execution_rollout=False,
        native_selected_name=selected.name,native_command_speed=target,
        raw_native_xy=raw_xy.tolist(),raw_native_geometry=raw_geometry.tolist(),
        raw_native_bounds=[p.tolist() for p in raw_bounds],native_diagnostics_preserved=True,
        execution_scope='actual_first_NAV_steer_with_two_second_held_curvature_model')
    candidate.nominal_execution_proof=proof
    # Packed() retains these parameters; raw diagnostic arrays are kept only
    # in the separate proof to avoid pretending controller inputs changed.
    candidate.kinematic_proof.update({k:v for k,v in proof.items()
        if k not in ('raw_native_xy','raw_native_geometry','raw_native_bounds')})
    return candidate


def route_alignment(reference, extent=(2.45, 1.065), lane_width=3.5):
    """Measured ego-to-public-route cross-track and tangent heading errors.

    References use the common ego frame [right, forward]. The first route
    station is ahead of ego, so use its tangent's projection, not its radius.
    """
    p = np.asarray(reference, dtype=float)
    if p.shape != (10, 2) or not np.isfinite(p).all():
        return dict(ok=False, reason='public_route_missing')
    tangent = p[1]-p[0]
    length = float(np.linalg.norm(tangent))
    if length < .1 or tangent[1] <= 0.:
        return dict(ok=False, reason='public_route_not_forward')
    tangent /= length
    normal = np.array([tangent[1], -tangent[0]])
    lateral = abs(float(np.dot(p[0], normal)))
    heading = abs(math.degrees(math.atan2(tangent[0], tangent[1])))
    # A fixed 0.25 m center error prolonged low-speed ownership despite a
    # settled, fully contained vehicle. Bound center error AND actual projected
    # body margin; the nominal future footprint remains a separate road veto.
    length, width = extent
    half_body = length*abs(tangent[0])+width*abs(tangent[1])
    margin = .5*float(lane_width)-lateral-half_body
    ready = bool(lateral <= .35 and heading <= 5. and margin >= .15)
    return dict(ok=ready,
                reason='public_route_settled' if ready
                       else 'public_route_not_settled',
                lateral_error_m=lateral, heading_error_deg=heading,
                body_margin_m=float(margin), lane_width_m=float(lane_width))


def install(agent, manager, module):
    """Retain checked lane return/follow until nominal execution is aligned.

    The native handoff previously accepted two of four projected samples on
    the temporary lane. NAV_PP then steered straight across the lane at its
    2.5 m lookahead. No scene actor state enters this guard: only the same
    measured public navigation reference used by NAV_PP and existing road
    footprint validation. Native collision and manoeuvre arbitration remain.
    """
    aligned = manager._planner_route_aligned
    guarded = manager._guarded_forward_handoff_ready
    profiles = manager._motion_profiles_for_path

    def execution_ready(raw, ego):
        reference = agent._tr_recovery_route_path(agent.step)
        _, _, lane, _ = manager._current_waypoint_and_transform(ego)
        proof = (route_alignment(reference, manager._ego_extent(), lane.lane_width)
                 if lane is not None else dict(ok=False, reason='handoff_lane_missing'))
        if proof['ok']:
            road = module.validate_road(manager, raw, ego)
            proof.update(ok=bool(road['ok']), nominal_road=road)
            if not proof['ok']:
                proof['reason'] = 'nominal_execution_leaves_road'
        manager._field_handoff_proof = proof
        return proof['ok'], proof['reason']

    def planner_aligned(raw, ego, planner_target=None):
        ok, reason = aligned(raw, ego, planner_target=planner_target)
        if not ok:
            return ok, reason
        ready, why = execution_ready(raw, ego)
        return bool(ready), reason+':'+why

    def guarded_handoff(baseline, **kwargs):
        ready, reason = execution_ready(baseline.path.points, manager._current_ego_actor)
        if not ready:
            manager._post_bypass_forward_handoff_frames = 0
            return False, reason
        return guarded(baseline, **kwargs)

    def bounded_profiles(path):
        result = profiles(path)
        if manager._post_bypass_active and path.name == 'post_bypass_lane':
            # The native cruise profile used to escape the chosen bypass cap
            # as soon as the temporary lane was reached, before a safe rejoin.
            cap = getattr(manager, '_adaptive_speed_cap', None)
            cap = min(1.8, float(cap)) if cap is not None else 1.8
            result = [copy.copy(p) for p in result]
            for p in result:
                p.speed_cap = min(cap, float(getattr(p, 'speed_cap', cap)))
        return result

    manager._planner_route_aligned = planner_aligned
    manager._guarded_forward_handoff_ready = guarded_handoff
    manager._motion_profiles_for_path = bounded_profiles
