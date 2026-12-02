"""Diagnostic reconstruction and explicit bounds for the L3 braking action.

This deliberately does not brake along the newly proposed lateral path.
Native L3 constructs its own constant-nominal-curvature rollout and applies
``manager._nominal_steer`` while braking. A failed verification remains an
explicit failed diagnostic, rather than a veto on a separately safe moving
candidate or an invented certificate for a different steering action.

The executed-steer variant explicitly widens the native motion envelope to
include immediate strong braking. Native nominal/fast motion and metrics
remain observations of the original model; the changed slow boundary and
its complete reconstruction inputs are recorded separately.
"""
import math

import numpy as np

from .lattice import make_candidate


CONTRACT = 'native_braking_rollout_v1'
MATCH_TOLERANCE = 1e-5
EXECUTED_SOURCE = 'executed_steer_hold_v1'
MAPPING_SOURCE = 'NAV_PP_V1/v2x_controller.preview_nominal'
IMMEDIATE_SLOW_CONTRACT = 'immediate_full_braking_lower_bound_v1'
IMMEDIATE_BRAKING_MPS2 = 13.


def _error(first, second):
    left, right = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if left.shape != right.shape or not left.size or not np.isfinite(left).all() or not np.isfinite(right).all():
        return None
    return float(np.max(np.abs(left-right)))


def native_braking_rollout(manager, module, actor):
    """Return the actual ten-knot native emergency candidate, with diagnostics.

    The native method currently uses the input array's length, not its points,
    and generates its own curvature geometry. The returned candidate and its
    native metrics, path, waypoints and execution bounds are never replaced.
    ``kinematic_proof.ok`` requires a feasible independently reconstructed
    lattice stop on that same geometry, matching all three trajectories.

    This verifies equivalence within the existing native braking model. It is
    not an additional identification or guarantee of unmodelled actuators.
    """
    candidate = manager._emergency_stop_candidate(
        np.zeros((10, 2), dtype=float), manager._physical_predictions, actor)
    try:
        steer = float(getattr(manager, '_nominal_steer', float('nan')))
    except (TypeError,ValueError):
        steer = float('nan')
    valid_steer = math.isfinite(steer) and -1. <= steer <= 1.
    candidate.backup_control = dict(steer=steer if math.isfinite(steer) else None,
                                    brake=1., throttle=0.)
    proof = dict(ok=False, contract=CONTRACT, diagnostic_only=True,
                 source='manager._emergency_stop_candidate',
                 steering_source='manager._nominal_steer',
                 native_steer_valid=valid_steer,
                 horizon_steps=10, horizon_s=float(manager.planner_dt)*10.,
                 match_tolerance_m=MATCH_TOLERANCE,
                 reason='native_braking_unvalidated')
    candidate.kinematic_proof = proof
    candidate.backup_advisory = True
    try:
        native_geometry = np.asarray(candidate.path.points, dtype=float)
        native_xy = np.asarray(candidate.waypoints, dtype=float)
        native_bounds = candidate.execution_bounds
        if (native_geometry.ndim != 2 or native_geometry.shape != (10,2)
                or native_xy.shape != (10,2) or len(native_bounds) != 2
                or not np.isfinite(native_geometry).all()
                or not np.isfinite(native_xy).all()
                or candidate.profile.kind != 'stop'
                or candidate.profile.name != 'emergency_stop'
                or not np.isfinite(candidate.command_speed)
                or abs(candidate.command_speed) > 1e-8):
            proof['reason']='invalid_native_braking_contract'
            return candidate
        reference = make_candidate(manager,module,native_geometry,0.,stop=True)
        if reference is None:
            proof['reason']='native_braking_dynamics_unproven'
            return candidate
        reference_proof = dict(reference.kinematic_proof)
        geometry_error = _error(native_geometry,reference.path.points)
        nominal_error = _error(native_xy,reference.waypoints)
        bounds_errors = [_error(a,b) for a,b in zip(native_bounds,reference.execution_bounds)]
        if len(bounds_errors) != 2:
            bounds_errors = [None,None]
        matches = all(error is not None and error<=MATCH_TOLERANCE
                      for error in [geometry_error,nominal_error]+bounds_errors)
        source_ok = reference_proof.get('ok') is True
        # Carry the independently computed physical limits, but never copy its
        # success bit before checking the actual native trajectories and steer.
        proof.update({key:value for key,value in reference_proof.items() if key!='ok'})
        proof.update(geometry_match_error_m=geometry_error,
                     nominal_match_error_m=nominal_error,
                     execution_bounds_match_error_m=bounds_errors,
                     source_geometry_unchanged=True,
                     ok=bool(valid_steer and source_ok and matches))
        proof['reason']=('native_braking_model_and_control_bound' if proof['ok'] else
                         'invalid_native_braking_steer' if not valid_steer else
                         'native_braking_rollout_mismatch' if not matches else
                         'native_braking_dynamics_unproven')
    except (AttributeError,TypeError,ValueError,RuntimeError,IndexError) as error:
        proof.update(ok=False,reason='native_braking_diagnostics_unavailable',
                     detail=type(error).__name__+': '+str(error))
    return candidate


def _executed_steering_mapping(manager, actor, steer):
    """Read the same four-wheel geometry and km/h curve used by NAV_PP_V1.

    In particular, wheelbase is the 3D distance between axle means, not the
    max/min wheel x-coordinate approximation used by some planning checks.
    Prefer the real controller's installed physics cache. Reading the wheel
    positions again at first L2 creates a different snapshot, even when the
    same axle formula is used. Standalone tools without that installed cache
    retain the own-actor fallback, with its provenance explicit.
    """
    if actor is None:
        raise ValueError('executed-steer braking requires the ego actor')
    key=(getattr(actor,'id',None),id(actor))
    prior=getattr(manager,'_executed_braking_physics',None)
    missing=object()
    installed=getattr(manager,'_progressive_execution_physics',missing)
    if installed is not missing:
        try:
            if not isinstance(installed,(tuple,list)) or len(installed)!=3:
                raise ValueError('expected installed wheelbase/maximum/curve tuple')
            wheelbase,maximum=float(installed[0]),float(installed[1])
            curve=sorted((float(point[0]),float(point[1])) for point in installed[2])
        except (AttributeError,TypeError,ValueError,IndexError) as error:
            raise ValueError('installed execution steering physics invalid: '+str(error))
        # An available but invalid execution cache is not permission to use a
        # fresh actor snapshot that differs from the actual controller.
        if (not math.isfinite(wheelbase+maximum) or wheelbase<=1.
                or not 0.<maximum<math.pi/2.
                or any(not math.isfinite(x+y) or x<0. or y<=0. for x,y in curve)
                or any(b[0]<=a[0] for a,b in zip(curve,curve[1:]))):
            raise ValueError('installed execution steering physics invalid')
        physics_source='controller._ego_steering_physics_install_cache'
    elif prior is not None and prior[0]==key:
        wheelbase,maximum,curve=prior[1]
        physics_source='actor.get_physics_control_snapshot'
    else:
        try:
            physics=actor.get_physics_control()
            wheels=physics.wheels
            if len(wheels)!=4:
                raise ValueError('NAV_PP steering mapping requires four wheels')
            positions=np.asarray([[w.position.x,w.position.y,w.position.z] for w in wheels],dtype=float)
            maximum=math.radians(max(float(w.max_steer_angle) for w in wheels))
            wheelbase=float(np.linalg.norm(positions[:2].mean(axis=0)-positions[2:].mean(axis=0)))*.01
            curve=sorted((float(point.x),float(point.y)) for point in physics.steering_curve)
        except (AttributeError,TypeError,RuntimeError,ValueError) as error:
            raise ValueError('ego steering physics unavailable: '+str(error))
        if (not np.isfinite(positions).all() or not np.isfinite(wheelbase+maximum)
                or wheelbase<=1. or not 0.<maximum<math.pi/2.
                or any(not np.isfinite(x+y) or x<0. or y<=0. for x,y in curve)
                or any(b[0]<=a[0] for a,b in zip(curve,curve[1:]))):
            raise ValueError('invalid NAV_PP ego steering physics')
        manager._executed_braking_physics=(key,(wheelbase,maximum,curve))
        physics_source='actor.get_physics_control_snapshot'
    raw_speed=float(manager._current_ego_speed)
    if not math.isfinite(raw_speed):
        raise ValueError('invalid current ego speed for steering mapping')
    # Match the real NAV_PP / controller preview expression exactly. Signed
    # forward-speed measurements can jitter slightly below zero after a stop;
    # this is not an unknown steering-map input. Keep the raw value observable.
    speed=max(0.,raw_speed)
    scale=float(np.interp(speed*3.6,[point[0] for point in curve],[point[1] for point in curve])) if curve else 1.
    angle=steer*maximum*scale
    if not math.isfinite(scale+angle) or scale<=0. or abs(angle)>=math.pi/2.:
        raise ValueError('executed steering cannot be mapped to a finite curvature')
    curvature=math.tan(angle)/wheelbase
    return curvature,dict(source=MAPPING_SOURCE,wheelbase_m=wheelbase,
        physics_source=physics_source,
        maximum_steer_angle_rad=maximum,steering_curve_kmh=[list(point) for point in curve],
        raw_ego_speed_mps=raw_speed,ego_speed_mps=speed,
        speed_mapping='max(0, raw_ego_speed_mps)',
        curve_query_kmh=speed*3.6,steering_scale=scale,
        normalized_steer=steer,curvature_inv_m=curvature)


def _immediate_braking_slow_bound(candidate, module, speed, dt):
    """Stop from t=0 on the existing held-steer geometry, without extrapolation.

    A 0.2 s coasting delay omits physically possible strong braking between
    decisions. This boundary includes that shorter travel while the native
    nominal and delayed fast boundary retain the longer possible travel.
    It is an explicit engineering envelope, not identified CARLA friction.
    """
    original=np.asarray(candidate.execution_bounds[0],dtype=float).copy()
    geometry=np.asarray(candidate.path.points,dtype=float)
    if (geometry.ndim!=2 or geometry.shape!=(10,2) or original.shape!=(10,2)
            or not np.isfinite(geometry).all() or not np.isfinite(original).all()
            or not math.isfinite(speed+dt) or speed<0. or abs(dt-.2)>1e-6):
        raise ValueError('immediate braking requires the finite native ten-knot geometry and clock')
    source=np.vstack(([0.,0.],geometry))
    keep=np.r_[True,np.linalg.norm(np.diff(source,axis=0),axis=1)>1e-10]
    source=source[keep]
    if len(source)<2:
        raise ValueError('immediate braking requires supported native steering geometry')
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(source,axis=0),axis=1))]
    times=np.arange(1,11)*dt
    progress=module.bounded_progress(speed,0.,times,deceleration=IMMEDIATE_BRAKING_MPS2,latency=0.)
    stop_time=speed/IMMEDIATE_BRAKING_MPS2
    if (not np.isfinite(progress).all() or np.min(progress)<0.
            or np.max(progress)>arc[-1]+1e-8 or stop_time>times[-1]+1e-8):
        raise ValueError('immediate braking stop is unsupported by native geometry or forecast horizon')
    immediate=np.column_stack([np.interp(progress,arc,column) for column in source.T])
    proof=dict(ok=True,contract=IMMEDIATE_SLOW_CONTRACT,
        source='same_native_executed_steer_geometry',ego_speed_mps=speed,
        target_speed_mps=0.,deceleration_mps2=IMMEDIATE_BRAKING_MPS2,latency_s=0.,
        trajectory_dt=dt,horizon_steps=10,horizon_s=float(times[-1]),
        stop_time_s=stop_time,geometry_support_m=float(arc[-1]),
        progress_m=progress.tolist(),native_slow_xy=original.tolist(),
        maximum_change_from_native_slow_m=_error(original,immediate),
        geometry_unchanged=True,nominal_unchanged=True,fast_unchanged=True,
        native_metrics_unchanged=True,native_metrics_recomputed=False,
        model_scope='immediate_13mps2_braking_lower_bound_not_a_dynamics_guarantee')
    return immediate,proof


def executed_braking_rollout(manager, module, actor):
    """Hold the last *executed* steering command while requesting full brake.

    This is an explicit alternate L3 action; the caller must apply the returned
    ``backup_control['steer']`` in final arbitration. The native model is called
    with a local substitution and both nominal attributes are restored even if
    generation/verification fails. Unknown own-control or physics inputs raise
    ValueError: no nominal-route steering or guessed wheelbase is substituted.
    """
    if actor is None:
        raise ValueError('executed-steer braking requires the ego actor')
    try:
        steer=float(actor.get_control().steer)
    except (AttributeError,TypeError,ValueError,RuntimeError) as error:
        raise ValueError('last executed ego steer unavailable: '+str(error))
    if not math.isfinite(steer) or not -1.<=steer<=1.:
        raise ValueError('last executed ego steer is not finite and bounded')
    curvature,mapping=_executed_steering_mapping(manager,actor,steer)
    missing=object()
    old_steer=getattr(manager,'_nominal_steer',missing)
    old_curvature=getattr(manager,'_nominal_curvature',missing)
    try:
        manager._nominal_steer=steer
        manager._nominal_curvature=curvature
        candidate=native_braking_rollout(manager,module,actor)
    finally:
        for name,value in (('_nominal_steer',old_steer),('_nominal_curvature',old_curvature)):
            if value is missing:
                if hasattr(manager,name):delattr(manager,name)
            else:setattr(manager,name,value)
    proof=candidate.kinematic_proof
    proof.update(source=EXECUTED_SOURCE,native_method='manager._emergency_stop_candidate',
        steering_source='actor.get_control().steer',steer_source='actor.get_control().steer',
        prior_applied_steer=steer,curvature=curvature,mapping_source=MAPPING_SOURCE,
        steering_mapping=mapping)
    # Keep the original reconstruction result visible. In particular its
    # slow-bound match numbers describe the original native candidate before
    # this explicit, separately logged execution-envelope change.
    proof['native_match_diagnostic_scope']='before_explicit_immediate_slow_override'
    proof['native_diagnostic_ok']=bool(proof['ok'])
    proof['native_diagnostic_reason']=proof['reason']
    try:
        immediate,override=_immediate_braking_slow_bound(
            candidate,module,mapping['ego_speed_mps'],float(manager.planner_dt))
        override['native_parameters']=dict(
            emergency_deceleration_mps2=float(manager.emergency_deceleration),
            response_latency_s=float(manager.response_latency),planner_dt=float(manager.planner_dt))
        candidate.execution_bounds=[immediate,candidate.execution_bounds[1]]
        proof['slow_execution_override']=override
        if proof['ok']:
            proof['reason']='executed_braking_immediate_slow_bound_and_control_bound'
    except (AttributeError,TypeError,ValueError,RuntimeError,IndexError) as error:
        # The action still holds the known actual steer and requests full
        # brake; a missing geometric proof never substitutes a nominal steer.
        proof.update(ok=False,reason='immediate_braking_slow_bound_unproven',
            slow_execution_override=dict(ok=False,contract=IMMEDIATE_SLOW_CONTRACT,
                detail=type(error).__name__+': '+str(error)))
    candidate.backup_source=EXECUTED_SOURCE
    candidate.prior_applied_steer=steer
    candidate.backup_curvature=curvature
    candidate.backup_mapping_source=MAPPING_SOURCE
    return candidate
