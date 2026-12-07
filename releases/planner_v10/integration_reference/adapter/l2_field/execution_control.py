"""Deterministic L2 geometry tracking and stateless longitudinal control.

This is an explicit execution model, not a CARLA dynamics guarantee.  The
planner must cover actuator delay, the held control interval and measured
tracking error.  In particular, ``target_speed`` is not a certified physical
speed ceiling.  All inputs are supplied by the same synchronous decision;
this module does not read an actor, sensor, controller history or simulator.
"""
import copy
import hashlib
import json
import math

import numpy as np


VERSION = 'L2_GEOMETRIC_ACCEL_V2'
HOLD_S = .2
LOOKAHEAD_SECONDS = .6
# The 8 m/s2 acceleration envelope is the existing native fast rollout
# assumption.  Brake gain and throttle cap are explicit engineering settings,
# not identified tire/engine parameters.  Keep these in frozen policy identity.
DEFAULT_LIMITS = dict(maximum_speed_mps=8., max_throttle=.75,
    maximum_deceleration_mps2=3., throttle_acceleration_upper_mps2=8.,
    brake_deceleration_nominal_mps2=8.)
NATIVE_COMMAND_POSTPROCESS = dict(contract='pnp_final_command_normalization_v1',
    source_relative_path='simulation/leaderboard/team_code/pnp_infer_action_e2e.py',
    source_sha256='de1b2c313aceed81d4f2c0c1fd3994cbbba00539077776395191bfeb83878af8',
    brake_deadband=.05,throttle_cutoff=.1,strict=True)
SELECTED_POSTPROCESS_CONTEXT = dict(decision_active=True,
    control_mode='recommended_trajectory',physical_execution=True)
POSTPROCESS_SCOPE = 'ordered original outer thresholds and decision-state overrides; before VehicleControl float32 and shared staging/hold'


def _number(value, name):
    if isinstance(value, bool):
        raise ValueError(name+' must be a finite number')
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(name+' must be a finite number')
    return result


def _normalized_values(raw,context):
    result=dict(raw)
    deadband=result['brake']<NATIVE_COMMAND_POSTPROCESS['brake_deadband']
    if deadband:result['brake']=0.
    cutoff=result['brake']>NATIVE_COMMAND_POSTPROCESS['throttle_cutoff']
    if cutoff:result['throttle']=0.
    override='none'
    if context['decision_active'] and context['control_mode'] in ('emergency_brake','hold'):
        result.update(throttle=0.,brake=1.);override='emergency_or_hold'
    elif (context['decision_active'] and not context['physical_execution']
            and context['control_mode']=='recovery'):
        result['brake']=min(result['brake'],.15)
        result['throttle']=min(max(result['throttle'],.08),.25)
        override='nonphysical_recovery'
    return result,deadband,cutoff,override


def normalize_control(control,context=None):
    """Model the pinned original inference layer's ordered final processing.

    ``decision_active`` means an actual decision exists and June passthrough
    is disabled; it is not the L2/L3 intervention flag. ``physical_execution``
    is the actual decision property, not the route-info interface flag.
    Normalizing the returned control channels again is idempotent, including
    emergency/hold and the original nonphysical recovery exception.
    """
    raw={key:_number(control[key],key) for key in ('steer','throttle','brake')}
    if (not -1.<=raw['steer']<=1. or not 0.<=raw['throttle']<=1. or not 0.<=raw['brake']<=1.):
        raise ValueError('Native command channels outside normalized actuator range')
    ctx=(dict(decision_active=False,control_mode='off',physical_execution=False)
         if context is None else copy.deepcopy(context))
    if (not isinstance(ctx,dict) or set(ctx)!={'decision_active','control_mode','physical_execution'}
            or type(ctx['decision_active']) is not bool or type(ctx['physical_execution']) is not bool
            or not isinstance(ctx['control_mode'],str)):
        raise ValueError('Explicit native decision context required')
    final,deadband,cutoff,override=_normalized_values(raw,ctx)
    idempotent=_normalized_values(final,ctx)[0]==final
    if not idempotent:raise ValueError('Native command normalization is not idempotent')
    proof=dict(NATIVE_COMMAND_POSTPROCESS,context=ctx,raw_control=raw,
        normalized_control=dict(final),brake_deadband_applied=deadband,
        throttle_cutoff_applied=cutoff,state_override=override,idempotent=True,
        scope=POSTPROCESS_SCOPE)
    return dict(final,proof=proof)


def _geometry(value):
    shape = np.asarray(value, dtype=float)
    if shape.ndim != 2 or shape.shape[1] != 2 or len(shape) < 3 or not np.isfinite(shape).all():
        raise ValueError('finite dense Nx2 spatial geometry required')
    source = np.vstack(([0., 0.], shape))
    lengths = np.linalg.norm(np.diff(source, axis=0), axis=1)
    source = source[np.r_[True, lengths > 1e-7]]
    if len(source) < 3:
        raise ValueError('spatial geometry has insufficient support')
    lengths = np.linalg.norm(np.diff(source, axis=0), axis=1)
    if max(lengths) > 1.+1e-6:
        raise ValueError('spatial geometry must be dense, with gaps at most one metre')
    arc = np.r_[0., np.cumsum(lengths)]
    if arc[-1] < .25:
        raise ValueError('spatial geometry support shorter than .25 m')
    heading = np.unwrap(np.arctan2(np.diff(source, axis=0)[:, 0],
                                    np.diff(source, axis=0)[:, 1]))
    curvature = np.zeros(len(source))
    curvature[1:-1] = np.diff(heading)/(.5*(lengths[:-1]+lengths[1:]))
    curvature[0], curvature[-1] = curvature[1], curvature[-2]
    return source, arc, curvature


def _point(source, arc, distance):
    return np.array([np.interp(distance, arc, source[:, i]) for i in range(2)])


def compute_control(request):
    """Return ``{steer, throttle, brake, proof}`` from an explicit JSON request.

    Geometry uses planning coordinates [right, positive forward] in the
    current ego body frame. ``physics`` contains ``wheelbase_m``,
    ``maximum_steer_angle_rad`` and ``steering_curve_kmh`` from own vehicle
    static physics. ``step`` and ``selected_step`` must identify the same
    decision. Exported constants pin the control policy and are rechecked.

    The geometric feedforward fits curvature at the middle of the held
    control interval. A pure-pursuit correction uses the lateral residual
    between the planned point and that curvature's circular prediction. Thus
    a constant-radius path needs its physical feedforward exactly, without
    doubling the pure-pursuit curvature. Lookahead depends on spatial
    geometry and wheelbase, not the length of low-speed timed waypoints.
    """
    try:
        recorded = json.loads(json.dumps(request, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError('execution request must be finite JSON: '+str(error))
    if recorded.get('version') != VERSION:
        raise ValueError('unknown execution controller version')
    step, selected_step = recorded.get('step'), recorded.get('selected_step')
    if (type(step) is not int or type(selected_step) is not int
            or step < 0 or step != selected_step):
        raise ValueError('execution requires the same current selected step')
    hold = _number(recorded.get('hold_s'), 'hold_s')
    lookahead_seconds = _number(recorded.get('lookahead_seconds'), 'lookahead_seconds')
    if abs(hold-HOLD_S) > 1e-9 or abs(lookahead_seconds-LOOKAHEAD_SECONDS) > 1e-9:
        raise ValueError('execution clock or lookahead differs from frozen policy')
    limits = recorded.get('limits')
    if not isinstance(limits, dict) or limits != DEFAULT_LIMITS:
        raise ValueError('execution limits differ from frozen policy')
    raw_speed = _number(recorded.get('ego_speed_mps'), 'ego_speed_mps')
    speed = max(0., raw_speed)
    target = _number(recorded.get('target_speed_mps'), 'target_speed_mps')
    if not 0. <= target <= limits['maximum_speed_mps']+1e-6:
        raise ValueError('target speed outside native speed range')
    physical = recorded['physics']
    wheelbase = _number(physical['wheelbase_m'], 'wheelbase_m')
    maximum = _number(physical['maximum_steer_angle_rad'], 'maximum_steer_angle_rad')
    curve = sorted([[_number(p[0], 'curve_speed'), _number(p[1], 'curve_scale')]
                    for p in physical['steering_curve_kmh']])
    if (wheelbase <= 1. or not 0. < maximum < math.pi/2.
            or any(x < 0. or y <= 0. for x,y in curve)
            or any(b[0] <= a[0] for a,b in zip(curve,curve[1:]))):
        raise ValueError('invalid own vehicle steering physics')
    scale = float(np.interp(speed*3.6, [p[0] for p in curve], [p[1] for p in curve])) if curve else 1.
    source, arc, curvature = _geometry(recorded['geometry'])
    # Half a wheelbase prevents the spatial target degenerating to the origin
    # at standstill. The .6 s preview matches existing public-route tracking.
    requested_lookahead = max(.5*wheelbase, lookahead_seconds*speed)
    station = min(requested_lookahead, float(arc[-1]))
    aim = _point(source, arc, station)
    if aim[1] <= .01:
        raise ValueError('selected spatial aim is not ahead of the ego')
    preview_station = min(station, max(.02, .5*hold*speed))
    feedforward = float(np.interp(preview_station, arc, curvature))
    if abs(feedforward) < 1e-9:
        circle = np.array([0., station])
    else:
        circle = np.array([(1.-math.cos(feedforward*station))/feedforward,
                           math.sin(feedforward*station)/feedforward])
    denominator = float(np.dot(aim, aim))
    correction = 2.*float(aim[0]-circle[0])/denominator
    requested_curvature = feedforward+correction
    requested_angle = math.atan(wheelbase*requested_curvature)
    steer = float(np.clip(requested_angle/(maximum*scale), -1., 1.))
    executed_curvature = math.tan(steer*maximum*scale)/wheelbase

    error = target-speed
    throttle = brake = 0.
    acceleration_upper = limits['throttle_acceleration_upper_mps2']
    if target < .1:
        brake = 1.
    elif error > 0.:
        # No integral or derivative state: the request itself is sufficient
        # to replay this command. The upper-gain limiter avoids a .75 pulse
        # for a small remaining speed error over the .2 s held interval.
        throttle = min(limits['max_throttle'], error/(acceleration_upper*hold))
    elif error < 0.:
        requested_deceleration = min(limits['maximum_deceleration_mps2'], -error/hold)
        brake = min(1., requested_deceleration/limits['brake_deceleration_nominal_mps2'])
    if brake > 0.:
        throttle = 0.
    raw_throttle,raw_brake=float(throttle),float(brake)
    normalized=normalize_control(dict(steer=steer,throttle=raw_throttle,brake=raw_brake),
                                 SELECTED_POSTPROCESS_CONTEXT)
    steer,throttle,brake=[normalized[key] for key in ('steer','throttle','brake')]
    geometry_hash = hashlib.sha256(json.dumps(recorded['geometry'], separators=(',', ':'),
                                               allow_nan=False).encode()).hexdigest()
    proof = dict(version=VERSION, request=copy.deepcopy(recorded), step=step,
        geometry_sha256=geometry_hash,
        steering=dict(method='curvature_feedforward_plus_pure_pursuit_residual',
            coordinate_convention='right_positive_forward', wheelbase_m=wheelbase,
            geometry_support_m=float(arc[-1]), requested_lookahead_m=requested_lookahead,
            lookahead_m=station, lookahead_clipped=station<requested_lookahead-1e-9,
            aim=aim.tolist(), preview_station_m=preview_station,
            feedforward_curvature_inv_m=feedforward, feedforward_circle_aim=circle.tolist(),
            feedback_curvature_inv_m=correction, requested_curvature_inv_m=requested_curvature,
            curve_query_kmh=speed*3.6, steering_scale=scale,
            requested_wheel_angle_rad=requested_angle,
            normalized_steer=steer, executed_curvature_inv_m=executed_curvature,
            saturated=abs(requested_angle)>maximum*scale+1e-9),
        longitudinal=dict(method='stateless_held_interval_speed_error_limiter',
            raw_ego_speed_mps=raw_speed, ego_speed_mps=speed, target_speed_mps=target,
            error_mps=error, hold_s=hold, integral_state_used=False,
            throttle_acceleration_upper_mps2=acceleration_upper,
            assumed_held_acceleration_upper_mps2=throttle*acceleration_upper,
            assumed_held_speed_upper_mps=speed+hold*throttle*acceleration_upper,
            raw_throttle=raw_throttle,raw_brake=raw_brake,
            throttle=throttle, brake=brake,
            model_scope='engineering_actuation_assumption_not_a_dynamics_guarantee'),
        postprocess=normalized['proof'],
        execution_scope='same_first_control_held_for_one_native_decision_interval')
    return dict(steer=steer, throttle=float(throttle), brake=float(brake), proof=proof)
