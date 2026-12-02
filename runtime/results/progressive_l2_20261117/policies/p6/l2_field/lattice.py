"""Public-route Frenet geometry with a fixed ten-knot execution horizon.

Geometry is spatial support, not a clock. The native combiner infers its
horizon from geometry length; this module instead retains ten 0.2 s knots
while allowing a sufficiently long and densely sampled navigation curve.
"""
import math

import numpy as np


STEPS = 10


def _points(value):
    points = np.asarray(value, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError('A finite Nx2 public reference is required')
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-6]
    points = points[keep]
    if len(points) < 2:
        raise ValueError('The public reference has no length')
    return points


def extended_reference(agent, step, distance=24., spacing=.25):
    """Read more of the already observed public Navigation object.

    Do not replace its original recovery_path method, use actor truth, or
    extrapolate past the published route endpoint. Older providers without a
    public bound Navigation object retain their original spatial support.
    """
    if not np.isfinite(distance + spacing) or min(distance, spacing) <= 0.:
        raise ValueError('Positive finite reference distance and spacing required')
    provider = getattr(agent, '_tr_recovery_route_path', None)
    if not callable(provider):
        return None
    navigation = getattr(provider, '__self__', None)
    if navigation is None or not all(hasattr(navigation, name) for name in ('points', 'pos', 'R', 'step')):
        value = provider(step)
        return None if value is None else _points(value).copy()
    if navigation.step != step or navigation.pos is None or navigation.R is None:
        raise RuntimeError('Stale public navigation observation')
    points = _points(navigation.points)
    position = np.asarray(navigation.pos, dtype=float)
    rotation = np.asarray(navigation.R, dtype=float)
    if position.shape != (2,) or rotation.shape != (2, 2) or not np.isfinite(position).all() or not np.isfinite(rotation).all():
        raise ValueError('Invalid public navigation pose')
    delta = np.diff(points, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    arc = np.r_[0., np.cumsum(lengths)]
    u = np.clip(np.sum((position-points[:-1])*delta, axis=1)/lengths**2, 0., 1.)
    projected = points[:-1]+u[:, None]*delta
    index = int(np.argmin(np.linalg.norm(projected-position, axis=1)))
    progress = float(arc[index]+u[index]*lengths[index])
    supported = min(float(distance), float(arc[-1]-progress))
    if supported < .1:
        return None
    stations = progress+np.linspace(min(spacing, supported/3.), supported,
                                   max(3, int(math.ceil(supported/spacing))))
    world = np.column_stack([np.interp(stations, arc, points[:, i]) for i in range(2)])
    local = (world-position).dot(rotation)
    # Navigation's local convention is [right, negative forward].
    local[:, 1] *= -1.
    return local


def frenet_geometry(reference, offset, transition, spacing=.20):
    """Quintic d(s) from the measured ego origin/heading to a route offset."""
    route = _points(reference)
    if not np.isfinite(offset + transition + spacing) or min(transition, spacing) <= 0.:
        raise ValueError('Invalid Frenet boundary problem')
    tangent = route[1]-route[0]
    tangent /= np.linalg.norm(tangent)
    if tangent[1] <= .2:
        return None
    center = route[0]-float(np.dot(route[0], tangent))*tangent
    line = _points(np.vstack((center, route)))
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    if transition > arc[-1]+1e-6:
        return None
    stations = np.unique(np.r_[0., min(.01, arc[-1]/3.), min(.02, arc[-1]/2.),
                                  np.arange(spacing, arc[-1], spacing), arc[-1]])
    dense = np.column_stack([np.interp(stations, arc, line[:, i]) for i in range(2)])
    tangents = np.gradient(dense, stations, axis=0)
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1)[:, None], 1e-8)
    normal = np.column_stack((tangents[:, 1], -tangents[:, 0]))
    d0 = float(np.dot(-center, normal[0]))
    derivative = -float(tangent[0]/tangent[1])
    length = float(transition)
    matrix = np.array([[length**3, length**4, length**5],
                       [3*length**2, 4*length**3, 5*length**4],
                       [6*length, 12*length**2, 20*length**3]])
    a3, a4, a5 = np.linalg.solve(matrix, [offset-d0-derivative*length, -derivative, 0.])
    s = np.minimum(stations, length)
    lateral = d0+derivative*s+a3*s**3+a4*s**4+a5*s**5
    shape = dense+normal*lateral[:, None]
    shape[0] = 0.
    return shape


def _own_limits(manager):
    """Cache own-vehicle limits only inside the current synchronous decision."""
    actor = getattr(manager, '_current_ego_actor', None)
    now = getattr(manager, '_current_timestamp', None)
    key = (now, getattr(actor, 'id', None))
    prior = getattr(manager, '_progressive_own_limits', None)
    if now is not None and prior is not None and prior[0] == key:
        return prior[1]
    road, physics = None, None
    if actor is not None:
        try:
            value = float(actor.get_speed_limit())/3.6
            if np.isfinite(value) and value > 0.:
                road = value
        except (AttributeError, RuntimeError, TypeError, ValueError):
            pass
        try:
            own = actor.get_physics_control()
            positions = [float(w.position.x) for w in own.wheels]
            wheelbase = (max(positions)-min(positions))/100.
            maximum = math.radians(max(float(w.max_steer_angle) for w in own.wheels))
            curve = sorted((float(p.x), float(p.y)) for p in own.steering_curve)
            if wheelbase > 1. and 0. < maximum < math.pi/2.:
                physics = wheelbase, maximum, curve
        except (AttributeError, RuntimeError, TypeError, ValueError):
            pass
    result = road, physics
    if now is not None:
        manager._progressive_own_limits = key, result
    return result


def _velocity(initial, target, times, acceleration, braking, latency):
    rate = acceleration if target >= initial else braking
    sign = 1. if target >= initial else -1.
    ramp = np.minimum(np.maximum(times-latency, 0.), abs(target-initial)/rate)
    return initial+sign*rate*ramp


def make_candidate(manager, module, geometry, target, horizon_steps=STEPS, stop=False):
    """Construct a ten-knot physical rollout or return None if unsupported.

    Every nominal/fast/slow path must stay inside the actual reference
    support. Clipping a travelling vehicle at the endpoint is not accepted.
    A stop backup must reach rest inside the available forecast horizon.
    """
    dt = float(manager.planner_dt)
    prediction_dt = float(manager.prediction_dt)
    if horizon_steps != STEPS or abs(dt-.2) > 1e-6 or abs(dt-prediction_dt) > 1e-6:
        raise ValueError('Progressive L2 requires the original ten-knot, two-second forecast clock')
    if not np.isfinite(target) or target < 0.:
        raise ValueError('Invalid target speed')
    source = _points(np.vstack(([0., 0.], geometry)))
    if np.linalg.norm(source[0]) > 1e-8:
        raise ValueError('Geometry must start at the measured ego origin')
    delta = np.diff(source, axis=0)
    initial_heading = math.degrees(math.atan2(float(delta[0, 0]), float(delta[0, 1])))
    # A chord pointing sideways from the origin is not a curve whose initial
    # tangent matches the measured ego. Dividing its heading jump by a long
    # first segment hid this defect in coarse native manoeuvre geometry.
    # Rebuild such geometry with the Frenet boundary problem before retiming.
    if abs(initial_heading) > 1.:
        return None
    arc = np.r_[0., np.cumsum(np.linalg.norm(delta, axis=1))]
    headings = np.unwrap(np.r_[0., np.arctan2(delta[:, 0], delta[:, 1])])
    curvature = np.r_[0., np.abs(np.diff(headings))/np.maximum(np.diff(arc), 1e-5)]
    kmax = float(np.max(curvature))
    lateral_limit = float(getattr(manager, 'progressive_max_lateral_acceleration', 2.))
    explicit_curvature = float(getattr(manager, 'progressive_max_curvature', float('inf')))
    if not np.isfinite(lateral_limit) or lateral_limit <= 0. or kmax > explicit_curvature:
        return None
    maximum = float(manager._decision_max_speed)
    road_limit, steering = _own_limits(manager)
    if steering is not None:
        wheelbase, maximum_angle, curve = steering
        peak_scale = max(p[1] for p in curve) if curve else 1.
        peak_angle = maximum_angle*max(0., peak_scale)
        # No speed profile can execute a curve beyond the vehicle's absolute
        # steering capability, even if its first two seconds precede that bend.
        if not 0. < peak_angle < math.pi/2. or kmax > math.tan(peak_angle)/wheelbase+1e-6:
            return None
    maximum = min(maximum, road_limit) if road_limit is not None else maximum
    speed = max(0., float(manager._current_ego_speed))
    target = 0. if stop else min(float(target), maximum, math.sqrt(lateral_limit/kmax) if kmax > 1e-8 else maximum)
    acceleration = float(getattr(manager, 'progressive_nominal_acceleration', 1.5))
    braking = float(manager.emergency_deceleration if stop else manager.comfortable_deceleration)
    latency = float(manager.response_latency)
    if not np.isfinite(speed+target+acceleration+braking+latency) or min(acceleration, braking) <= 0. or latency < 0.:
        return None
    times = np.arange(1, STEPS+1)*dt
    horizon = STEPS*dt
    if stop and speed/braking+max(latency, .3) > horizon+1e-6:
        return None
    probes = np.linspace(0., horizon, 41)
    # A throttle command is held for four 0.05 s ticks. Target speed is not
    # a physical limiter: include one hold interval of possible overshoot in
    # the fast execution bound, even with the explicit L2 speed controller.
    fast_target = target if stop else target+8.*dt
    specs = ((acceleration, braking, latency, target), (1., 13., .2, target),
             (8., braking, 0. if fast_target >= speed else .3, fast_target))
    rollouts = []
    largest_lateral = 0.
    largest_steer_ratio = 0.
    for accel, brake, delay, bound_target in specs:
        travel = module.bounded_progress(speed, bound_target, probes, acceleration=accel,
                                         deceleration=brake, latency=delay)
        if np.max(travel) > arc[-1]+1e-6:
            return None
        velocities = _velocity(speed, bound_target, probes, accel, brake, delay)
        actual_curvature = np.interp(travel, arc, curvature)
        lateral = velocities**2*actual_curvature
        largest_lateral = max(largest_lateral, float(np.max(lateral)))
        if np.max(lateral) > lateral_limit+1e-5:
            return None
        if steering is not None:
            wheelbase, maximum_angle, curve = steering
            scale = np.interp(velocities*3.6, [p[0] for p in curve], [p[1] for p in curve]) if curve else np.ones_like(velocities)
            capacity = np.tan(maximum_angle*np.maximum(scale, 0.))/wheelbase
            if np.any(actual_curvature > capacity+1e-6):
                return None
            largest_steer_ratio = max(largest_steer_ratio, float(np.max(actual_curvature/np.maximum(capacity, 1e-8))))
        distance = module.bounded_progress(speed, bound_target, times, acceleration=accel,
                                           deceleration=brake, latency=delay)
        rollouts.append(np.column_stack([np.interp(distance, arc, source[:, i]) for i in range(2)]))
    path = module.PathCandidate('field_progressive', source[1:], reason='public_route_progressive_frenet')
    path.nominal_speed = target
    path.generation_source = 'public_navigation_dense_geometry'
    profile = module.MotionProfile('brake_backup' if stop else 'cap_{:.2f}'.format(target),
                                   'stop' if stop else 'cruise', 0. if stop else 1.,
                                   stop_seconds=horizon if stop else 0., comfort_cost=.3)
    profile.speed_cap = target
    travelled = float(np.linalg.norm(np.diff(np.vstack(([0., 0.], rollouts[0])), axis=0), axis=1).sum())
    requested = max(.1, speed*horizon, target*horizon)
    candidate = module.TrajectoryCandidate(path, profile, rollouts[0], min(1., travelled/requested))
    candidate.command_speed = float(target)
    candidate.endpoint_overrun = False
    candidate.physical_profile = True
    candidate.execution_bounds = [rollouts[1], rollouts[2]]
    candidate.horizon_s = horizon
    candidate.progress_reference = 'two_second_requested_travel'
    candidate.geometry_support_m = float(arc[-1])
    candidate.kinematic_proof = dict(ok=True, horizon_steps=STEPS, horizon_s=horizon,
        maximum_lateral_acceleration_mps2=largest_lateral, lateral_limit_mps2=lateral_limit,
        steering_physics_available=steering is not None, maximum_steering_ratio=largest_steer_ratio,
        initial_tangent_error_deg=abs(initial_heading),
        geometry_support_m=float(arc[-1]), endpoint_overrun=False,
        fast_target_speed_mps=fast_target, control_hold_s=dt,
        one_hold_overshoot_bound_mps=0. if stop else 8.*dt,
        stop_complete_within_horizon=bool(stop),
        maximum_stop_time_s=speed/braking+max(latency, .3) if stop else None)
    return candidate


def generate(manager, module, reference, offsets, speed_cap, transitions=(6., 9., 12., 16.)):
    """Yield (offset, trajectory); caller checks map permissions and contacts."""
    route = _points(reference)
    cap = float(speed_cap)
    if not np.isfinite(cap) or cap < 0.:
        raise ValueError('Invalid speed ceiling')
    road, _ = _own_limits(manager)
    cap = min(cap, float(manager._decision_max_speed), road if road is not None else cap)
    if cap <= 0.:
        return
    speed = max(0., float(manager._current_ego_speed))
    targets = sorted({float(min(cap, x)) for x in (.3, .6, .25*cap, .5*cap, .75*cap, cap, speed) if x > 0.})
    seen = set()
    for shift in offsets:
        for transition in transitions:
            geometry = frenet_geometry(route, float(shift), float(transition))
            if geometry is None:
                continue
            for target in targets:
                candidate = make_candidate(manager, module, geometry, target)
                if candidate is None or not candidate.moving:
                    continue
                key = (candidate.path.points.tobytes(), candidate.waypoints.tobytes(), candidate.command_speed)
                if key in seen:
                    continue
                seen.add(key)
                candidate.path.name = 'field_progressive_offset_{:+.2f}_d{:.1f}'.format(shift, transition)
                candidate.path.requested_offset_m = float(shift)
                candidate.path.transition_m = float(transition)
                yield float(shift), candidate
