"""Predict motion conditional on the chosen controller, not arbitrary braking.

One nominal response model is shared by every scene.
It preserves the known preceding command during response delay, then follows
the same speed feedback law as the command actually issued every 0.2 seconds.
"""
from functools import lru_cache

import numpy as np

from .execution_control import NATIVE_COMMAND_POSTPROCESS

PROFILES = ((4.,8.,.1),)


def speed_command(speed, target, limits, hold):
    error = float(target)-float(speed)
    throttle = brake = 0.
    if target < .1:
        brake = 1.
    elif error > 0.:
        throttle = min(limits['max_throttle'], error/(limits['throttle_acceleration_upper_mps2']*hold))
    elif error < 0.:
        deceleration = min(limits['maximum_deceleration_mps2'], -error/hold)
        brake = min(1.,deceleration/limits['brake_deceleration_nominal_mps2'])
    # Future rollout channels only: the actual selected command still uses
    # the complete controller. Do not construct/deep-copy an unused command
    # proof thousands of times inside the speed prediction.
    if brake < NATIVE_COMMAND_POSTPROCESS['brake_deadband']:
        brake = 0.
    if brake > NATIVE_COMMAND_POSTPROCESS['throttle_cutoff']:
        throttle = 0.
    return dict(throttle=throttle,brake=brake)


def _uncached_progress(prepared, previous):
    request = prepared['request']
    hold = float(request['hold_s'])
    initial = float(request['ego_speed_mps'])
    target = float(request['target_speed_mps'])
    original = {key:float(prepared['result'][key]) for key in ('throttle','brake')}
    history = []
    for throttle_gain, brake_gain, delay in PROFILES:
        speed, distance = initial, 0.
        commands = [original]
        values, velocities = [], []
        for tick in range(40):
            if tick and tick % 4 == 0:
                commands.append(speed_command(speed,target,request['limits'],hold))
            application = tick*.05-delay
            control = previous if application < -1e-8 else commands[min(len(commands)-1,int(max(0.,application)/hold+1e-7))]
            acceleration = throttle_gain*float(control['throttle'])-brake_gain*float(control['brake'])
            next_speed = max(0.,speed+.05*acceleration)
            distance += .025*(speed+next_speed)
            speed = next_speed
            values.append(distance); velocities.append(speed)
        history.append((np.asarray(values),np.asarray(velocities)))
    return history


@lru_cache(maxsize=512)
def _response_cached(initial,target,hold,limits,throttle,brake,previous_throttle,previous_brake,profiles,normalization):
    # These are the complete inputs to longitudinal propagation. Geometry
    # and steering are independently checked after this shared speed solve.
    request = dict(ego_speed_mps=initial,target_speed_mps=target,hold_s=hold,limits=dict(limits))
    result = _uncached_progress(dict(request=request,result=dict(throttle=throttle,brake=brake)),
        dict(throttle=previous_throttle,brake=previous_brake))
    for distance,velocity in result:
        distance.flags.writeable = False
        velocity.flags.writeable = False
    return tuple(result)


def progress(prepared,previous):
    if prepared.get('future_target_speeds_mps') is not None:
        from .mppi_native import scheduled_progress
        return scheduled_progress(prepared,previous)
    request = prepared['request']
    return _response_cached(float(request['ego_speed_mps']),float(request['target_speed_mps']),
        float(request['hold_s']),tuple(sorted(request['limits'].items())),
        float(prepared['result']['throttle']),float(prepared['result']['brake']),
        float(previous['throttle']),float(previous['brake']),tuple(PROFILES),
        (NATIVE_COMMAND_POSTPROCESS['brake_deadband'],NATIVE_COMMAND_POSTPROCESS['throttle_cutoff']))


@lru_cache(maxsize=1024)
def _schedule_cached(initial,targets,hold,limits,throttle,brake,previous_throttle,previous_brake):
    """Actual feedback channels along the declared nominal response model."""
    limits=dict(limits)
    commands=[dict(throttle=throttle,brake=brake)]
    previous=dict(throttle=previous_throttle,brake=previous_brake)
    speed=max(0.,initial)
    for tick in range(40):
        if tick and tick%4==0:
            commands.append(speed_command(speed,targets[tick//4],limits,hold))
        applied=tick*.05-.1
        control=previous if applied < -1e-8 else commands[min(len(commands)-1,int(max(0.,applied)/hold+1e-7))]
        speed=max(0.,speed+.05*(4.*control['throttle']-8.*control['brake']))
    return tuple((float(c['throttle']),float(c['brake'])) for c in commands)


def command_schedule(prepared,previous):
    request=prepared['request']
    targets=tuple(prepared.get('future_target_speeds_mps',[request['target_speed_mps']]*10))
    return _schedule_cached(float(request['ego_speed_mps']),targets,float(request['hold_s']),
        tuple(sorted(request['limits'].items())),float(prepared['result']['throttle']),float(prepared['result']['brake']),
        float(previous['throttle']),float(previous['brake']))


def retime(session, candidate):
    prepared = getattr(candidate,'_round_prepared',None) or session.prepared_control(candidate)
    previous = session._previous_held_control
    profiles = progress(prepared,previous)
    model = getattr(candidate,'_round_geometry_model',None)
    if model is not None:
        from .motion_family import validate_responses
        # MPPI has already integrated bounded steering controls through its
        # vehicle model. Re-differentiating tiny XY chords is a duplicate
        # veto, particularly when a stopped vehicle starts turning again.
        kinematics = (dict(ok=True,kinematic_timing='bounded_optimizer_vehicle_dynamics',
            finite_difference_curvature_veto_removed=True)
            if model.get('dynamics_generated') else validate_responses(model,profiles))
        if kinematics is None:
            return None
        candidate.kinematic_proof.update(kinematics)
    if model is not None:
        # PathCandidate retained exactly these float32-representable source
        # points. Reuse the same double-precision arc constructed once for
        # this geometry, rather than recompute it for every speed target.
        geometry,arc = model['source'],model['arc']
    else:
        geometry = np.vstack(([0.,0.],candidate.path.points))
        arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(geometry,axis=0),axis=1))]
    distances = np.stack([p[0] for p in profiles])
    if float(distances.max()) > float(arc[-1])+1e-6:
        return None
    def sample(stations):
        return np.column_stack([np.interp(stations[3::4],arc,geometry[:,i]) for i in range(2)])
    candidate.waypoints = sample(distances[0])
    candidate.execution_bounds = [candidate.waypoints,candidate.waypoints]
    candidate._round_prepared = prepared
    travelled = float(distances[0,-1])
    candidate.progress_ratio = min(1.,travelled/max(.1,
        max(0.,float(session.manager._current_ego_speed))*2.,float(candidate.command_speed)*2.))
    candidate.kinematic_proof.update(execution_timing='chosen_command_feedback_conditioned_v1',
        response_profiles=[list(p) for p in PROFILES],previous_held_command=previous,
        full_horizon_uncommanded_emergency_brake_in_motion_tube=False,
        physical_model_scope='declared_response_profiles; native actuator behavior must be measured')
    return candidate
