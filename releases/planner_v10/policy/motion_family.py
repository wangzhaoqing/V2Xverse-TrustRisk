"""Construct spatial candidates before testing their actual control timing.

The old constructor tested a different three-profile speed model and could
discard an action before its prepared controller was evaluated. Geometry is
shared per curve here; all timing and kinematic checks use the commanded
response profiles that also feed the collision sweep.
"""
import math
import numpy as np

from . import lattice


def geometry_model(manager,geometry,lateral_limit):
    source = lattice._points(np.vstack(([0.,0.],np.asarray(geometry,dtype=np.float32))))
    if len(source)<4:
        return None
    delta = np.diff(source,axis=0)
    # This is the existing execution-controller density contract. An invalid
    # curve is a rejected candidate, not a fatal error for the whole search.
    if float(np.linalg.norm(delta,axis=1).max())>1.+1e-6:
        return None
    initial = abs(math.degrees(math.atan2(float(delta[0,0]),float(delta[0,1]))))
    if initial>1.:
        return None
    arc = np.r_[0.,np.cumsum(np.linalg.norm(delta,axis=1))]
    if float(arc[-1]) < .25:
        return None
    heading = np.unwrap(np.r_[0.,np.arctan2(delta[:,0],delta[:,1])])
    curvature = np.r_[0.,np.abs(np.diff(heading))/np.maximum(np.diff(arc),1e-5)]
    maximum = float(curvature.max())
    road,steering = lattice._own_limits(manager)
    # Only the nominal actually traveled portion is checked below. An unused
    # support tail must not lower the speed of the whole current trajectory.
    cap = min(float(manager._decision_max_speed),road if road is not None else float('inf'))
    return dict(source=source,arc=arc,curvature=curvature,cap=cap,
        lateral_limit=float(lateral_limit),steering=steering,initial_heading=initial)


def candidate(module,model,target):
    target = min(float(target),model['cap'])
    path = module.PathCandidate('field_progressive',model['source'][1:],reason='public_route_command_conditioned_C2')
    path.nominal_speed = target
    path.generation_source = 'public_navigation_dense_geometry'
    profile = module.MotionProfile('cap_{:.2f}'.format(target),'cruise',1.,comfort_cost=.3)
    profile.speed_cap = target
    value = module.TrajectoryCandidate(path,profile,np.zeros((10,2)),1.)
    value.command_speed = target
    value.endpoint_overrun = False
    value.physical_profile = True
    value.horizon_s = 2.
    value.progress_reference = 'two_second_command_conditioned_travel'
    value.geometry_support_m = float(model['arc'][-1])
    value._round_geometry_model = model
    value.kinematic_proof = dict(ok=False,horizon_steps=10,horizon_s=2.,
        initial_tangent_error_deg=model['initial_heading'],geometry_support_m=value.geometry_support_m,
        endpoint_overrun=False,lateral_limit_mps2=model['lateral_limit'])
    return value


def validate_responses(model,profiles):
    distances=np.asarray([p[0] for p in profiles])
    velocities=np.asarray([p[1] for p in profiles])
    if float(distances.max())>float(model['arc'][-1])+1e-6:return None
    curvature=np.interp(distances,model['arc'],model['curvature'])
    largest_lateral=float((velocities**2*curvature).max())
    if largest_lateral>model['lateral_limit']+1e-5:return None
    largest_ratio=0.
    if model['steering'] is not None:
        wheelbase,angle,curve=model['steering']
        scale=np.interp(velocities*3.6,[p[0] for p in curve],[p[1] for p in curve]) if curve else np.ones_like(velocities)
        capacity=np.tan(angle*np.maximum(scale,0.))/wheelbase
        if np.any(curvature>capacity+1e-6):return None
        largest_ratio=float((curvature/np.maximum(capacity,1e-8)).max())
    return dict(ok=True,maximum_lateral_acceleration_mps2=largest_lateral,
        maximum_steering_ratio=largest_ratio,
        kinematic_timing='same_prepared_command_response_profiles_as_contact')
