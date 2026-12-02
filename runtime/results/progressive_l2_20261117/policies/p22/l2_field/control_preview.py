"""Same first-command public-road preview for ranking, separate from execution.

The actual held command remains .2 seconds. Extending it to .4 seconds is a
map-based preference only: it is not an execution/contact/dynamics guarantee.
"""
import copy
import math

import numpy as np

from . import execution_prefix as actual


CONTRACT='same_command_road_preview_ranking_v1'
MODEL_CONTRACT='same_initial_command_road_preview_model_v1'
ROAD_CONTRACT='sampled_same_command_road_preview_driving_surface_v1'
PREVIEW_HORIZON_S=.4
PREVIEW_ENVELOPE=dict(maximum_offset_m=.08,growth='linear_from_zero_over_preview',hold_s=.4,
    actual_prefix_endpoint_m=.04,actual_prefix_hold_s=.2,axes='actor_origin_local_right_forward')
SCOPE='same initial command continued hypothetically to .4s for public-map road ranking only; no .4s execution, contact or dynamics guarantee'


def _truncate_branch(branch):
    result=copy.deepcopy(branch)
    for key in ('times_s','local_poses','rear_local_poses','yaw_rate_rad_s','rear_body_velocity_mps'):
        result[key]=result[key][:41]
    return result


def extend_actual_command_prefix(base_model):
    """Continue the exact original midpoint scheme; never change its clock.

    The full actual-model request, first41 states and branch metadata remain
    unchanged. The original .2s curvature-delay and lateral-decay schedules
    have already elapsed when the continuation begins; held residuals stay
    held and linearly decayed residuals remain zero after .2 seconds.
    """
    if (not isinstance(base_model,dict) or base_model.get('contract')!=actual.MODEL_CONTRACT
            or actual.json_sha256(actual.generate_prefixes(base_model['request']))!=actual.json_sha256(base_model)):
        raise ValueError('Exact complete actual-command prefix model required')
    request=base_model['request'];command=request['command'];physics=request['physics']
    a=float(request['rear_to_actor_forward_m']);b=float(request.get('rear_to_actor_right_m',0.))
    u0=float(base_model['initial_rear_forward_mps']);residual0=float(base_model['initial_rear_right_residual_mps'])
    curve=sorted([[float(x),float(y)] for x,y in physics['steering_curve_kmh']])
    def curvature(speed):
        scale=float(np.interp(max(0.,speed)*3.6,[p[0] for p in curve],[p[1] for p in curve])) if curve else 1.
        return math.tan(float(command['steer'])*float(physics['maximum_steer_angle_rad'])*scale)/float(physics['wheelbase_m'])
    model=copy.deepcopy(base_model)
    for branch in model['branches']:
        if (len(branch['times_s'])!=41 or branch['times_s'][-1]!=actual.HOLD_S
                or any(len(branch[k])!=41 for k in ('local_poses','rear_local_poses','yaw_rate_rad_s','rear_body_velocity_mps'))):
            raise ValueError('Incomplete actual branch')
        rear=np.asarray(branch['rear_local_poses'][-1][:2],dtype=float);theta=float(branch['local_poses'][-1][2])
        acceleration=float(branch['acceleration_mps2'])
        for index in range(41,81):
            start=(index-1)*actual.DT_S;end=index*actual.DT_S;middle=.5*(start+end);h=end-start
            u=max(0.,u0+acceleration*middle);omega=curvature(u)*u
            residual=residual0 if branch['residual_mode']=='held' else 0.
            middle_theta=theta+.5*h*omega
            forward=np.array([math.sin(middle_theta),math.cos(middle_theta)])
            right=np.array([math.cos(middle_theta),-math.sin(middle_theta)])
            rear=rear+h*(u*forward+residual*right);theta+=h*omega
            center=(rear+a*np.array([math.sin(theta),math.cos(theta)])+
                    b*np.array([math.cos(theta),-math.sin(theta)]))
            branch['times_s'].append(float(end))
            branch['local_poses'].append([float(center[0]),float(center[1]),float(theta)])
            branch['rear_local_poses'].append([float(rear[0]),float(rear[1]),float(theta)])
            branch['yaw_rate_rad_s'].append(float(omega));branch['rear_body_velocity_mps'].append([float(u),float(residual)])
    prefix_hash=actual.json_sha256(base_model['branches'])
    extended_hash=actual.json_sha256([_truncate_branch(b) for b in model['branches']])
    if prefix_hash!=extended_hash:raise ValueError('Preview altered the actual first41 states')
    model.update(contract=MODEL_CONTRACT,source_actual_model_contract=base_model['contract'],
        source_actual_model_sha256=actual.json_sha256(base_model),actual_prefix_s=actual.HOLD_S,
        preview_horizon_s=PREVIEW_HORIZON_S,dt_s=actual.DT_S,residual_decay_clock_s=actual.HOLD_S,
        source_first_41_branches_sha256=prefix_hash,extended_first_41_branches_sha256=extended_hash,
        actual_prefix_residual_envelope=copy.deepcopy(base_model['residual_envelope']),
        residual_envelope=copy.deepcopy(PREVIEW_ENVELOPE),physical_scope=SCOPE)
    return model


def certify_control_preview(manager,actor,base_prefix):
    """Return an optional road-ranking record; unavailability is not a stop."""
    proof=dict(contract=CONTRACT,available=False,ok=False,reason='unvalidated',source=None,model=None,road=None,scope=SCOPE)
    try:
        if (not isinstance(base_prefix,dict) or base_prefix.get('contract')!=actual.CONTRACT
                or base_prefix.get('ok') is not True or base_prefix.get('road',{}).get('ok') is not True
                or base_prefix.get('contact',{}).get('ok') is not True or base_prefix.get('roi_support',{}).get('ok') is not True):
            raise ValueError('Certified actual .2s prefix required before optional preview')
        base=base_prefix['model'];own=base_prefix['own_state'];geometry=base_prefix['geometry']
        current=actual.capture_prefix_state(manager,actor,own['step'])
        if current['own_state']!=own or current['geometry']!=geometry:
            raise ValueError('Preview own state or installation differs from actual prefix')
        physical=np.asarray(manager._ego_extent(),dtype=float)
        if physical.tolist()!=base_prefix['road']['physical_extent']:
            raise ValueError('Preview physical extent differs from actual prefix')
        if (base['request']['own_state_sha256']!=own['sha256']
                or base['request']['geometry_sha256']!=geometry['sha256']):
            raise ValueError('Unbound actual own state or installed geometry')
        proof['source']=dict(base_prefix_sha256=actual.json_sha256(base_prefix),base_model_sha256=actual.json_sha256(base),
            base_control_sha256=actual.json_sha256(base_prefix['control']),own_state_sha256=own['sha256'],geometry_sha256=geometry['sha256'])
        model=extend_actual_command_prefix(base);proof['model']=model
        times,hulls,corners,centers=actual.bank_body_hulls(model,physical,expected_nodes=81)
        road=actual._sample_road_hulls(manager,actor,times,hulls,corners,centers,physical,own,
            contract=ROAD_CONTRACT,
            scope='81 discrete same-command physical bank hulls and continued linear local error square for optional road ranking; not an actual execution/contact certificate')
        proof.update(available=True,ok=bool(road['ok']),road=road,
            reason='road_preview_clear' if road['ok'] else 'road_preview_rejected')
    except (ValueError,TypeError,AttributeError,KeyError,RuntimeError,OSError) as error:
        proof.update(available=False,ok=False,reason='control_preview_unavailable',detail=str(error))
    return proof
