"""Independent evidence joins for the opt-in continuous-contact planner.

Old native safety metrics remain observations. Acceptance here reconstructs
the declared two-second contact model from the executed run's hashed source,
and joins that proposal to the actual navigation/controller/vehicle records.
No simulator connection, state mutation, or simulation tick is performed.
"""
from collections import Counter
import ast
import hashlib
import inspect
import json
import math
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np


CONTRACT = 'field_continuous_collision_v1'
EXECUTION_CONTROLLER_V1 = 'L2_GEOMETRIC_ACCEL_V1'
EXECUTION_CONTROLLER = 'L2_GEOMETRIC_ACCEL_V2'
NOMINAL_EXECUTION_SOURCE = 'NAV_PP_V1_held_nominal_steer_v1'
NATIVE_ADAPTER_CONTRACT_V1 = 'pinned_native_road_adapter_v1'
NATIVE_ADAPTER_CONTRACT = 'pinned_native_road_adapter_v2'
NATIVE_ROAD_SOURCE_SHA256 = '97bf5ce23e444591bfa1e30768328cb8e59c7cef9481c2b6619dc8a0f31f4957'
ADAPTIVE_ROAD_WRAPPER_SHA256 = '2c36a3d683d51ef9d6b3e4a2d60cd0135f0f34cb6854ae397b360104f0a34a5b'
LANE_FOOTPRINT_MAP_SHA256 = '75e6dce717f3334650f9729af180a75a284047af144a434178b3be9837fc4aaa'
DRIVING_SURFACE_CONTRACT_V1 = 'sampled_effective_body_driving_surface_v1'
DRIVING_SURFACE_CONTRACT = 'sampled_physical_body_with_initial_tracking_margin_recovery_v2'
DRIVING_SURFACE_BODY_CONTRACT = 'sampled_body_driving_surface_v2'
EXECUTION_PREFIX_CONTACT_CONTRACT = 'held_command_bank_hull_continuous_contact_v1'
EXECUTION_PREFIX_CONTRACT = 'causal_rear_axle_execution_prefix_v1'
EXECUTION_PREFIX_MODEL_CONTRACT = 'rear_axle_command_body_prefix_curvature_delay_v1'
CARRYOVER_MODEL_CONTRACT = 'rear_axle_command_body_prefix_propulsion_carryover_v2'
CARRYOVER_RESPONSE_CONTRACT = 'held_command_with_previous_throttle_carryover_v1'
PRIOR_THROTTLE_SOURCE = 'same-frame own actor get_control().throttle before issuing new command'
CONTROL_PREVIEW_CONTRACT = 'same_command_road_preview_ranking_v1'
CONTROL_PREVIEW_MODEL_CONTRACT = 'same_initial_command_road_preview_model_v1'
CONTROL_PREVIEW_SCOPE = 'same initial command continued hypothetically to .4s for public-map road ranking only; no .4s execution, contact or dynamics guarantee'
ROUTE_CORRIDOR_CONTRACT = 'fixed_public_route_one_hop_body_corridor_v1'
NATIVE_COMMAND_POSTPROCESS = dict(contract='pnp_final_command_normalization_v1',
    source_relative_path='simulation/leaderboard/team_code/pnp_infer_action_e2e.py',
    source_sha256='de1b2c313aceed81d4f2c0c1fd3994cbbba00539077776395191bfeb83878af8',
    brake_deadband=.05,throttle_cutoff=.1,strict=True)
NATIVE_POSTPROCESS_SCOPE = 'ordered original outer thresholds and decision-state overrides; before VehicleControl float32 and shared staging/hold'
ROOT = Path(__file__).resolve().parents[2]
LEGACY = '/media/ubuntu/D0DA6771DA6752B0/V2Xverse/'
CHECKS = (
    'progressive_records_valid', 'decision_frames', 'gate', 'staged_identity',
    'native_dependency_identity', 'loads_observed', 'actual_agent_script',
    'dual_input', 'rsu_clock', 'requested_delay', 'forecast_clock', 'controls',
    'exact_fused_forecasts', 'selected_control_chain', 'handoff_control_chain', 'continuous_contact_rebuilt',
    'brake_contact_rebuilt', 'backup_control_record', 'selected_road_checks', 'progressive_kinematics',
    'field_emergency_brake', 'emergency_contact_rebuilt', 'tracking_envelope',
    'tracking_samples_rebuilt', 'execution_control_rebuilt', 'immediate_brake_bound_rebuilt',
    'prior_execution_tube', 'public_reference_provenance', 'overlap_free',
    'road_horizon_rebuilt',
    'junction_road_rebuilt',
    'driving_surface_rebuilt',
    'execution_prefix_rebuilt', 'prior_execution_prefix_hull', 'control_preview_ranking_rebuilt',
    'native_command_postprocess_rebuilt',
    'route_corridor_rebuilt',
)


def _require(value, detail):
    if not value:
        raise ValueError(detail)


def _number(value):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool)
             and math.isfinite(value), 'nonfinite or invalid scalar')
    return float(value)


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows(folder, pattern):
    files = list(folder.glob(pattern))
    _require(len(files) == 1, 'expected exactly one ' + pattern)
    with files[0].open(encoding='utf-8') as source:
        return [json.loads(line) for line in source if line.strip()]


def _indexed(rows, key='step'):
    values = [row[key] for row in rows]
    _require(all(isinstance(value, int) and not isinstance(value, bool) for value in values),
             'invalid observation step')
    _require(len(values) == len(set(values)), 'duplicate observation steps')
    return dict(zip(values, rows))


def _points(value, count=None):
    points = np.asarray(value, dtype=float)
    _require(points.ndim == 2 and points.shape[1] == 2 and len(points) >= 2
             and np.isfinite(points).all(), 'invalid finite Nx2 path')
    _require(count is None or len(points) == count, 'wrong trajectory horizon')
    return points


def _same(left, right, tolerance=1e-6):
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    return bool(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
                and np.allclose(a, b, rtol=0., atol=tolerance))


def _proof_equal(recorded, rebuilt):
    """All deterministic reconstructed proof fields must agree, not just ok."""
    if isinstance(rebuilt, dict):
        return isinstance(recorded, dict) and all(
            key in recorded and _proof_equal(recorded[key], value)
            for key, value in rebuilt.items())
    if isinstance(rebuilt, list):
        return isinstance(recorded, list) and len(recorded) == len(rebuilt) and all(
            _proof_equal(a, b) for a, b in zip(recorded, rebuilt))
    if isinstance(rebuilt, bool) or rebuilt is None or isinstance(rebuilt, str):
        return type(recorded) is type(rebuilt) and recorded == rebuilt
    try:
        return abs(_number(recorded)-_number(rebuilt)) <= 1e-9 * max(1., abs(rebuilt))
    except (TypeError, ValueError):
        return False


def _verified_module(path, expected, name):
    # Execute the exact verified bytes rather than a potentially stale pyc.
    source = path.read_bytes()
    _require(hashlib.sha256(source).hexdigest() == expected, 'dynamic module changed: ' + str(path))
    module = ModuleType(name)
    module.__file__ = str(path)
    module.__package__ = name.rpartition('.')[0]
    exec(compile(source, str(path), 'exec'), module.__dict__)
    return module


def _load_contact(folder, identity):
    geometry_path = ROOT/'simulation/leaderboard/team_code/trustrisk/physical_geometry.py'
    geometry = _verified_module(geometry_path, identity['native_geometry_sha256'],
                                'progressive_audited_native_geometry')
    qualified = 'team_code.trustrisk.physical_geometry'
    previous = sys.modules.get(qualified)
    sys.modules[qualified] = geometry
    try:
        contact = _verified_module(folder/'l2_field/contact.py',
            identity['sha256']['l2_field/contact.py'], 'progressive_audited_contact')
    finally:
        if previous is None:
            sys.modules.pop(qualified, None)
        else:
            sys.modules[qualified] = previous
    field = _verified_module(folder/'l2_field/field.py',
        identity['sha256']['l2_field/field.py'], 'progressive_audited_field')
    _require(contact.CONTRACT == CONTRACT, 'wrong contact implementation contract')
    return contact.continuous_contact, field.OccupancyField


def _load_prefix_contact(folder,identity):
    """Load the verified new contact bytes against verified native helpers."""
    continuous,field=_load_contact(folder,identity)
    package_name='progressive_verified_prefix_contact'
    package=ModuleType(package_name);package.__path__=[]
    contact=ModuleType(package_name+'.contact');contact.__dict__.update(continuous.__globals__)
    geometry=_verified_module(ROOT/'simulation/leaderboard/team_code/trustrisk/physical_geometry.py',
        identity['native_geometry_sha256'],'progressive_prefix_verified_geometry')
    entries={package_name:package,package_name+'.contact':contact,'team_code.trustrisk.physical_geometry':geometry}
    saved={name:sys.modules.get(name) for name in entries}
    sys.modules.update(entries)
    try:
        module=_verified_module(folder/'l2_field/prefix_contact.py',identity['sha256']['l2_field/prefix_contact.py'],
            package_name+'.prefix_contact')
    finally:
        for name,previous in saved.items():
            if previous is None:sys.modules.pop(name,None)
            else:sys.modules[name]=previous
    _require(module.CONTRACT==EXECUTION_PREFIX_CONTACT_CONTRACT,'wrong held-command continuous contact contract')
    return module.certify_prefix_contact,field


def _native_command_postprocess_source(folder,identity):
    """Read pinned outer bytes and locate the actual ordered post-NAV AST."""
    manifest=json.loads((folder/'policy_manifest.json').read_text())
    metadata=manifest.get('native_command_postprocess')
    expected=dict(NATIVE_COMMAND_POSTPROCESS)
    _require(isinstance(metadata,dict) and set(metadata)==set(expected) and _proof_equal(metadata,expected),
             'unknown native command postprocess manifest or strict thresholds')
    receipt=dict(expected,staged_source='actual_command_postprocess_source.py')
    _require(isinstance(identity.get('native_command_postprocess'),dict)
             and set(identity['native_command_postprocess'])==set(receipt)
             and _proof_equal(identity['native_command_postprocess'],receipt),
             'native postprocess identity does not match its actual staged source receipt')
    snapshot=folder/receipt['staged_source'];original=ROOT/expected['source_relative_path']
    _require(identity['sha256'].get(receipt['staged_source'])==expected['source_sha256']
             and snapshot.is_file() and original.is_file()
             and _digest(snapshot)==_digest(original)==expected['source_sha256'],
             'native post-NAV source is missing, changed or differs from the installed outer source')
    tree=ast.parse(snapshot.read_text())
    classes=[node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='PnP_infer']
    _require(len(classes)==1,'outer command source does not define the expected installed PnP class')
    functions=[node for node in classes[0].body if isinstance(node,ast.FunctionDef)
               and node.name=='generate_action_from_model_output']
    _require(len(functions)==1,'outer command source function identity changed')
    def threshold(node,operator,value,target):
        return (isinstance(node,ast.If) and isinstance(node.test,ast.Compare)
            and isinstance(node.test.left,ast.Name) and node.test.left.id=='brake'
            and len(node.test.ops)==len(node.test.comparators)==1 and isinstance(node.test.ops[0],operator)
            and isinstance(node.test.comparators[0],ast.Num) and node.test.comparators[0].n==value
            and not node.orelse and len(node.body)==1 and isinstance(node.body[0],ast.Assign)
            and len(node.body[0].targets)==1 and isinstance(node.body[0].targets[0],ast.Name)
            and node.body[0].targets[0].id==target and isinstance(node.body[0].value,ast.Num)
            and node.body[0].value.n==0.)
    matches=[]
    for parent in ast.walk(functions[0]):
        body=getattr(parent,'body',None)
        if not isinstance(body,list):continue
        for index in range(1,len(body)-1):
            first,second=body[index:index+2];assignment=body[index-1]
            if not (threshold(first,ast.Lt,.05,'brake') and threshold(second,ast.Gt,.1,'throttle')):continue
            _require(isinstance(assignment,ast.Assign) and len(assignment.targets)==1
                     and isinstance(assignment.targets[0],ast.Tuple)
                     and [v.id if isinstance(v,ast.Name) else None for v in assignment.targets[0].elts]
                         ==['steer','throttle','brake','meta_infos']
                     and isinstance(assignment.value,ast.Call) and isinstance(assignment.value.func,ast.Attribute)
                     and assignment.value.func.attr=='run_step',
                     'native normalization is not the ordered operation immediately after the actual controller return')
            expected_state=ast.parse("""if (decision is not None and not june_bridge.motionnet_passthrough and
        decision.control_mode in ('emergency_brake', 'hold')):
    throttle = 0.0
    brake = 1.0
elif (decision is not None and not june_bridge.motionnet_passthrough and
      not getattr(decision, 'physical_execution', False) and decision.control_mode == 'recovery'):
    brake = min(float(brake), 0.15)
    throttle = min(max(float(throttle), 0.08), 0.25)
""").body[0]
            _require(index+3<len(body) and ast.dump(body[index+2],include_attributes=False)==ast.dump(expected_state,include_attributes=False)
                     and isinstance(body[index+3],ast.Assign) and isinstance(body[index+3].value,ast.Call)
                     and isinstance(body[index+3].value.func,ast.Attribute) and body[index+3].value.func.attr=='VehicleControl',
                     'native postprocess decision-state overrides or their order before VehicleControl changed')
            matches.append((first.lineno,second.lineno))
    _require(len(matches)==1,'native strict brake deadband/throttle cutoff ordering is absent or ambiguous')
    agent=ast.parse((folder/'risk_field_agent.py').read_text())
    imports=[node for node in ast.walk(agent) if isinstance(node,ast.ImportFrom)
             and node.module=='team_code.pnp_infer_action_e2e'
             and any(alias.name=='PnP_infer' and alias.asname is None for alias in node.names)]
    _require(len(imports)==1,'actual staged agent does not import the pinned native outer PnP implementation')
    return dict(receipt,source_pinned=True,outer_class='PnP_infer',outer_function=functions[0].name,
        ordered_ast_lines=list(matches[0]),native_order_independently_rebuilt=True,
        state_overrides_independently_rebuilt=True)


def _native_normalized_command(raw,context):
    """Independent replica of the pinned ordered thresholds/state overrides."""
    _require(isinstance(raw,dict) and set(raw)=={'steer','throttle','brake'},'invalid raw command before native postprocess')
    command={key:_number(raw[key]) for key in ('steer','throttle','brake')}
    _require(-1.<=command['steer']<=1. and 0.<=command['throttle']<=1. and 0.<=command['brake']<=1.,
             'raw command is outside native VehicleControl domain')
    deadband=command['brake']<.05
    if deadband:command['brake']=0.
    cutoff=command['brake']>.1
    if cutoff:command['throttle']=0.
    _require(isinstance(context,dict) and set(context)=={'decision_active','control_mode','physical_execution'}
             and type(context['decision_active']) is bool and type(context['physical_execution']) is bool
             and isinstance(context['control_mode'],str),'invalid actual native postprocess decision context')
    override='none'
    if context['decision_active'] and context['control_mode'] in ('emergency_brake','hold'):
        command.update(throttle=0.,brake=1.);override='emergency_or_hold'
    elif context['decision_active'] and not context['physical_execution'] and context['control_mode']=='recovery':
        command['brake']=min(command['brake'],.15)
        command['throttle']=min(max(command['throttle'],.08),.25);override='nonphysical_recovery'
    return command,dict(brake_deadband_applied=deadband,throttle_cutoff_applied=cutoff,state_override=override)


def _rebuild_normalized_command(proof,context):
    _require(isinstance(proof,dict),'missing native final command normalization proof')
    raw=proof['raw_control'];final,flags=_native_normalized_command(raw,context)
    repeated,_=_native_normalized_command(final,context)
    expected=dict(NATIVE_COMMAND_POSTPROCESS,context=context,raw_control=raw,normalized_control=final,
        idempotent=True,scope=NATIVE_POSTPROCESS_SCOPE,**flags)
    _require(set(proof)==set(expected) and _proof_equal(proof,expected) and repeated==final,
             'independent ordered native threshold/state normalization, strict boundaries or idempotence differs')
    return final,flags


def _nav_longitudinal_unchanged(nav):
    return (_number(nav['throttle'])==_number(nav['original_throttle'])
            and _number(nav['brake'])==_number(nav['original_brake']))


def _candidate(record):
    points = _points(record['xy'], 10)
    geometry = _points(record['geometry'])
    bounds = record['execution_bounds']
    _require(isinstance(bounds, list) and len(bounds) == 2, 'missing slow/fast execution bounds')
    return SimpleNamespace(waypoints=points, path=SimpleNamespace(points=geometry),
                           execution_bounds=[_points(bound, 10) for bound in bounds])


def _road(record, enforce=True):
    bounds = record['execution_bounds_road']
    _require(isinstance(bounds,list) and len(bounds)==2
             and all(isinstance(road,dict) and type(road.get('ok')) is bool
                     for road in [record['road'],record['nominal_road']]+bounds),
             'incomplete geometry/nominal/slow/fast road observations')
    return not enforce or all(road['ok'] for road in [record['road'],record['nominal_road']]+bounds)


def _advisory(record):
    value=record.get('backup_advisory',False)
    _require(type(value) is bool, 'invalid backup advisory marker')
    return value


def _kinematics(record, brake=False):
    proof = record['kinematic_proof']
    _require(proof.get('ok') is True and proof.get('horizon_steps') == 10
             and abs(_number(proof['horizon_s'])-2.) < 1e-6
             and proof.get('endpoint_overrun') is False, 'invalid kinematic horizon')
    lateral = _number(proof['maximum_lateral_acceleration_mps2'])
    limit = _number(proof['lateral_limit_mps2'])
    support = _number(proof['geometry_support_m'])
    steering = _number(proof['maximum_steering_ratio'])
    _require(lateral >= 0. and limit > 0. and lateral <= limit+1e-5
             and support > 0. and steering >= 0., 'invalid physical feasibility record')
    _require(type(proof['steering_physics_available']) is bool, 'invalid steering availability')
    if proof['steering_physics_available']:
        _require(steering <= 1.+1e-5, 'steering capacity exceeded')
    if brake:
        _require(proof.get('stop_complete_within_horizon') is True
                 and 0. <= _number(proof['maximum_stop_time_s']) <= 2.+1e-6,
                 'backup cannot stop within the forecast horizon')
    return True


def _stop_distance(speed,times,deceleration,latency):
    """Independent closed-form stop; do not call the planner's rollout helper."""
    _require(speed>=0. and deceleration>0. and latency>=0., 'invalid stopping parameters')
    ramp=np.minimum(np.maximum(times-latency,0.),speed/deceleration)
    return speed*np.minimum(times,latency)+speed*ramp-.5*deceleration*ramp*ramp


def _rebuild_immediate_brake(row,record,raw_speed,native_parameters):
    """Rebuild native geometry/nominal/fast and the separately widened slow.

    The recorded original slow is independently checked as well. A proof bit
    or even a newly self-consistent contact proof cannot authorize replacing
    the native nominal/fast trajectories or changing steering geometry.
    """
    origin=record['kinematic_proof'];override=origin['slow_execution_override']
    _require(origin.get('source')=='executed_steer_hold_v1'
             and origin.get('native_method')=='manager._emergency_stop_candidate'
             and origin.get('native_match_diagnostic_scope')=='before_explicit_immediate_slow_override'
             and type(origin.get('native_diagnostic_ok')) is bool
             and isinstance(origin.get('native_diagnostic_reason'),str),
             'immediate slow is not an explicit override of the preserved native diagnostic')
    _require(override.get('ok') is True, 'immediate braking lower boundary is unproven')
    speed=max(0.,_number(raw_speed));dt=_number(row['dt']);times=np.arange(1,11)*dt
    _require(abs(dt-.2)<1e-9, 'immediate braking has a different forecast clock')
    curvature=_number(origin['curvature'])
    distance=max(2.,raw_speed*10.*dt)
    stations=np.linspace(distance/10.,distance,10)
    if abs(curvature)<1e-6:
        geometry=np.column_stack((np.zeros(10),stations))
    else:
        geometry=np.column_stack(((1.-np.cos(curvature*stations))/curvature,
                                  np.sin(curvature*stations)/curvature))
    # Native PathCandidate and TrajectoryCandidate explicitly store float32.
    geometry=geometry.astype(np.float32).astype(float)
    _require(_same(_points(record['geometry'],10),geometry,tolerance=0.),
             'immediate-brake geometry differs from native actual held-steer geometry')
    source=np.vstack(([0.,0.],geometry))
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(source,axis=0),axis=1))]
    _require(np.min(np.diff(arc))>0., 'degenerate native braking geometry')
    def along(progress,native_float32=False):
        result=np.column_stack([np.interp(progress,arc,column) for column in source.T])
        tangent=source[-1]-source[-2];tangent/=max(float(np.linalg.norm(tangent)),1e-6)
        result+=np.maximum(0.,progress-arc[-1])[:,None]*tangent
        return result.astype(np.float32).astype(float) if native_float32 else result
    deceleration=_number(native_parameters['emergency_deceleration_mps2'])
    latency=_number(native_parameters['response_latency_s'])
    nominal=along(_stop_distance(speed,times,deceleration,latency),True)
    original_slow=along(_stop_distance(speed,times,13.,.2))
    fast=along(_stop_distance(speed,times,deceleration,0. if raw_speed<=0. else .3))
    immediate_progress=_stop_distance(speed,times,13.,0.)
    _require(speed/13.<=2.+1e-8 and np.max(immediate_progress)<=arc[-1]+1e-8,
             'immediate stop exceeds native geometry or forecast support')
    immediate=along(immediate_progress)
    _require(_same(_points(record['xy'],10),nominal,tolerance=1e-7),
             'native nominal braking trajectory changed during slow-bound replacement')
    bounds=record['execution_bounds']
    _require(isinstance(bounds,list) and len(bounds)==2
             and _same(_points(bounds[1],10),fast,tolerance=1e-7),
             'native fast braking boundary changed during slow-bound replacement')
    _require(_same(_points(bounds[0],10),immediate,tolerance=1e-7),
             'immediate braking boundary does not stop from t=0 at 13 m/s2')
    expected=dict(ok=True,contract='immediate_full_braking_lower_bound_v1',
        source='same_native_executed_steer_geometry',ego_speed_mps=speed,
        target_speed_mps=0.,deceleration_mps2=13.,latency_s=0.,trajectory_dt=dt,
        horizon_steps=10,horizon_s=float(times[-1]),stop_time_s=speed/13.,
        geometry_support_m=float(arc[-1]),progress_m=immediate_progress.tolist(),
        native_slow_xy=original_slow.tolist(),
        maximum_change_from_native_slow_m=float(np.max(np.abs(original_slow-immediate))),
        geometry_unchanged=True,nominal_unchanged=True,fast_unchanged=True,
        native_metrics_unchanged=True,native_metrics_recomputed=False,
        model_scope='immediate_13mps2_braking_lower_bound_not_a_dynamics_guarantee')
    _require(_proof_equal(override,expected), 'independent immediate braking override proof differs')
    return dict(step=row['step'],contract=expected['contract'],horizon_s=2.,
                source=origin['source'],native_geometry_nominal_fast_rebuilt=True,
                maximum_change_from_native_slow_m=expected['maximum_change_from_native_slow_m'])


def _rebuild_nominal_handoff(row,item,nav,speed_record,actual,folder,identity):
    """Bind a separate NAV execution model to real NAV control and raw inputs."""
    handoff=row['handoff'];proof=handoff['nominal_execution'];origin=item['kinematic_proof']
    _require('l2_field/handoff.py' in identity['sha256'] and 'agent.yaml' in identity['sha256'],
             'nominal handoff model or actual native configuration is not pinned')
    _require(handoff.get('execution_source')==NOMINAL_EXECUTION_SOURCE
             and proof.get('execution_source')==NOMINAL_EXECUTION_SOURCE
             and origin.get('execution_source')==NOMINAL_EXECUTION_SOURCE,
             'unrecognised actual nominal execution source')
    _require(row['final']=='keep+cruise' and row['native']==row['final']
             and proof['native_selected_name']==row['final']
             and item['path']=='nav_nominal_execution+cruise'
             and type(item['native_admissible']) is bool,
             'nominal execution model replaced or relabelled the native command')
    _require(proof.get('controller_input_xy_is_execution_rollout') is False
             and proof.get('native_diagnostics_preserved') is True
             and _same(_points(proof['raw_native_xy'],10),_points(row['xy'],10),0.)
             and _same(proof['raw_native_xy'],row['native_xy'],0.)
             and _same(_points(proof['raw_native_geometry']),_points(row['native_geometry']),0.),
             'raw native diagnostic/input arrays were changed or replaced by execution rollout')
    bounds=proof['raw_native_bounds'];raw=row['native_execution_bounds']
    _require(isinstance(bounds,list) and isinstance(raw,list) and len(bounds)==len(raw)==2
             and all(_same(_points(a,10),_points(b,10),0.) for a,b in zip(bounds,raw))
             and len(handoff['actual_selected_execution_bounds'])==2
             and all(_same(a,b,0.) for a,b in zip(bounds,handoff['actual_selected_execution_bounds'])),
             'raw native execution-bound diagnostics changed during nominal handoff')
    unchanged=(_nav_longitudinal_unchanged(nav) if identity.get('execution_controller')==EXECUTION_CONTROLLER else True)
    _require(nav['authority']=='NAV_PP_V1' and nav.get('longitudinal_unchanged') is unchanged
             and nav.get('execution_controller') is None and actual.get('reverse') is False,
             'nominal handoff did not restore the actual forward NAV_PP controller')
    raw_speed=_number(speed_record['ego_speed']);speed=max(0.,raw_speed)
    target=_number(row['speed']);steer=_number(nav['nominal_steer'])
    curvature=_number(nav['executable_nominal_curvature'])
    _require(-1.<=steer<=1. and abs(_number(nav['ego_speed'])-raw_speed)<1e-6
             and abs(_number(actual['steer'])-steer)<1e-6
             and abs(_number(nav['applied_steer'])-steer)<1e-6
             and abs(_number(speed_record['returned_control']['steer'])-steer)<1e-6,
             'certified nominal steering was not the actual same-frame returned steering')
    identity_files=list(folder.glob('*_navigation_control.identity.json'))
    _require(len(identity_files)==1, 'missing installed NAV physics identity for handoff')
    installed=json.loads(identity_files[0].read_text());own=installed['physics']
    _require(installed.get('version')=='NAV_PP_V1' and len(own)==3, 'invalid NAV physics identity')
    physics=dict(wheelbase_m=_number(own[0]),maximum_steer_angle_rad=_number(own[1]),
                 steering_curve_kmh=own[2])
    _require(_proof_equal(proof['own_physics'],physics), 'nominal handoff physics changed from actual NAV identity')
    curve=physics['steering_curve_kmh']
    scale=float(np.interp(speed*3.6,[p[0] for p in curve],[p[1] for p in curve])) if curve else 1.
    mapped=math.tan(steer*physics['maximum_steer_angle_rad']*scale)/physics['wheelbase_m']
    _require(abs(mapped-curvature)<=1e-12, 'actual NAV steer and executable curvature mapping differ')
    for key in ('speed','exact_native_target_speed_mps','native_command_speed'):
        value=item['speed'] if key=='speed' else proof[key]
        _require(abs(_number(value)-target)<1e-9, 'nominal execution model changed the exact native target speed')
    _require(abs(_number(speed_record['command_speed_mps'])-target)<1e-9,
             'actual native controller target differs from nominal certificate')
    import yaml
    config_path=folder/'agent.yaml'
    _require(_digest(config_path)==identity['sha256']['agent.yaml'], 'native handoff configuration changed')
    native=yaml.safe_load(config_path.read_text()).get('trust_risk',{}).get('multilevel',{})
    # This is the pinned native manager's default, not bounded_progress's
    # standalone default (3.0). The manager actually supplies 2.5 explicitly.
    deceleration=_number(native.get('comfortable_deceleration',2.5))
    latency=_number(native.get('response_latency',.2));dt=_number(row['dt'])
    _require(abs(dt-.2)<1e-9, 'nominal handoff forecast clock differs')
    support=max(1.,2.*max(speed,target+8.*dt)+.25)
    stations=np.unique(np.r_[.01,.02,np.arange(.1,support,.1),support])
    if abs(curvature)<1e-6:geometry=np.column_stack((np.zeros(len(stations)),stations))
    else:geometry=np.column_stack(((1.-np.cos(curvature*stations))/curvature,np.sin(curvature*stations)/curvature))
    _require(_same(_points(item['geometry']),geometry.astype(np.float32).astype(float),0.),
             'nominal certificate is not the dense analytic actual NAV curvature')
    source=np.vstack(([0.,0.],geometry));arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(source,axis=0),axis=1))]
    times=np.arange(1,11)*dt
    def travel(goal,accel,brake,delay):
        sign=1. if goal>=speed else -1.;rate=accel if sign>0 else brake
        ramp=np.minimum(np.maximum(times-delay,0.),abs(goal-speed)/rate)
        distance=(speed*np.minimum(times,delay)+speed*ramp+.5*sign*rate*ramp*ramp+
                  goal*np.maximum(times-delay-abs(goal-speed)/rate,0.))
        _require(np.max(distance)<=arc[-1]+1e-6, 'nominal execution leaves analytic curve support')
        return np.column_stack([np.interp(distance,arc,column) for column in source.T])
    nominal=travel(target,1.5,deceleration,latency).astype(np.float32).astype(float)
    slow=travel(0.,1.,13.,0.);fast_target=target+8.*dt
    fast_delay=0. if fast_target>=speed else .3
    fast=travel(fast_target,8.,deceleration,fast_delay)
    _require(_same(_points(item['xy'],10),nominal,1e-7)
             and len(item['execution_bounds'])==2
             and _same(_points(item['execution_bounds'][0],10),slow,1e-7)
             and _same(_points(item['execution_bounds'][1],10),fast,1e-7),
             'nominal/slow/fast execution curves differ from the actual NAV model')
    expected=dict(execution_source=NOMINAL_EXECUTION_SOURCE,nominal_steer=steer,
        nominal_curvature=curvature,mapped_curvature_inv_m=mapped,
        curvature_mapping_error_inv_m=abs(mapped-curvature),initial_speed_mps=speed,
        raw_initial_speed_mps=raw_speed,exact_native_target_speed_mps=target,own_physics=physics,
        support_distance_m=support,geometry_spacing_m=.1,near_origin_stations_m=[.01,.02],
        geometry_model='analytic_constant_executed_nominal_curvature',horizon_steps=10,horizon_s=2.,dt=dt,
        nominal_acceleration_mps2=1.5,nominal_deceleration_mps2=deceleration,nominal_response_latency_s=latency,
        fast_target_speed_mps=fast_target,fast_acceleration_mps2=8.,fast_deceleration_mps2=deceleration,
        fast_response_latency_s=fast_delay,slow_target_speed_mps=0.,slow_deceleration_mps2=13.,slow_response_latency_s=0.,
        controller_input_xy_is_execution_rollout=False,native_selected_name=row['final'],native_command_speed=target,
        native_diagnostics_preserved=True,
        execution_scope='actual_first_NAV_steer_with_two_second_held_curvature_model')
    _require(_proof_equal(proof,expected) and _proof_equal(origin,expected),
             'independent nominal execution model metadata differs')
    return True


def _road_array_hash(value):
    array=np.asarray(value,dtype='<f8',order='C')
    shape=json.dumps(list(array.shape),separators=(',',':')).encode('ascii')
    return hashlib.sha256(shape+b'\0'+array.tobytes(order='C')).hexdigest()


def _rebuild_road_horizon(record,dt):
    """Independent projection of every execution knot onto the entire curve."""
    _require(abs(_number(dt)-.2)<1e-9,'wrong actual two-second road clock')
    geometry_input=_points(record['geometry'])
    paths=[_points(record['xy'],10)]+[_points(path,10) for path in record['execution_bounds']]
    _require(len(paths)==3,'road horizon lacks both physical execution bounds')
    geometry=np.vstack(([0.,0.],geometry_input))
    geometry=geometry[np.r_[True,np.linalg.norm(np.diff(geometry,axis=0),axis=1)>1e-8]]
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(geometry,axis=0),axis=1))]
    progress={};residuals={}
    for name,path in zip(('nominal','slow','fast'),paths):
        nodes=np.vstack(([0.,0.],path))
        if len(geometry)==1:
            residual=float(np.max(np.linalg.norm(nodes-geometry[0],axis=1)))
            stations=np.zeros(len(nodes))
        else:
            delta=np.diff(geometry,axis=0);lengths=np.diff(arc)
            relative=nodes[:,None,:]-geometry[:-1]
            fraction=np.clip(np.sum(relative*delta,axis=-1)/lengths**2,0.,1.)
            errors=np.linalg.norm(relative-fraction[:,:,None]*delta,axis=-1)
            nearest=np.argmin(errors,axis=1)
            residual=float(np.max(errors[np.arange(len(nodes)),nearest]))
            stations=arc[nearest]+fraction[np.arange(len(nodes)),nearest]*lengths[nearest]
        _require(residual<=.002 and np.min(np.diff(stations))>=-.002,
                 'road horizon execution is unsupported, reversing or ambiguously projected')
        progress[name]=stations.tolist();residuals[name]=residual
    maximum=max(max(stations) for stations in progress.values())
    endpoint=np.array([np.interp(maximum,arc,geometry[:,axis]) for axis in (0,1)])
    prefix=np.vstack((geometry[arc<maximum],endpoint))
    expected=dict(contract='progressive_execution_road_horizon_v1',
        scope='complete_geometric_arc_within_declared_execution_horizon',horizon_s=2.,dt=float(dt),horizon_steps=10,
        input_sha256=dict(geometry=_road_array_hash(geometry_input),nominal=_road_array_hash(paths[0]),
                          slow=_road_array_hash(paths[1]),fast=_road_array_hash(paths[2])),
        array_hash_format='shape_json_NUL_C_little_endian_float64',
        profile_progress_m=progress,maximum_progress_m=float(maximum),
        complete_geometry_support_m=float(arc[-1]),remote_support_m=float(arc[-1]-maximum),
        projection_tolerance_m=.002,projection_residual_m=residuals,
        road_points=prefix.tolist(),road_points_sha256=_road_array_hash(prefix),
        includes_origin=True,includes_all_intermediate_geometry_vertices=True,
        exact_interpolated_endpoint=True,requires_separate_clocked_path_road_checks=True,
        remote_geometry_is_not_execution_hard_veto=True,native_candidate_arrays_unchanged=True)
    _require(_proof_equal(record['road_horizon'],expected),
             'independent full two-second geometric-road prefix reconstruction differs')
    return prefix,expected


def _road_world(points,pose):
    """Offline replica of the native float32 local-to-world transform."""
    import carla
    rotation=carla.Rotation(yaw=_number(pose['yaw']),pitch=_number(pose.get('pitch',0.)),
                            roll=_number(pose.get('roll',0.)))
    forward=rotation.get_forward_vector();right=rotation.get_right_vector()
    world=[]
    for x,y in np.asarray(points,dtype=np.float32):
        world.append([float(pose['x'])+float(right.x)*float(x)+float(forward.x)*float(y),
                      float(pose['y'])+float(right.y)*float(x)+float(forward.y)*float(y)])
    return np.asarray(world,dtype=np.float32),np.array([forward.x,forward.y],dtype=float)


def _prefix_convex_hull(points):
    """Independent monotone-chain hull in exact input floating coordinates."""
    values=sorted(set(tuple(float(x) for x in point) for point in np.asarray(points,dtype=float)))
    _require(len(values)>=3,'degenerate command-prefix polygon')
    def turn(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    low=[];high=[]
    for point in values:
        while len(low)>=2 and turn(low[-2],low[-1],point)<=0.:low.pop()
        low.append(point)
    for point in reversed(values):
        while len(high)>=2 and turn(high[-2],high[-1],point)<=0.:high.pop()
        high.append(point)
    polygon=np.asarray(low[:-1]+high[:-1],dtype=float)
    _require(len(polygon)>=3,'command-prefix hull has no area')
    return polygon


def _prefix_json_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _rebuild_prefix_model(model,horizon_s=.2,return_expected_only=False):
    """Re-integrate the frozen engineering bank without importing its generator."""
    contract=model['contract']
    _require(contract in (EXECUTION_PREFIX_MODEL_CONTRACT,CARRYOVER_MODEL_CONTRACT),'unknown held-command prefix model')
    request=model['request'];command=request['command'];physics=request['physics']
    if contract==CARRYOVER_MODEL_CONTRACT:
        prior_throttle=_number(request.get('prior_applied_throttle'))
        _require(0.<=prior_throttle<=1.,'invalid prior throttle in carryover model')
    else:
        _require('prior_applied_throttle' not in request,'legacy model cannot claim a previous-throttle input')
    u=_number(request['initial_forward_mps']);v=_number(request['initial_actor_right_mps'])
    omega0=_number(request['initial_yaw_rate_rad_s'])
    offset=_number(request['rear_to_actor_forward_m']);side=_number(request['rear_to_actor_right_m'])
    _require(0.<offset<4. and abs(side)<=.1 and request['hold_s']==.2 and request['dt_s']==.005,
             'command-prefix rear geometry or frozen clock changed')
    steer=_number(command['steer']);throttle=_number(command['throttle']);brake=_number(command['brake'])
    _require(-1.<=steer<=1. and 0.<=throttle<=1. and 0.<=brake<=1. and throttle*brake==0.,
             'command-prefix command is outside actual CARLA forward-control domain')
    wheelbase=_number(physics['wheelbase_m']);maximum=_number(physics['maximum_steer_angle_rad'])
    curve=sorted([[_number(p[0]),_number(p[1])] for p in physics['steering_curve_kmh']])
    _require(wheelbase>1. and 0.<maximum<math.pi/2. and all(a>=0. and b>0. for a,b in curve)
             and all(b[0]>a[0] for a,b in zip(curve,curve[1:])), 'invalid installed prefix steering physics')
    u0=max(0.,u+omega0*side);residual=v-omega0*offset;current=omega0/u0 if u0>1e-9 else 0.
    def curvature(speed):
        scale=float(np.interp(max(0.,speed)*3.6,[p[0] for p in curve],[p[1] for p in curve])) if curve else 1.
        return math.tan(steer*maximum*scale)/wheelbase
    profiles=[('brake13_lower',-13.),('command8_nominal',8.*throttle-8.*brake),('throttle8_or_coast_upper',8.*throttle)]
    if request.get('command_kind')=='NAV_longitudinal_domain':
        _require(request.get('longitudinal_profiles')==[-13.,0.,8.], 'NAV command-prefix longitudinal bank changed')
        profiles=[('domain_brake13_lower',-13.),('domain_coast',0.),('domain_throttle8_upper',8.)]
    elif contract==CARRYOVER_MODEL_CONTRACT and prior_throttle>throttle:
        profiles.append(('previous_throttle8_carryover_upper',8.*prior_throttle))
    _require(horizon_s in (.2,.4),'unknown independent held-command integration horizon')
    times=np.arange(int(round(horizon_s/.005))+1,dtype=float)*.005;branches=[]
    for label,acceleration in profiles:
        for transition_kind,transition in [('linear',0.),('linear',.05),('linear',.2),('hold_then_command',.05),('hold_then_command',.2)]:
            for residual_mode in ('held','linear_decay'):
                rear=np.array([-side,-offset]);yaw=0.;poses=[[0.,0.,0.]];rear_poses=[[-side,-offset,0.]]
                rates=[current*u0 if transition>0. else curvature(u0)*u0];velocities=[[u0,residual]]
                for start,end in zip(times[:-1],times[1:]):
                    middle=.5*(start+end);dt=float(end-start);speed=max(0.,u0+acceleration*middle)
                    alpha=(1. if transition==0. else min(1.,middle/transition)) if transition_kind=='linear' else float(middle>=transition)
                    desired=curvature(speed)*speed
                    rate=(1.-alpha)*(current*speed)+alpha*desired
                    lateral=residual*(1. if residual_mode=='held' else max(0.,1.-middle/.2))
                    if horizon_s==.4 and start>=.2:
                        rate=desired
                        lateral=residual if residual_mode=='held' else 0.
                    midpoint=yaw+.5*dt*rate
                    rear=rear+dt*(speed*np.array([math.sin(midpoint),math.cos(midpoint)])+
                                  lateral*np.array([math.cos(midpoint),-math.sin(midpoint)]))
                    yaw+=dt*rate
                    center=rear+offset*np.array([math.sin(yaw),math.cos(yaw)])+side*np.array([math.cos(yaw),-math.sin(yaw)])
                    poses.append([float(center[0]),float(center[1]),float(yaw)])
                    rear_poses.append([float(rear[0]),float(rear[1]),float(yaw)])
                    rates.append(float(rate));velocities.append([float(speed),float(lateral)])
                branches.append(dict(profile=label,acceleration_mps2=acceleration,transition_s=transition,
                    transition_model=transition_kind+'_measured_current_curvature_to_command_curvature_times_rear_forward_speed',
                    residual_mode=residual_mode,times_s=times.tolist(),local_poses=poses,rear_local_poses=rear_poses,
                    yaw_rate_rad_s=rates,rear_body_velocity_mps=velocities))
    expected=dict(contract=contract,request=request,input_sha256=_prefix_json_hash(request),
        initial_rear_right_residual_mps=residual,initial_rear_forward_mps=u0,initial_current_curvature_inv_m=current,
        delayed_state_model='current_curvature_times_branch_forward_speed; zero numerical forward speed uses zero delayed yawrate',
        coordinate_convention='actor_origin_right_positive_forward_body_yaw_rad',
        rear_offset_scope=request.get('rear_offset_scope','caller_declared_not_independently_measured'),
        residual_envelope=dict(maximum_offset_m=.04,growth='linear_from_zero_over_hold',hold_s=.2,axes='actor_origin_local_right_forward'),
        calibration=dict(source='pre_P18_P17_46_interval_body_support_calibration',
            required_endpoint_error_m=.03085211579075169,fixed_endpoint_error_m=.04,
            source_sha256='9672ff164609b70804e8cf15f03418de9e2c7dbc240830732cf3261d0f7ae857',fixed_before_native_revision='p18'),
        physical_scope='explicit_engineering_branches_not_a_dynamics_or_reachable_set_guarantee',branches=branches)
    if not return_expected_only:
        _require(horizon_s==.2 and _proof_equal(model,expected) and _prefix_json_hash(model)==_prefix_json_hash(expected),
                 'independent rear-axle/body bank integration, state transform, curvature delay or B(t) differs')
    return expected


def _prefix_local_hull(model,extent,instant,preview=False):
    """Physical bank hull plus the fixed, decision-time B(t) square."""
    extent=np.asarray(extent,dtype=float)
    _require(extent.shape==(2,) and np.isfinite(extent).all() and min(extent)>0.,
             'invalid physical command-prefix footprint')
    envelope=(dict(maximum_offset_m=.08,growth='linear_from_zero_over_preview',hold_s=.4,
        actual_prefix_endpoint_m=.04,actual_prefix_hold_s=.2,axes='actor_origin_local_right_forward') if preview else
        dict(maximum_offset_m=.04,growth='linear_from_zero_over_hold',hold_s=.2,axes='actor_origin_local_right_forward'))
    horizon=.4 if preview else .2;count=81 if preview else 41
    _require(model.get('residual_envelope')==envelope,
        'command-prefix residual envelope is not the fixed pretrial B(t)')
    _require(0.<=instant<=horizon,'command-prefix hull queried outside its declared execution/ranking horizon')
    poses_at_time=[]
    for branch in model['branches']:
        times=np.asarray(branch['times_s'],dtype=float);poses=np.asarray(branch['local_poses'],dtype=float)
        _require(times.shape==(count,) and poses.shape==(count,3) and np.isfinite(poses).all()
                 and _same(times,np.arange(count)*.005,1e-12), 'command-prefix clock or bank body states differ')
        poses_at_time.append([float(np.interp(instant,times,poses[:,axis])) for axis in range(3)])
    poses=np.asarray(poses_at_time)
    forward=np.column_stack((np.sin(poses[:,2]),np.cos(poses[:,2])))
    right=np.column_stack((forward[:,1],-forward[:,0]))
    corners=[];e=.04*instant/.2
    for pose,f,r in zip(poses,forward,right):
        for along,across in ((-1,-1),(-1,1),(1,-1),(1,1)):
            point=pose[:2]+along*extent[0]*f+across*extent[1]*r
            for dx,dy in ((-e,-e),(-e,e),(e,-e),(e,e)):corners.append(point+np.array([dx,dy]))
    return _prefix_convex_hull(corners)


def _prefix_outside(point,polygon):
    starts=np.asarray(polygon,dtype=float);delta=np.roll(starts,-1,axis=0)-starts
    relative=np.asarray(point,dtype=float)-starts
    cross=delta[:,0]*relative[:,1]-delta[:,1]*relative[:,0]
    if np.min(cross)>=-1e-10:return 0.
    fraction=np.clip(np.sum(relative*delta,axis=1)/np.maximum(np.sum(delta*delta,axis=1),1e-15),0.,1.)
    return float(np.min(np.linalg.norm(relative-fraction[:,None]*delta,axis=1)))


def _rebuild_prefix_geometry(proof,installed):
    """Check the own-installation receipt; no new simulator measurement."""
    _require(proof==installed and proof.get('contract')=='same_frame_own_world_wheel_geometry_v1',
             'command-prefix geometry is not the actual installed navigation receipt')
    body={key:value for key,value in proof.items() if key!='sha256'}
    _require(proof.get('sha256')==_prefix_json_hash(body),'installed axle receipt hash differs')
    import carla
    pose=proof['actor_transform'];rotation=carla.Rotation(yaw=pose['yaw'],pitch=pose['pitch'],roll=pose['roll'])
    transform=carla.Transform(carla.Location(x=pose['x'],y=pose['y'],z=pose['z']),rotation)
    matrix=np.asarray(transform.get_matrix(),dtype=float)
    basis=matrix[:3,[1,0,2]].T
    world=np.asarray(proof['wheel_world_m'],dtype=float);origin=np.array([pose[k] for k in ('x','y','z')])
    _require(world.shape==(4,3) and np.isfinite(world).all() and np.isfinite(origin).all()
             and np.max(np.abs(basis.dot(basis.T)-np.eye(3)))<=1e-5
             and abs(abs(np.linalg.det(basis))-1.)<=1e-5,'invalid same-frame axle basis/world positions')
    local=(world-origin).dot(basis.T);order=np.argsort(local[:,1]);rear_indices=order[:2];front_indices=order[2:]
    rear=local[rear_indices].mean(axis=0);front=local[front_indices].mean(axis=0)
    _require(np.max(np.abs(local))<=5. and rear[1]<-.2 and front[1]>.2 and abs(rear[0])<=.05 and abs(front[0])<=.05
             and all(local[pair[0],0]*local[pair[1],0]<0. and np.ptp(local[pair,1])<=.05
                     for pair in (rear_indices,front_indices)), 'invalid own front/rear axle pairing')
    physics=proof['execution_physics'];measured=float(np.linalg.norm(front-rear));difference=measured-physics['wheelbase_m']
    expected=dict(actor_basis_right_forward_up=basis.tolist(),wheel_actor_right_forward_up_m=local.tolist(),
        actor_basis_source='Transform.get_matrix columns right=1 forward=0 up=2',
        rear_wheel_indices=rear_indices.tolist(),front_wheel_indices=front_indices.tolist(),
        rear_axle_actor_right_forward_up_m=rear.tolist(),front_axle_actor_right_forward_up_m=front.tolist(),
        rear_to_actor_forward_m=float(-rear[1]),rear_to_actor_right_m=float(-rear[0]),
        measured_wheelbase_m=measured,cached_wheelbase_difference_m=difference,wheelbase_check_tolerance_m=.001,
        maximum_steer_angle_rad=physics['maximum_steer_angle_rad'],steering_curve_kmh=physics['steering_curve_kmh'],
        source='own WheelPhysicsControl WORLD centimetres; same-frame actor full3D basis',
        scope='installed own axle geometry; no other actors or map truth used')
    _require(_proof_equal(proof,expected) and abs(difference)<=.001,
             'installed rear offset, full3D world-wheel conversion or cached steering physics differs')
    snapshot=proof['world_snapshot']
    _require(type(proof['capture_frame']) is int and proof['capture_frame']==snapshot['frame']
             and abs(_number(proof['capture_timestamp'])-_number(snapshot['elapsed_seconds']))<1e-6,
             'installation geometry did not use its stated simulation frame')
    return physics


def _bind_prefix_throttle(model,own,model_contract,prior_control,frame):
    _require(model.get('contract')==model_contract,'prefix model differs from the declared staged model')
    if model_contract==EXECUTION_PREFIX_MODEL_CONTRACT:
        _require('prior_applied_throttle' not in own and 'prior_throttle_source' not in own,
                 'legacy prefix state claims carryover evidence')
        return
    _require(model_contract==CARRYOVER_MODEL_CONTRACT and isinstance(prior_control,dict)
             and prior_control.get('frame')==frame-1
             and len(prior_control.get('returned_controls',[]))==1,
             'carryover requires the returned ego control on the immediately preceding simulator frame')
    throttle=_number(prior_control['returned_controls'][0].get('throttle'))
    _require(0.<=throttle<=1. and own.get('prior_throttle_source')==PRIOR_THROTTLE_SOURCE
             and _number(own.get('prior_applied_throttle'))==throttle
             and _number(model['request'].get('prior_applied_throttle'))==throttle,
             'previous throttle in current state and model does not match the prior applied control')


def _rebuild_prefix_state(row,prefix,scene,context,installed,model_contract,prior_control):
    own=prefix['own_state'];geometry=prefix['geometry']
    physics=_rebuild_prefix_geometry(geometry,installed)
    raw={key:value for key,value in own.items() if key!='sha256'}
    _require(own.get('sha256')==_prefix_json_hash(raw)
             and own.get('contract')=='same_frame_own_actor_execution_state_v1'
             and own.get('source')=='same-frame own actor get_velocity and get_angular_velocity world-z deg/s'
             and own.get('scope')=='runtime own state; no future yaw differences or other actor state',
             'prefix raw own-state receipt is invalid')
    ego=scene['ego'];pose=ego['transform']
    _require(own.get('actor_id')==ego['id']==geometry['actor_id'] and geometry['actor_type']==ego['type_id']
             and type(own.get('step')) is int and own['step']==row['step']
             and own.get('world_frame')==scene['frame']==context['frame']
             and abs(_number(own['timestamp'])-_number(row['now']))<1e-9
             and abs(_number(own['world_elapsed_seconds'])-_number(scene['t']))<1e-6
             and geometry['capture_frame']<=own['world_frame']
             and geometry['capture_timestamp']<=own['world_elapsed_seconds']+1e-6
             and all(abs(_number(own['actor_transform'][key])-_number(pose[key]))<1e-6 for key in ('x','y','z','yaw','pitch','roll'))
             and all(abs(_number(own['actor_transform'][key])-_number(context['ego_pose'][key]))<1e-5 for key in ('x','y','yaw')),
             'prefix own state is not the current actual actor/frame/pose or uses future installation geometry')
    velocity=np.array([_number(ego['velocity_world'][key]) for key in ('x','y','z')])
    angular=np.array([_number(ego['angular_velocity_degrees_per_s'][key]) for key in ('x','y','z')])
    angle=math.radians(_number(pose['yaw']));forward=np.array([math.cos(angle),math.sin(angle)]);right=np.array([-forward[1],forward[0]])
    expected=dict(velocity_world_mps=velocity.tolist(),angular_velocity_world_deg_s=angular.tolist(),
        initial_forward_mps=float(velocity[:2].dot(forward)),initial_actor_right_mps=float(velocity[:2].dot(right)),
        initial_yaw_rate_rad_s=math.radians(float(angular[2])),planar_basis_world_xy=[right.tolist(),forward.tolist()])
    _require(_proof_equal(own,expected),'raw current velocity/yaw-rate or planar rear/body transform differs from exact-frame observations')
    _bind_prefix_throttle(prefix['model'],own,model_contract,prior_control,scene['frame'])
    request=prefix['model']['request']
    expected_request={key:own[key] for key in ('initial_forward_mps','initial_actor_right_mps','initial_yaw_rate_rad_s')}
    expected_request.update(rear_to_actor_forward_m=geometry['rear_to_actor_forward_m'],rear_to_actor_right_m=geometry['rear_to_actor_right_m'],
        rear_offset_scope='installed_same_actor_world_wheel_capture',physics=physics,hold_s=.2,dt_s=.005,
        own_state_sha256=own['sha256'],geometry_sha256=geometry['sha256'])
    _require(_proof_equal(request,expected_request),'model request does not consume the same-frame own state and installed rear axle')
    return own,physics


def _rebuild_prefix_roi(row,prefix,extent):
    model=prefix['model'];points=[]
    for branch in model['branches']:
        poses=np.asarray(branch['local_poses'],dtype=float);times=np.asarray(branch['times_s'],dtype=float)
        for pose,t in zip(poses,times):
            forward=np.array([math.sin(pose[2]),math.cos(pose[2])]);right=np.array([math.cos(pose[2]),-math.sin(pose[2])])
            e=.04*float(t)/.2
            for a,b in ((-1,-1),(-1,1),(1,-1),(1,1)):
                corner=pose[:2]+a*extent[0]*forward+b*extent[1]*right
                points.extend((corner+[-e,-e],corner+[e,e]))
    points=np.asarray(points);bounds=[points.min(axis=0).tolist(),points.max(axis=0).tolist()]
    available=np.asarray(row['roi_bounds'],dtype=float)
    _require(available.shape==(2,2) and np.isfinite(available).all() and np.all(available[0]<=available[1]),
             'invalid assembled field ROI')
    contained=bool(np.all(np.asarray(bounds[0])>=available[0]-1e-9) and np.all(np.asarray(bounds[1])<=available[1]+1e-9))
    expected=dict(ok=contained,method='full_tracking_body_and_prefix_error_AABB_contained_in_assembled_field_ROI',
        required_bounds=bounds,field_bounds=row['roi_bounds'],full_tracking_extent=list(extent),all_existing_fused_forecasts_preserved=True)
    _require(_proof_equal(prefix['roi_support'],expected),'prefix support was not covered by the original field ROI before single-source assembly')
    seed=row['prefix_roi_seed'];own=prefix['own_state'];geometry=prefix['geometry']
    a=geometry['rear_to_actor_forward_m'];b=geometry['rear_to_actor_right_m'];omega=own['initial_yaw_rate_rad_s']
    u=max(0.,own['initial_forward_mps']+omega*b);residual=own['initial_actor_right_mps']-omega*a
    radius=u*.2+.5*8.*.2**2+abs(residual)*.2+2.*math.hypot(a,b)+float(np.linalg.norm(extent))+.04*math.sqrt(2.)
    expected_seed=dict(points=[[-radius,-radius],[-radius,radius],[radius,-radius],[radius,radius]],
        bounds=[[-radius,-radius],[radius,radius]],bound_radius_m=radius,
        method='rear_arc_length_plus_rigid_offset_and_full_tracking_diagonal_plus_error_square',
        effective_extent=list(extent),own_state=own,geometry=geometry,
        scope='conservative actual-prefix ROI support only; no new perception targets or prediction sources')
    _require(_proof_equal(seed,expected_seed) and np.all(available[0]<=-radius+1e-9) and np.all(available[1]>=radius-1e-9),
             'assembled field ROI did not include the current causal prefix support seed before source filtering')
    return contained


def _prefix_hull_grid(polygon,exact):
    low=np.ceil(polygon.min(axis=0)/.1).astype(np.int64);high=np.floor(polygon.max(axis=0)/.1).astype(np.int64)
    xs=np.arange(low[0],high[0]+1,dtype=np.int64)*.1;ys=np.arange(low[1],high[1]+1,dtype=np.int64)*.1
    grid=np.column_stack((np.repeat(xs,len(ys)),np.tile(ys,len(xs))));inside=np.ones(len(grid),dtype=bool)
    for start,end in zip(polygon,np.roll(polygon,-1,axis=0)):
        delta=end-start;relative=grid-start;inside&=(delta[0]*relative[:,1]-delta[1]*relative[:,0]>=0.)
    grid=grid[inside];queries=[];seen=set()
    def add(point):
        key=tuple(point)
        if key not in seen:seen.add(key);queries.append(point)
    for point in exact:add(point)
    for start,end in zip(polygon,np.roll(polygon,-1,axis=0)):
        for point in np.linspace(start,end,max(1,int(math.ceil(np.linalg.norm(end-start)/.1)))+1):add(point)
    count=len(queries)
    for point in grid:add(point)
    return grid,np.asarray(queries),dict(world_index_range=[int(low[0]),int(high[0]),int(low[1]),int(high[1])],
        exact_corner_center_and_hull_edge_query_points=count)


def _rebuild_prefix_road(row,prefix,preview=False):
    proof=prefix['road'];model=prefix['model'];own=prefix['own_state'];extent=np.asarray(row['physical_ego_extent'],dtype=float)
    count=81 if preview else 41
    contract=('sampled_same_command_road_preview_driving_surface_v1' if preview else
              'sampled_causal_bank_body_hull_driving_surface_v1')
    _require(isinstance(proof,dict) and type(proof.get('ok')) is bool
             and proof.get('contract')==contract,
             'missing sampled physical bank-hull road certificate')
    times=np.arange(count)*.005;local=[_prefix_local_hull(model,extent,float(t),preview) for t in times]
    basis=np.asarray(own['planar_basis_world_xy']);position=np.array([own['actor_transform']['x'],own['actor_transform']['y']])
    world=[_prefix_convex_hull(p.dot(basis)+position) for p in local]
    expected=dict(contract=contract,physical_extent=extent.tolist(),
        times_s=times.tolist(),local_hulls=[p.tolist() for p in local],local_hulls_sha256=[_road_array_hash(p) for p in local],
        world_hulls=[p.tolist() for p in world],world_hulls_sha256=[_road_array_hash(p) for p in world],
        grid_spacing_m=.1,maximum_edge_spacing_m=.1,maximum_road_z_error_m=.5,
        grid_layout='fixed_world_xy_lattice_inside_bank_hull_plus_exact_corners_centers_and_edges_v1',
        world_grid_origin_xy=[0.,0.],inside_rule='all CCW hull edge cross products >=0; no tolerance',
        resolver=dict(kind='pinned_legal_neighbour_LaneFootprintMap',class_source_sha256=LANE_FOOTPRINT_MAP_SHA256,
            runtime_code_identity_checked=True,context_unchanged=True,one_resolver_layer=True),poses_planned=count,
        scope=('81 discrete same-command physical bank hulls and continued linear local error square for optional road ranking; not an actual execution/contact certificate' if preview else
               '41 discrete physical bank hulls plus linearly growing local error square; sampled road, not continuous polygon containment'))
    _require(_proof_equal(proof,expected) and _same(proof['physical_extent'],extent,0.),
             'prefix body hulls, B(t), transforms, exact physical extent or pinned map context differ')
    cache_context=proof['resolver'].get('cache_context')
    if cache_context is not None:
        _require(isinstance(cache_context,dict) and set(cache_context)=={'contract','source','world_id','actor_id','world_frame',
            'planner_timestamp','world_elapsed_seconds','pose_matches'}
            and cache_context['contract']=='same_frame_bound_road_context_cache_v1'
            and cache_context['source'] in ('manager_road_validation_context','actor_world_map_fallback')
            and type(cache_context['world_id']) is int and cache_context['world_id']>=0
            and type(cache_context['actor_id']) is int and cache_context['actor_id']==own['actor_id']
            and type(cache_context['world_frame']) is int and cache_context['world_frame']==own['world_frame']
            and _number(cache_context['planner_timestamp'])==_number(own['timestamp'])==_number(row['now'])
            and _number(cache_context['world_elapsed_seconds'])==_number(own['world_elapsed_seconds'])
            and cache_context['pose_matches'] is True,
            'road exact cache reused a different own actor/frame/pose/clock or unbound map context')
    bodies=proof['body_checks']
    _require(isinstance(bodies,list) and 0<len(bodies)<=count and type(proof.get('poses_checked')) is int
             and proof['poses_checked']==len(bodies),'prefix road lacks its executed ordered body samples')
    totals={name:0 for name in ('query_requests','query_cache_hits','resolver_calls','actual_raw_map_queries')}
    materialized_grid=materialized_queries=hull_hits=0;failure=None
    for index,body in enumerate(bodies):
        poses=np.array([b['local_poses'][index] for b in model['branches']],dtype=float)
        forward=np.column_stack((np.sin(poses[:,2]),np.cos(poses[:,2])))
        right=np.column_stack((forward[:,1],-forward[:,0]))
        corners=np.array([p[:2]+a*extent[0]*f+b*extent[1]*r for p,f,r in zip(poses,forward,right)
            for a,b in ((-1,-1),(-1,1),(1,-1),(1,1))])
        exact=np.vstack((corners,poses[:,:2])).dot(basis)+position
        grid,queries,metadata=_prefix_hull_grid(world[index],exact)
        materialized_grid+=len(grid);materialized_queries+=len(queries)
        _require(_proof_equal(body,dict(index=index,time_s=float(times[index]),grid_points=len(grid),grid_sha256=_road_array_hash(grid),
            exact_points_sha256=_road_array_hash(exact),query_points=len(queries),query_points_sha256=_road_array_hash(queries),**metadata)),
            'prefix full-body corner/centre/edge/interior query geometry or hash differs')
        _require(type(body.get('ok')) is bool and type(body.get('hull_cache_hit')) is bool,
                 'invalid prefix body/cache result')
        for name in totals:
            _require(type(body.get(name)) is int and body[name]>=0,'invalid prefix road counter: '+name)
            totals[name]+=body[name]
        requests=body['query_requests'];hits=body['query_cache_hits'];calls=body['resolver_calls'];raw=body['actual_raw_map_queries']
        _require(0<requests<=len(queries) and 0<=hits<=requests and calls==requests-hits and calls<=raw<=2*calls,
                 'prefix query/cache evidence omits actual checks')
        if body['hull_cache_hit']:
            hull_hits+=1;_require(hits==requests and calls==raw==0,'cached prefix hull claims new raw map observations')
        driving=body['driving_queries'];height=_number(body['maximum_z_error_m'])
        _require(type(driving) is int and 0<=driving<=requests and height>=0.,'invalid prefix Driving/elevation counters')
        if body['ok']:
            _require(body.get('failure') is None and requests==len(queries) and driving==requests and height<=.5,
                     'successful prefix hull omitted full physical-grid coverage or failed height')
        else:
            _require(index==len(bodies)-1,'prefix road continued past first failed hull')
            item=body['failure'];lookup=item['lookup']
            _require(type(item.get('query_index')) is int and item['query_index']==requests-1
                     and _same(item['world_xy'],queries[requests-1],0.) and type(lookup.get('driving')) is bool,
                     'prefix failure is not the actual ordered physical-body query')
            waypoint=lookup.get('waypoint');z_error=lookup.get('z_error_m')
            if waypoint is None:
                _require(lookup['driving'] is False and z_error is None,'missing prefix waypoint claims support')
            else:
                _require(all(type(waypoint.get(k)) is int for k in ('road_id','section_id','lane_id'))
                         and (not lookup['driving'] or waypoint['lane_id']!=0)
                         and isinstance(waypoint.get('lane_type'),str) and type(waypoint.get('is_junction')) is bool
                         and abs(_number(z_error)-abs(_number(waypoint['z'])-_number(own['actor_transform']['z'])))<1e-9
                         and height+1e-9>=_number(z_error), 'invalid prefix road waypoint/elevation observation')
            if item['reason']=='outside_driving_surface':
                _require(not lookup['driving'] and driving==requests-1,'prefix outside-road failure counters disagree')
            else:
                _require(item['reason']=='wrong_driving_surface_elevation' and lookup['driving'] is True
                         and driving==requests and _number(z_error)>.5 and height>.5,'unverified prefix height failure')
            failure=dict(pose_index=index,time_s=float(times[index]),**item)
    _require(all(type(proof.get(name)) is int and proof[name]==value for name,value in totals.items())
             and proof.get('hull_cache_hits')==hull_hits and proof.get('materialized_grid_points')==materialized_grid
             and proof.get('materialized_query_points')==materialized_queries,
             'prefix road complete per-hull totals or cache counts differ')
    success=failure is None and len(bodies)==count
    _require(proof['ok'] is success and _proof_equal(proof.get('failure'),failure)
             and proof.get('reason')==('all_sampled_causal_bank_hulls_driving' if success else failure['reason'] if failure else None)
             and proof.get('planned_grid_materialized') is success
             and proof.get('planned_grid_points')==(materialized_grid if success else None)
             and proof.get('planned_query_points')==(materialized_queries if success else None),
             'prefix road final result conceals early stop or falsely materialized future grid totals')
    return dict(road_ok=success,poses_planned=count,poses_checked=len(bodies),materialized_grid_points=materialized_grid,
        materialized_query_points=materialized_queries,planned_grid_points=proof['planned_grid_points'],
        planned_query_points=proof['planned_query_points'],hull_cache_hits=hull_hits,**totals,independent_map_query=False,
        continuous_road_containment=False,cache_context_rebuilt=cache_context is not None,
        world_id_scope='pinned runtime attestation; not independently remeasured raw episode identity' if cache_context is not None else None)


def _rebuild_control_preview(preview,base,row):
    """Rebuild a ranking-only continuation; never replace the actual .2 s proof."""
    _require(isinstance(preview,dict) and preview.get('contract')==CONTROL_PREVIEW_CONTRACT
             and type(preview.get('available')) is bool and type(preview.get('ok')) is bool,
             'invalid optional road-preview ranking record')
    expected_source=dict(base_prefix_sha256=_prefix_json_hash(base),base_model_sha256=_prefix_json_hash(base['model']),
        base_control_sha256=_prefix_json_hash(base['control']),own_state_sha256=base['own_state']['sha256'],
        geometry_sha256=base['geometry']['sha256'])
    if preview.get('source') is not None:
        _require(preview['source']==expected_source,'road preview is not bound to its exact current hard-safe actual prefix/control/state/axle receipt')
    if preview.get('scope') is not None:
        _require(preview['scope']==CONTROL_PREVIEW_SCOPE,'optional road preview claims a different execution/contact/dynamics scope')
    if not preview['available']:
        _require(preview['ok'] is False and preview.get('reason')=='control_preview_unavailable'
                 and isinstance(preview.get('detail'),str) and preview['detail'],
                 'unavailable optional preview was promoted to a road-ranking pass')
        _require(preview.get('road') is None,'unavailable preview claims a completed road observation')
        if preview.get('model') is None:
            return dict(available=False,preview_ok=False,road=None,model_reintegrated=False)
    else:
        _require(preview.get('source')==expected_source and preview.get('scope')==CONTROL_PREVIEW_SCOPE,
                 'available road preview omitted its exact base source or limited scope')
    base_model=base['model'];_rebuild_prefix_model(base_model)
    expected=_rebuild_prefix_model(base_model,horizon_s=.4,return_expected_only=True)
    prefix_hash=_prefix_json_hash(base_model['branches'])
    expected.update(contract=CONTROL_PREVIEW_MODEL_CONTRACT,source_actual_model_contract=base_model['contract'],
        source_actual_model_sha256=_prefix_json_hash(base_model),actual_prefix_s=.2,preview_horizon_s=.4,dt_s=.005,
        residual_decay_clock_s=.2,source_first_41_branches_sha256=prefix_hash,extended_first_41_branches_sha256=prefix_hash,
        actual_prefix_residual_envelope=base_model['residual_envelope'],
        residual_envelope=dict(maximum_offset_m=.08,growth='linear_from_zero_over_preview',hold_s=.4,
            actual_prefix_endpoint_m=.04,actual_prefix_hold_s=.2,axes='actor_origin_local_right_forward'),physical_scope=CONTROL_PREVIEW_SCOPE)
    model=preview['model']
    _require(_proof_equal(model,expected) and _prefix_json_hash(model)==_prefix_json_hash(expected),
             'independent .4 s same-command continuation, original .2 s decay clock or linear B rate differs')
    keys=('times_s','local_poses','rear_local_poses','yaw_rate_rad_s','rear_body_velocity_mps')
    truncated=[{key:value[:41] if key in keys else value for key,value in branch.items()} for branch in model['branches']]
    _require(_prefix_json_hash(truncated)==prefix_hash,'preview changed any first41 actual branch state')
    if not preview['available']:
        return dict(available=False,preview_ok=False,road=None,model_reintegrated=True)
    proxy=dict(model=model,road=preview['road'],own_state=base['own_state'])
    road=_rebuild_prefix_road(row,proxy,preview=True)
    cache_context=base['road']['resolver'].get('cache_context')
    if cache_context is not None:
        _require(preview['road']['resolver'].get('cache_context')==cache_context,
                 'optional road continuation changed the actual-prefix bound map/actor/frame context')
    _require(preview['road']['local_hulls_sha256'][:41]==base['road']['local_hulls_sha256']
             and preview['road']['world_hulls_sha256'][:41]==base['road']['world_hulls_sha256']
             and len(preview['road']['body_checks'])>=41
             and all(b['ok'] is True for b in preview['road']['body_checks'][:41]),
             'road continuation changed the actual physical first41 hulls or contradicts their completed hard road coverage')
    _require(preview['ok'] is road['road_ok'] and preview.get('reason')==('road_preview_clear' if road['road_ok'] else 'road_preview_rejected'),
             'optional road ranking result hides an actual failed or unqueried preview hull')
    return dict(available=True,preview_ok=road['road_ok'],road=road,model_reintegrated=True,
        first_41_exact=True,ranking_only=True,preview_contact_evaluated=False,preview_is_execution_or_dynamics_guarantee=False)


def _road_samples(points,pose):
    world,initial_heading=_road_world(np.vstack(([0.,0.],points)),pose)
    world=world.astype(float)
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(world,axis=0),axis=1))]
    valid=np.r_[True,np.diff(arc)>1e-6]
    if arc[-1]<1e-5:samples=world[:1]
    else:
        distances=np.linspace(0.,arc[-1],int(math.ceil(arc[-1]/.4))+1)
        samples=np.column_stack([np.interp(distances,arc[valid],world[valid,axis]) for axis in (0,1)])
    last=initial_heading;headings=[]
    for index,center in enumerate(samples):
        delta=samples[min(index+1,len(samples)-1)]-center
        heading=delta/np.linalg.norm(delta) if np.linalg.norm(delta)>1e-4 else last
        headings.append(heading/np.linalg.norm(heading));last=heading
    return samples,headings


def _public_support_projection(points,position):
    points=np.asarray(points,dtype=float);delta=np.diff(points,axis=0)
    lengths=np.linalg.norm(delta,axis=1)
    _require(len(lengths)>0 and np.min(lengths)>1e-6,'recovered public support is degenerate')
    raw=np.sum((position-points[:-1])*delta,axis=1)/lengths**2
    clipped=np.clip(raw,0.,1.);projected=points[:-1]+clipped[:,None]*delta
    index=int(np.argmin(np.linalg.norm(projected-position,axis=1)))
    arc=np.r_[0.,np.cumsum(lengths)]
    return dict(segment_index=index,unclamped_u=float(raw[index]),clipped_u=float(clipped[index]),
        station_m=float(arc[index]+clipped[index]*lengths[index]),
        closest_world_xy=projected[index].tolist(),distance_m=float(np.linalg.norm(projected[index]-position))),arc


def _rebuild_exhausted_navigation(row,route,folder,identity):
    """Join the exhausted bound NAV state to its installed public GPS route.

    NAV uses its GPS-plane coordinates, not CARLA world x/y. The current
    route-planner conversion is fixed; only the actual bound object's pose
    and rotation are runtime observations, not independently replayed GNSS.
    """
    proof=row['terminal_reference_navigation'];step=row['step']
    _require(isinstance(proof,dict) and proof.get('contract')=='same_frame_exhausted_public_navigation_v1'
             and proof.get('source')=='bound Navigation object + installed route_planner conversion'
             and proof.get('scope')=='runtime_current_NAV_state; not_independent_raw_GNSS_remeasurement'
             and proof.get('provider_bound') is True
             and type(proof.get('requested_step')) is int and proof['requested_step']==step
             and type(proof.get('observed_step')) is int and proof['observed_step']==step,
             'terminal recovery lacks a fresh same-frame bound public Navigation observation')
    _require('navigation_control.py' in identity['sha256'] and 'navigation_route.json' in identity['sha256']
             and route.get('accepted') is True and route.get('gps_scope')=='native_interpolation_public_route',
             'terminal navigation source or original installed public route is unverified')
    route_hash=_digest(folder/'navigation_route.json')
    _require(proof.get('published_route_file_sha256')==route_hash
             and identity['sha256']['navigation_route.json']==route_hash,
             'terminal Navigation refers to another public route receipt')
    installed=list(folder.glob('*_navigation_control.identity.json'))
    _require(len(installed)==1,'terminal recovery lacks one installed Navigation identity')
    installed=json.loads(installed[0].read_text())
    gps=np.asarray([[point['lat'],point['lon']] for point in route['gps_route']],dtype=float)
    _require(gps.ndim==2 and gps.shape[1]==2 and len(gps)>=2 and np.isfinite(gps).all()
             and installed.get('version')=='NAV_PP_V1' and installed.get('route_sha256')==route_hash
             and type(installed.get('points')) is int and installed['points']==len(gps),
             'terminal GPS points differ from the installed Navigation route identity')
    mean=np.asarray(proof['gps_conversion_mean'],dtype=float)
    scale=np.asarray(proof['gps_conversion_scale'],dtype=float)
    _require(_same(mean,[0.,0.],0.) and _same(scale,[111324.60662786,111319.490945],0.),
             'terminal Navigation changed the current fixed public GPS conversion')
    raw=(gps-mean)*scale;keep=[0]
    for index in range(1,len(raw)):
        if np.linalg.norm(raw[index]-raw[keep[-1]])>1e-4:keep.append(index)
    points=raw[keep]
    _require(len(points)>=2 and _same(proof['points_navigation_xy'],points,0.)
             and proof.get('points_sha256')==_road_array_hash(points),
             'terminal Navigation points are not the original installed GPS polyline')
    position=np.asarray(proof['position_navigation_xy'],dtype=float)
    rotation=np.asarray(proof['rotation_navigation_local_to_navigation_xy'],dtype=float)
    _require(position.shape==(2,) and rotation.shape==(2,2)
             and np.isfinite(position).all() and np.isfinite(rotation).all()
             and np.allclose(rotation.T.dot(rotation),np.eye(2),atol=1e-6,rtol=0.)
             and abs(float(np.linalg.det(rotation))-1.)<=1e-6,
             'terminal bound Navigation has an invalid measured pose or rotation')
    projection,arc=_public_support_projection(points,position)
    remaining=float(arc[-1]-projection['station_m'])
    _require(abs(_number(proof['maximum_exhausted_support_m'])-.1)<1e-12
             and abs(_number(proof['remaining_m'])-remaining)<1e-9 and 0.<=remaining<.1,
             'terminal recovery ran before the actual front-point Navigation support was exhausted')
    return dict(navigation_exhaustion_verified=True,navigation_front_remaining_m=remaining,
                navigation_route_identity_verified=True,independent_gnss_replay=False)


def _rebuild_terminal_recovery(row,world,position,forward,local_transform):
    """Reconstruct the bounded route suffix and interpolation, never a new goal.

    The returned virtual prefix/extension is only for checking the existing
    map-extension proof. The actual planning reference is separately checked
    against the forward samples; no exhausted native prefix is invented.
    """
    proof=row['terminal_reference_recovery']
    _require(isinstance(proof,dict) and type(proof.get('recovered')) is bool
             and row.get('published_reference')==[],
             'terminal recovery masquerades as an available current navigation reference')
    direction=world[-1,:2]-world[-2,:2];direction=direction/np.linalg.norm(direction)
    forward=np.asarray([float(forward.x),float(forward.y)],dtype=float)
    norm=float(np.linalg.norm(forward))
    _require(np.isfinite(forward).all() and norm>=.9,'invalid own recovery heading')
    forward/=norm
    route_projection,route_arc=_public_support_projection(world[:,:2],position)
    distance=float(np.linalg.norm(position-world[-1,:2]))
    remaining=float(route_arc[-1]-route_projection['station_m'])
    heading=float(np.dot(forward,direction));minimum=math.cos(math.radians(20.))
    expected=dict(method='terminal_published_route_recovery_v1',attempted=True,
        inputs='fixed_published_world_route_own_transform_public_map_only',
        scope='bounded_spatial_map_support_not_navigation_goal_or_prediction_extension',
        published_route_sha256=_road_array_hash(world),published_route_points=len(world),
        published_endpoint_world=world[-1].tolist(),endpoint_distance_m=distance,
        maximum_endpoint_distance_m=2.,route_projection=route_projection,projected_remaining_m=remaining,
        trigger_remaining_m=16.,own_heading_dot=heading,minimum_heading_dot=minimum,
        reference_distance_limit_m=28.,minimum_support_m=.1,step_m=.25,first_tangent_minimum_forward=.2)
    _require(_proof_equal(proof,expected),'terminal recovery changed original route identity, own-pose projection or near-end gates')
    def finish(reason,base=None,virtual=None):
        recovered=reason=='terminal_public_map_reference_recovered'
        _require(proof['recovered'] is recovered and proof.get('reason')==reason,
                 'terminal recovery acceptance differs from its independently rebuilt eligibility')
        if not recovered:
            _require(row.get('field_built') is False and row.get('reference') in (None,[]),
                     'failed recovery nevertheless supplies a planning reference')
        extension=proof.get('map_extension')
        _require(row.get('terminal_map_support')==extension,
                 'terminal recovery and its separately recorded map extension differ')
        return base,virtual,extension,dict(recovered=recovered,recovery_reason=reason,
            actual_reference_points=len(row['reference']) if recovered else 0,
            source='fixed_published_route_suffix_and_unique_map_support',
            original_navigation_prefix_available=False)
    if distance>2.:
        _require(proof.get('map_extension') is None,'ineligible recovery queried map support')
        return finish('own_pose_not_near_published_endpoint')
    if remaining>=16.:
        _require(proof.get('map_extension') is None,'nonterminal recovery queried map support')
        return finish('published_route_not_terminal')
    if heading<minimum:
        _require(proof.get('map_extension') is None,'wrong-heading recovery queried map support')
        return finish('own_heading_not_forward_on_terminal_route')
    base_index=max(0,int(np.searchsorted(route_arc,route_arc[-1]-16.,side='left'))-1)
    base=world[base_index:].copy();base_local=np.asarray(local_transform(base[:,:2]),dtype=float)
    _require(_proof_equal(proof,dict(base_start_index=base_index,base_world_xyz=base.tolist(),
        base_world_sha256=_road_array_hash(base),base_local=base_local.tolist(),
        base_local_sha256=_road_array_hash(base_local))),
        'terminal recovery suffix or shared original-route transform differs')
    extension=proof.get('map_extension')
    _require(isinstance(extension,dict) and type(extension.get('extended')) is bool,
             'eligible terminal recovery lacks the original map-extension proof')
    appended=np.asarray(extension.get('appended_world'),dtype=float)
    virtual=(np.vstack((base_local,np.asarray(local_transform(appended),dtype=float)))
             if len(appended) else base_local.copy())
    if not extension['extended'] or extension.get('reason') not in ('maximum_extension_reached','public_lane_ended'):
        return finish('terminal_map_extension_unavailable_or_ambiguous',base_local,virtual)
    _require(appended.ndim==2 and appended.shape[1]==2 and len(appended)>0 and np.isfinite(appended).all(),
             'terminal recovery has no finite unique public-map support')
    support=np.vstack((base[:,:2],appended))
    projection,arc=_public_support_projection(support,position)
    available=float(arc[-1]-projection['station_m']);supported=min(28.,available)
    _require(_proof_equal(proof,dict(support_world_xy=support.tolist(),support_world_sha256=_road_array_hash(support),
        support_projection=projection,support_arc_m=float(arc[-1]),available_ahead_m=available,sampled_support_m=supported)),
        'terminal recovery projected or sampled support differs from the actual fixed route/map polyline')
    if supported<.1:return finish('insufficient_forward_terminal_map_support',base_local,virtual)
    offset=min(.25,supported/3.);count=max(3,int(math.ceil(supported/.25)))
    stations=projection['station_m']+np.linspace(offset,supported,count)
    sampled=np.column_stack([np.interp(stations,arc,support[:,axis]) for axis in range(2)])
    local=np.asarray(local_transform(sampled),dtype=float)
    first=local[1]-local[0];length=float(np.linalg.norm(first))
    tangent=float(first[1]/length) if length>1e-6 else 0.
    _require(_proof_equal(proof,dict(sample_start_offset_m=offset,sample_count=count,
        sample_stations_m=stations.tolist(),sampled_world_xy=sampled.tolist(),
        sampled_world_sha256=_road_array_hash(sampled),reference_sha256=_road_array_hash(local),
        first_tangent_forward=tangent,first_local_forward_m=float(local[0,1]),
        sample_rule='projection_s_plus_linspace_min_step_or_support_over_3_to_support',
        behind_source_is_provenance_only=True,original_navigation_goal_unchanged=True,
        original_prediction_horizon_unchanged=True)),
        'terminal recovery changed forward sampling, source geometry, local transform or goal/horizon distinction')
    if tangent<=.2:return finish('terminal_reference_first_tangent_not_forward',base_local,virtual)
    _require(_same(row.get('reference'),local,0.),
             'actual planning reference differs from reconstructed causal terminal forward samples')
    return finish('terminal_public_map_reference_recovered',base_local,virtual)


def _definition_sha256(source,names):
    """Hash a pinned source definition without importing its policy module.

    inspect.getblock preserves the same indentation and trailing newline as
    inspect.getsource, including on the project's Python 3.7 runtime.
    """
    scope=ast.parse(source)
    for name in names:
        matches=[node for node in scope.body if isinstance(node,(ast.FunctionDef,ast.ClassDef))
                 and node.name==name]
        _require(len(matches)==1,'native road adapter source definition is not unique: '+name)
        scope=matches[0]
    block=''.join(inspect.getblock(source.splitlines(keepends=True)[scope.lineno-1:]))
    return hashlib.sha256(block.encode()).hexdigest()


def _native_adapter_capability(folder,identity):
    """Detect the declared frozen-source feature, never the presence of a row key."""
    source=(folder/'l2_field/junction_road.py').read_text()
    constants={}
    for node in ast.parse(source).body:
        if isinstance(node,ast.Assign):
            for target in node.targets:
                if isinstance(target,ast.Name) and target.id in (
                        'NATIVE_ADAPTER_CONTRACT','NATIVE_SOURCE_SHA256',
                        'KNOWN_WRAPPER_SOURCE_SHA256','LANE_FOOTPRINT_MAP_SOURCE_SHA256'):
                    _require(target.id not in constants,'duplicate native adapter identity constant')
                    constants[target.id]=ast.literal_eval(node.value)
    if 'NATIVE_ADAPTER_CONTRACT' not in constants:return False
    contract=constants['NATIVE_ADAPTER_CONTRACT']
    _require(contract in (NATIVE_ADAPTER_CONTRACT_V1,NATIVE_ADAPTER_CONTRACT),
             'unknown frozen native road adapter contract')
    _require(constants==dict(NATIVE_ADAPTER_CONTRACT=contract,
        NATIVE_SOURCE_SHA256=NATIVE_ROAD_SOURCE_SHA256,
        KNOWN_WRAPPER_SOURCE_SHA256=ADAPTIVE_ROAD_WRAPPER_SHA256,
        LANE_FOOTPRINT_MAP_SOURCE_SHA256=LANE_FOOTPRINT_MAP_SHA256),
        'frozen native road adapter contract or source identities differ')
    _require('l2_field/junction_road.py' in identity['sha256'],
             'native road adapter implementation is not pinned')
    return contract


def _rebuild_native_adapter(road,folder,identity,required,source_cache):
    """Check runtime adapter declarations against independently read frozen source.

    Closed-over function and shared-map object identities are runtime checks
    performed by that pinned implementation, not offline map/RPC observations.
    """
    _require(required is False or required in (NATIVE_ADAPTER_CONTRACT_V1,NATIVE_ADAPTER_CONTRACT),
             'native adapter capability is not a verified frozen contract')
    adapter=road.get('native_adapter')
    if adapter is None:
        _require(not required or 'junction_union' not in road,
                 'new native road adapter result omits its identity/context evidence')
        return None
    _require(isinstance(adapter,dict),'invalid native road adapter record')
    _require(required is not False,'archived source does not declare native adapter identity evidence')
    kind=adapter.get('kind')
    allowed=(('raw_native','adaptive_bypass_lane_footprint') if required==NATIVE_ADAPTER_CONTRACT_V1
             else ('progressive_lane_footprint','adaptive_bypass_lane_footprint'))
    _require(kind in allowed,
             'unknown native road adapter kind')
    wrapped=kind=='adaptive_bypass_lane_footprint'
    uses_map=kind in ('progressive_lane_footprint','adaptive_bypass_lane_footprint')
    available='junction_union' in road
    _require(type(adapter.get('guard_map_is_validator_map')) is bool
             and type(adapter.get('context_restored')) is bool,
             'native road adapter shared-context flags are not Boolean')
    expected=dict(contract=required,kind=kind,
        native_source_sha256=NATIVE_ROAD_SOURCE_SHA256,
        wrapper_source_sha256=ADAPTIVE_ROAD_WRAPPER_SHA256 if wrapped else None,
        lane_footprint_map_source_sha256=LANE_FOOTPRINT_MAP_SHA256 if uses_map else None,
        runtime_code_identity_checked=True,wrapper_closed_over_native=True if wrapped else None,
        guard_map_is_validator_map=True if available else adapter['guard_map_is_validator_map'],
        map_context_kind='LaneFootprintMap' if uses_map else 'raw_map',
        context_restored=True if available else adapter['context_restored'])
    _require(set(adapter)==set(expected) and _proof_equal(adapter,expected),
             'native road adapter source, closure or shared-context declaration differs')
    if uses_map:
        name='l2_field/bypass.py'
        _require(name in identity['sha256'],'adaptive road map/wrapper source is not pinned')
        if name not in source_cache:
            path=folder/name
            _require(path.is_file() and _digest(path)==identity['sha256'][name],
                     'adaptive road map/wrapper source changed')
            source=path.read_text()
            source_cache[name]=(_definition_sha256(source,('install','check_road')),
                                _definition_sha256(source,('LaneFootprintMap',)))
        _require(source_cache[name][1]==LANE_FOOTPRINT_MAP_SHA256
                 and (not wrapped or source_cache[name][0]==ADAPTIVE_ROAD_WRAPPER_SHA256),
                 'adaptive road wrapper or permission-preserving map class differs from the known source')
    return dict(contract=required,kind=kind,source_identity_rebuilt=True,
                guard_map_is_validator_map=adapter['guard_map_is_validator_map'],
                context_restored=adapter['context_restored'],
                runtime_shared_context_declaration_checked=True,independent_map_query=False)


def _reconcile_native_road(road,original,rebuilt,adapter):
    """Keep a raw failure distinct from either narrowly verified mechanism.

    The pinned resolver changes only null waypoint lookups. Thus its first
    raw failure must be one of the mother's two surface-lookup failures,
    never a direction, explicit boundary, permission or unavailable-map gate.
    The derived mother's complete successful sample count is rebuilt too.
    """
    if not road['ok'] or original['ok']:return 'native_result_unchanged'
    if rebuilt['accepted_overrides']>0:return 'sampled_junction_exception'
    allowed=(isinstance(adapter,dict)
        and adapter.get('contract')==NATIVE_ADAPTER_CONTRACT
        and adapter.get('kind')=='progressive_lane_footprint'
        and adapter.get('source_identity_rebuilt') is True
        and adapter.get('guard_map_is_validator_map') is True
        and adapter.get('context_restored') is True
        and rebuilt.get('available') is True
        and original.get('ok') is False and road.get('ok') is True
        and original.get('reason') in ('outside_driving_lane','body_leaves_driving_surface')
        and type(original.get('sample')) is int
        and 0<=original['sample']<rebuilt['path_samples']
        and 'boundary' not in original
        and road.get('reason')=='sampled_driving_and_boundaries'
        and type(road.get('samples')) is int and road['samples']==rebuilt['path_samples']
        and road['samples']>0)
    _require(allowed,'a native road rejection became a pass without a checked junction exception or pinned null-lookup resolution')
    return 'pinned_progressive_null_lookup_resolution'


def _surface_pose_plan(model,maximum):
    """Independently assemble the declared contact-geometry sampling plan."""
    poses=[];sources=[];indices={}
    def add(point,angle,source):
        key=(float(point[0]),float(point[1]),float(angle))
        if key not in indices:
            indices[key]=len(poses);poses.append(key);sources.append([source])
        elif source not in sources[indices[key]]:sources[indices[key]].append(source)
    add([0.,0.],0.,'actual_origin_yaw_zero')
    geometry=model['geometry'];arc=model['arc']
    if len(geometry)>1:
        for index,angle in enumerate(model['geometric_angles']):
            low=float(arc[index]);high=min(maximum,float(arc[index+1]))
            if low>maximum:break
            count=max(1,int(math.ceil(max(0.,high-low)/.1)))
            for station in np.linspace(low,high,count+1):
                add([np.interp(station,arc,geometry[:,axis]) for axis in (0,1)],angle,
                    'geometry_segment_'+str(index))
    for role,nodes,angles in zip(('nominal','slow','fast'),model['nodes'],model['angles']):
        for instant in np.linspace(0.,2.,41):
            add([np.interp(instant,model['knots'],nodes[:,axis]) for axis in (0,1)],
                np.interp(instant,model['knots'],angles),role+'_contact_clock')
    return np.asarray(poses,dtype=float),sources


def _surface_grid(center,heading,extent):
    length,width=extent
    nx=max(1,int(math.ceil(2.*length/.1)))+1;ny=max(1,int(math.ceil(2.*width/.1)))+1
    right=np.array([-heading[1],heading[0]])
    corners=np.asarray([center+a*length*heading+b*width*right
                        for a,b in ((-1,-1),(-1,1),(1,-1),(1,1))])
    low=np.ceil(corners.min(axis=0)/.1).astype(np.int64)
    high=np.floor(corners.max(axis=0)/.1).astype(np.int64)
    xs=np.arange(low[0],high[0]+1,dtype=np.int64)*.1
    ys=np.arange(low[1],high[1]+1,dtype=np.int64)*.1
    grid=np.column_stack((np.repeat(xs,len(ys)),np.tile(ys,len(xs))))
    relative=grid-center
    grid=grid[(np.abs(relative.dot(heading))<=length)&(np.abs(relative.dot(right))<=width)]
    boundary=[];seen=set()
    def add(point):
        key=tuple(point)
        if key not in seen:seen.add(key);boundary.append(point)
    for point in corners:add(point)
    add(center)
    for along in np.linspace(-length,length,nx):
        for side in (-width,width):add(center+along*heading+side*right)
    for across in np.linspace(-width,width,ny):
        for end in (-length,length):add(center+end*heading+across*right)
    interior=[point for point in grid if tuple(point) not in seen]
    queries=np.asarray(boundary+interior,dtype=float).reshape(-1,2)
    return grid,queries,dict(grid_shape=[len(xs),len(ys)],
        world_index_range=[int(low[0]),int(high[0]),int(low[1]),int(high[1])],
        boundary_query_points=len(boundary))


class _AuditOpenDrive:
    """Independent XML geometry reader; never imports the policy corridor.

    OpenDRIVE uses a right-handed map frame, so CARLA world y is negated.
    Each matching geometry is retained: overlap/junction authorization is a
    union, and no nearest-road choice can silently change the fixed anchors.
    """
    def __init__(self,text):
        self.roads={}
        for element in ET.fromstring(text).findall('road'):
            key=int(element.get('id'))
            _require(key not in self.roads,'duplicate OpenDRIVE road identity')
            sections=element.findall('./lanes/laneSection')
            self.roads[key]=dict(element=element,length=float(element.get('length')),
                sections=sections,geometries=element.findall('./planView/geometry'))
            _require(sections and self.roads[key]['geometries'],'incomplete OpenDRIVE road')
            for geometry in self.roads[key]['geometries']:
                _require(len(geometry)==1 and geometry[0].tag in ('line','arc'),
                         'unsupported public OpenDRIVE geometry; fail closed')
                if geometry[0].tag=='arc':
                    _require(abs(float(geometry[0].get('curvature')))*float(geometry.get('length'))<math.pi,
                             'ambiguous multi-turn public arc is outside the independent inverse scope')

    @staticmethod
    def polynomial(elements,station,offset_key):
        active=[element for element in elements if float(element.get(offset_key))<=station+1e-10]
        if not active:return 0.
        record=max(active,key=lambda element:float(element.get(offset_key)))
        distance=station-float(record.get(offset_key))
        return sum(float(record.get(key,'0'))*distance**power for power,key in enumerate(('a','b','c','d')))

    def projections(self,xy,road_ids=None):
        x,y=float(xy[0]),-float(xy[1]);answer=[]
        for rid in self.roads if road_ids is None else road_ids:
            road=self.roads[rid]
            for geometry in road['geometries']:
                start=float(geometry.get('s'));length=float(geometry.get('length'))
                gx=float(geometry.get('x'));gy=float(geometry.get('y'));heading=float(geometry.get('hdg'))
                dx=x-gx;dy=y-gy
                if geometry[0].tag=='line' or abs(float(geometry[0].get('curvature','0')))<1e-14:
                    distance=dx*math.cos(heading)+dy*math.sin(heading)
                    lateral=-dx*math.sin(heading)+dy*math.cos(heading)
                else:
                    curve=float(geometry[0].get('curvature'))
                    rx=x-(gx-math.sin(heading)/curve);ry=y-(gy+math.cos(heading)/curve)
                    angle=(math.atan2(curve*rx,-curve*ry)-heading+math.pi)%(2.*math.pi)-math.pi
                    distance=angle/curve
                    lateral=1./curve-math.copysign(math.hypot(rx,ry),curve)
                    heading+=curve*distance
                if not -1e-8<=distance<=length+1e-8:continue
                station=start+min(length,max(0.,distance))
                sections=road['sections'];section_index=max(index for index,value in enumerate(sections)
                    if float(value.get('s'))<=station+1e-8)
                section=sections[section_index];relative=station-float(section.get('s'))
                offset=self.polynomial(road['element'].findall('./lanes/laneOffset'),station,'s')
                elevation=self.polynomial(road['element'].findall('./elevationProfile/elevation'),station,'s')
                lanes={int(lane.get('id')):lane for side in ('left','right') for lane in section.findall('./'+side+'/lane')}
                for sign in (-1,1):
                    edge=offset
                    for lane_id in sorted((key for key in lanes if key*sign>0),key=abs):
                        lane=lanes[lane_id];width=self.polynomial(lane.findall('width'),relative,'sOffset')
                        _require(math.isfinite(width) and width>=0.,'invalid OpenDRIVE lane width')
                        outer=edge+sign*width;low=min(edge,outer);high=max(edge,outer)
                        if lane.get('type')=='driving' and low-1e-8<=lateral<=high+1e-8:
                            answer.append(dict(key=(rid,section_index,lane_id),s=station,section_s=relative,
                                t=lateral,z=elevation,heading=heading+(math.pi if lane_id>0 else 0.),
                                bounds=(low,high),lane=lane,section=section))
                        edge=outer
        return answer


class _AuditRouteCorridor:
    """Fixed public-route anchors and exactly one permitted lateral edge."""
    def __init__(self,route_document,opendrive_text):
        self.map=_AuditOpenDrive(opendrive_text)
        values=route_document['route']
        self.route=np.asarray([[p['x'],p['y'],p.get('z',0.)] for p in values]
            if values and isinstance(values[0],dict) else values,dtype=float)
        _require(self.route.ndim==2 and self.route.shape[1]==3 and len(self.route)>=2
                 and np.isfinite(self.route).all(),'invalid fixed public corridor route')
        self.route=self.route[np.r_[True,np.linalg.norm(np.diff(self.route[:,:2],axis=0),axis=1)>1e-6]]
        _require(len(self.route)>=2,'fixed public corridor route has no tangent')
        self.anchors=set();self.adjacent=set();self.anchor_receipts=[];self.anchor_details=[];self.anchor_projections=[]
        for index,point in enumerate(self.route):
            tangent=self.route[min(index+1,len(self.route)-1),:2]-self.route[max(0,index-1),:2]
            norm=float(np.linalg.norm(tangent));_require(norm>1e-9,'fixed public route tangent is degenerate')
            tangent/=norm
            compatible=[]
            for projection in sorted(self.map.projections(point[:2]),key=lambda value:value['key']):
                heading=projection['heading'];forward=np.array([math.cos(heading),-math.sin(heading)])
                dot=float(tangent.dot(forward));height=abs(projection['z']-point[2])
                if height>.5 or dot<.5:continue
                key=projection['key'];self.anchors.add(key);compatible.append(key)
                self.anchor_details.append(dict(route_index=index,road_id=key[0],section_index=key[1],lane_id=key[2],
                    s_m=projection['s'],t_m=projection['t'],heading_dot=dot,z_error_m=height,source='published_route'))
                self.anchor_projections.append(projection)
                for other in (key[2]-1,key[2]+1):
                    if self.legal_neighbour(projection,other):self.adjacent.add((key[0],key[1],other))
            self.anchor_receipts.append(sorted(set(compatible)))
        _require(self.anchors,'fixed public route has no compatible Driving anchors')
        self.allowed=self.anchors|self.adjacent
        self.road_ids=sorted({key[0] for key in self.allowed})
        self.cache={}

    @staticmethod
    def neighbour_evidence(projection,target):
        source=projection['key'][2]
        if source*target<=0 or abs(source-target)!=1:return None
        lanes={int(lane.get('id')):lane for side in ('left','right')
               for lane in projection['section'].findall('./'+side+'/lane')}
        if target not in lanes:return None
        boundary=min((source,target),key=abs)
        records=[mark for mark in lanes[boundary].findall('roadMark')
                 if float(mark.get('sOffset'))<=projection['section_s']+1e-10]
        kind=change=''
        if records:
            marking=max(records,key=lambda mark:float(mark.get('sOffset')))
            kind=marking.get('type','').lower();change=marking.get('laneChange','').lower()
        if lanes[target].get('type')!='driving':reason='adjacent_lane_not_driving'
        elif not records or ('solid' in kind and 'broken' not in kind):reason='boundary_unmarked_or_solid'
        else:
            permitted=(change=='both' if change in ('both','increase','decrease','none')
                       else 'broken' in kind and 'solid' not in kind)
            reason='permitted' if permitted else 'shared_boundary_permission_missing'
        return dict(road_id=projection['key'][0],section_index=projection['key'][1],from_lane_id=source,
            to_lane_id=target,shared_boundary_lane_id=boundary,mark_type=kind,lane_change=change,
            allowed=reason=='permitted',reason=reason)

    def legal_neighbour(self,projection,target):
        evidence=self.neighbour_evidence(projection,target)
        return bool(evidence and evidence['allowed'])

    def lookup(self,point,z):
        key=(float(point[0]),float(point[1]),float(z))
        if key not in self.cache:
            self.cache[key]=any(projection['key'] in self.allowed and abs(projection['z']-z)<=.5
                for projection in self.map.projections(point,self.road_ids))
        return self.cache[key]

    def covered(self,points,z):
        """Batch independent analytic inclusion; preserve every exact point."""
        points=np.asarray(points,dtype=float);answer=np.zeros(len(points),dtype=bool)
        x=points[:,0];y=-points[:,1]
        def polynomial(elements,station,key):
            result=np.zeros(len(station),dtype=float)
            for element in elements:
                offset=float(element.get(key));active=station>=offset-1e-10;distance=station-offset
                value=sum(float(element.get(name,'0'))*distance**power for power,name in enumerate(('a','b','c','d')))
                result[active]=value[active]
            return result
        for rid in self.road_ids:
            road=self.map.roads[rid]
            for geometry in road['geometries']:
                start=float(geometry.get('s'));length=float(geometry.get('length'))
                gx=float(geometry.get('x'));gy=float(geometry.get('y'));heading=float(geometry.get('hdg'))
                dx=x-gx;dy=y-gy;curve=float(geometry[0].get('curvature','0'))
                if geometry[0].tag=='line' or abs(curve)<1e-14:
                    distance=dx*math.cos(heading)+dy*math.sin(heading)
                    lateral=-dx*math.sin(heading)+dy*math.cos(heading)
                else:
                    rx=x-(gx-math.sin(heading)/curve);ry=y-(gy+math.cos(heading)/curve)
                    angle=(np.arctan2(curve*rx,-curve*ry)-heading+math.pi)%(2.*math.pi)-math.pi
                    distance=angle/curve;lateral=1./curve-math.copysign(1.,curve)*np.hypot(rx,ry)
                active=(distance>=-1e-8)&(distance<=length+1e-8)&~answer
                if not np.any(active):continue
                station=start+np.clip(distance,0.,length)
                elevation=polynomial(road['element'].findall('./elevationProfile/elevation'),station,'s')
                active&=np.abs(elevation-z)<=.5
                offset=polynomial(road['element'].findall('./lanes/laneOffset'),station,'s')
                for index,section in enumerate(road['sections']):
                    section_start=float(section.get('s'))
                    section_active=active&(station>=section_start-1e-8)
                    if index+1<len(road['sections']):
                        section_active&=station<float(road['sections'][index+1].get('s'))-1e-8
                    if not np.any(section_active):continue
                    for side,sign in (('left',1),('right',-1)):
                        edge=offset.copy()
                        for lane in sorted(section.findall('./'+side+'/lane'),key=lambda v:abs(int(v.get('id')))):
                            identifier=int(lane.get('id'))
                            width=polynomial(lane.findall('width'),station-section_start,'sOffset');outer=edge+sign*width
                            if (rid,index,identifier) in self.allowed:
                                answer|=section_active&(lateral>=np.minimum(edge,outer)-1e-8)&(lateral<=np.maximum(edge,outer)+1e-8)
                            edge=outer
        return answer


def _corridor_physical_queries(row,record,pose,contact_model):
    """Independently reproduce complete two-second physical body samples."""
    extent=np.asarray(row['physical_ego_extent'],dtype=float)
    model=contact_model(_candidate(record),_number(row['dt']),extent)
    _,horizon=_rebuild_road_horizon(record,_number(row['dt']))
    poses,sources=_surface_pose_plan(model,float(horizon['maximum_progress_m']))
    import carla
    rotation=carla.Rotation(yaw=_number(pose['yaw']),pitch=_number(pose.get('pitch',0.)),
                            roll=_number(pose.get('roll',0.)))
    right=rotation.get_right_vector();forward=rotation.get_forward_vector()
    basis=np.array([[right.x,right.y],[forward.x,forward.y]],dtype=float)
    for index,local in enumerate(poses):
        center=_road_world(local[None,:2],pose)[0][0].astype(float)
        heading=np.array([math.sin(local[2]),math.cos(local[2])]).dot(basis)
        heading/=np.linalg.norm(heading)
        grid,queries,metadata=_surface_grid(center,heading,extent)
        yield queries,dict(index=index,local_pose=local.tolist(),sources=sources[index],
            world_center=center.tolist(),world_heading=heading.tolist(),
            grid_points=len(grid),grid_sha256=_road_array_hash(grid),query_points=len(queries),
            query_points_sha256=_road_array_hash(queries),**metadata)


def _corridor_prefix_queries(row,prefix):
    """Independently reproduce all 41 exact physical bank-plus-B hull grids."""
    model=prefix['model'];own=prefix['own_state'];extent=np.asarray(row['physical_ego_extent'],dtype=float)
    basis=np.asarray(own['planar_basis_world_xy']);position=np.array([own['actor_transform']['x'],own['actor_transform']['y']])
    for index,instant in enumerate(np.arange(41)*.005):
        local=_prefix_local_hull(model,extent,float(instant));world=_prefix_convex_hull(local.dot(basis)+position)
        poses=np.array([branch['local_poses'][index] for branch in model['branches']],dtype=float)
        forward=np.column_stack((np.sin(poses[:,2]),np.cos(poses[:,2])))
        right=np.column_stack((forward[:,1],-forward[:,0]))
        corners=np.array([p[:2]+a*extent[0]*f+b*extent[1]*r for p,f,r in zip(poses,forward,right)
            for a,b in ((-1,-1),(-1,1),(1,-1),(1,1))])
        exact=np.vstack((corners,poses[:,:2])).dot(basis)+position
        grid,queries,metadata=_prefix_hull_grid(world,exact)
        yield queries,dict(index=index,time_s=float(instant),grid_points=len(grid),grid_sha256=_road_array_hash(grid),
            exact_points_sha256=_road_array_hash(exact),query_points=len(queries),query_points_sha256=_road_array_hash(queries),**metadata)


def _corridor_coverage(generator,corridor,z):
    """Check deterministic body/query order and retain its first false point.

    These are analytic offline evaluations, not CARLA map-query counters.
    Planned grid/query counts include the failed materialized body, while
    checked query counts stop at its first failure.
    """
    bodies=[];failure=None;planned_grid=planned_queries=checked_queries=0
    for queries,metadata in generator:
        inside=corridor.covered(queries,z);bad=np.flatnonzero(~inside)
        count=int(bad[0])+1 if len(bad) else len(queries)
        planned_grid+=metadata['grid_points'];planned_queries+=len(queries);checked_queries+=count
        body=dict(metadata,ok=not len(bad),query_requests=count,inside_queries=count-int(bool(len(bad))))
        if len(bad):
            failure=dict(pose_index=metadata['index'],query_index=count-1,world_xy=queries[count-1].tolist())
            lane_keys=[list(p['key']) for p in corridor.map.projections(queries[count-1],corridor.road_ids)
                       if abs(p['z']-z)<=.5]
            failure['membership']=dict(inside=False,world_z=z,driving_lane_keys_on_route_roads=lane_keys)
            if 'time_s' in metadata:failure['time_s']=metadata['time_s']
        body['failure']=failure
        bodies.append(body)
        if failure is not None:break
    return dict(ok=failure is None and bool(bodies),poses_checked=len(bodies),query_requests=checked_queries,
        materialized_grid_points=planned_grid,materialized_query_points=planned_queries,
        inside_queries=checked_queries-int(failure is not None),failure=failure,body_checks=bodies)


def _corridor_topology(proof,corridor):
    """Independently reconstruct lane keys; producer hash binds its floats."""
    _require(isinstance(proof,dict) and set(proof)=={'route_points','terminal_points','minimum_direction_dot',
        'maximum_height_error_m','numeric_tolerance_m','lateral_hops_max','anchors','lateral_edges','allowed_intervals'},
        'corridor topology schema differs')
    _require(_proof_equal(proof,dict(route_points=len(corridor.route),terminal_points=0,minimum_direction_dot=.5,
        maximum_height_error_m=.5,numeric_tolerance_m=1e-8,lateral_hops_max=1)),
        'fixed route-corridor horizon, height, direction or one-hop budget differs')
    _require(all(type(proof[key]) is int for key in ('route_points','terminal_points','lateral_hops_max')),
             'corridor topology count or hop limit is not an integer')
    anchors=proof['anchors'];_require(isinstance(anchors,list) and len(anchors)==len(corridor.anchor_details),
        'fixed route-corridor anchor count differs')
    for actual,expected in zip(anchors,corridor.anchor_details):
        _require(isinstance(actual,dict) and set(actual)==set(expected),'corridor anchor schema differs')
        for key,value in expected.items():
            if key in ('s_m','t_m','heading_dot','z_error_m'):
                _require(abs(_number(actual[key])-value)<=1e-8,'independent corridor anchor geometry differs: '+key)
            else:_require(type(actual[key]) is type(value) and actual[key]==value,'corridor fixed anchor identity differs: '+key)
    intervals={};expected_edges={}
    for index,projection in enumerate(corridor.anchor_projections):
        rid,section,lane=projection['key']
        for other in (lane-1,lane+1):
            evidence=corridor.neighbour_evidence(projection,other)
            if evidence is not None:expected_edges[index,other]=dict(evidence,anchor_index=index)
        for target,hops in [(lane,0)]+[(other,1) for other in (lane-1,lane+1) if corridor.legal_neighbour(projection,other)]:
            key=(rid,section,target);road=corridor.map.roads[rid]
            high=float(road['sections'][section+1].get('s')) if section+1<len(road['sections']) else road['length']
            item=intervals.setdefault(key,dict(road_id=rid,section_index=section,lane_id=target,
                s_low_m=float(road['sections'][section].get('s')),s_high_m=high,minimum_lateral_hops=hops,
                anchor_lane_ids=set(),source_anchor_indices=set()))
            item['minimum_lateral_hops']=min(item['minimum_lateral_hops'],hops)
            item['anchor_lane_ids'].add(lane);item['source_anchor_indices'].add(index)
    expected_intervals=[]
    for key in sorted(intervals):
        item=intervals[key]
        expected_intervals.append(dict(item,anchor_lane_ids=sorted(item['anchor_lane_ids']),
            source_anchor_indices=sorted(item['source_anchor_indices'])))
    _require(_proof_equal(proof['allowed_intervals'],expected_intervals),
             'corridor interval union, fixed source anchors or lateral-hop count differs')
    for item,expected in zip(proof['allowed_intervals'],expected_intervals):
        _require(isinstance(item,dict) and set(item)==set(expected)
                 and all(type(item[key]) is int for key in ('road_id','section_index','lane_id','minimum_lateral_hops'))
                 and all(isinstance(item[key],list) and all(type(value) is int for value in item[key])
                         for key in ('anchor_lane_ids','source_anchor_indices'))
                 and all(abs(_number(item[key])-expected[key])<=1e-8 for key in ('s_low_m','s_high_m')),
                 'corridor interval identities or exact section support differ')
    seen=set();edges=proof['lateral_edges'];_require(isinstance(edges,list),'invalid corridor edge list')
    for edge in edges:
        _require(isinstance(edge,dict) and type(edge.get('anchor_index')) is int
                 and 0<=edge['anchor_index']<len(anchors) and type(edge.get('to_lane_id')) is int,
                 'invalid fixed-anchor lateral edge')
        edge_key=(edge['anchor_index'],edge['to_lane_id'])
        _require(edge_key in expected_edges and edge_key not in seen,
                 'lateral edge is duplicated or does not exist at its fixed anchor')
        seen.add(edge_key)
        expected=expected_edges[edge_key]
        _require(set(edge)==set(expected) and all(type(edge[k]) is type(v) and edge[k]==v
                 for k,v in expected.items()),'lateral edge marking, permission or reason differs from fixed-anchor XML')
    _require(set(expected_edges)==seen,'corridor omitted a fixed one-hop boundary decision')
    return dict(anchors=len(anchors),lateral_edges=len(edges),allowed_intervals=len(expected_intervals),
        anchor_lane_keys=[list(key) for key in sorted(corridor.anchors)],allowed_lane_keys=[list(key) for key in sorted(corridor.allowed)])


def _rebuild_corridor_sampler(proof,rebuilt,planned,input_expected):
    _require(isinstance(proof,dict) and set(proof)=={'ok','reason','poses_planned','poses_checked','query_requests',
        'query_cache_hits','inside_queries','body_checks','failure','input'} and type(proof.get('ok')) is bool,
        'missing complete corridor body sampler')
    expected_reason='all_sampled_queries_inside' if rebuilt['ok'] else 'outside_fixed_route_corridor'
    _require(proof.get('reason')==expected_reason and _proof_equal(proof['input'],input_expected)
             and set(proof['input'])==set(input_expected),'corridor sampler source geometry or diagnostic reason differs')
    _require(_same(proof['input']['extent'],input_expected['extent'],0.),'corridor sampler changed its exact physical extent')
    for key,value in dict(poses_planned=planned,poses_checked=rebuilt['poses_checked'],query_requests=rebuilt['query_requests'],
                          inside_queries=rebuilt['inside_queries']).items():
        _require(type(proof.get(key)) is int and proof[key]==value,'independent corridor sample count differs: '+key)
    _require(proof['ok'] is rebuilt['ok'] and isinstance(proof['body_checks'],list)
             and len(proof['body_checks'])==rebuilt['poses_checked'],'corridor result conceals a false or unchecked body')
    hits=0
    for recorded,expected in zip(proof['body_checks'],rebuilt['body_checks']):
        _require(isinstance(recorded,dict) and set(recorded)=={'index','source_queries_sha256','query_points','query_requests',
            'query_cache_hits','inside_queries','ok','failure'},'corridor body schema differs')
        for key,value in dict(index=expected['index'],query_points=expected['query_points'],query_requests=expected['query_requests'],
                              inside_queries=expected['inside_queries']).items():
            _require(type(recorded.get(key)) is int and recorded[key]==value,'corridor first-failure body count differs: '+key)
        _require(recorded['source_queries_sha256']==expected['query_points_sha256'] and recorded['ok'] is expected['ok']
                 and type(recorded['query_cache_hits']) is int and 0<=recorded['query_cache_hits']<=recorded['query_requests'],
                 'corridor exact query-array identity, result or cache arithmetic differs')
        hits+=recorded['query_cache_hits']
        failure=expected['failure']
        if failure is None:_require(recorded['failure'] is None,'successful corridor body invents a failure')
        else:
            observed=recorded['failure']
            _require(isinstance(observed,dict) and set(observed)=={'query_index','world_xy','membership'}
                     and type(observed['query_index']) is int and observed['query_index']==failure['query_index']
                     and _same(observed['world_xy'],failure['world_xy'],0.)
                     and observed['membership']==failure['membership'],
                     'corridor first false query or membership diagnostic differs')
    _require(type(proof.get('query_cache_hits')) is int and proof['query_cache_hits']==hits,
             'corridor cache-hit total differs from complete body records')
    if rebuilt['failure'] is None:_require(proof['failure'] is None,'successful corridor sampler invents a failure')
    else:
        final=dict(proof['body_checks'][-1]['failure'],pose_index=rebuilt['failure']['pose_index'])
        _require(_proof_equal(proof['failure'],final) and set(proof['failure'])==set(final),
                 'corridor final first-failure record differs from its ordered last body')
    return dict(ok=rebuilt['ok'],poses_planned=planned,poses_checked=rebuilt['poses_checked'],query_requests=rebuilt['query_requests'],
        query_cache_hits=hits,inside_queries=rebuilt['inside_queries'],materialized_grid_points=rebuilt['materialized_grid_points'],
        materialized_query_points=rebuilt['materialized_query_points'],failure=rebuilt['failure'])


def _rebuild_surface_component(row,record,pose,contact_model,proof,extent_role=None):
    """Rebuild every sampled body/query location and validate runtime counts.

    Map Driving/elevation observations remain runtime data from the pinned
    resolver. This performs neither a map query nor a continuous containment
    proof; a prior tracking-hull pass is not used in place of this check.
    """
    legacy=extent_role is None
    contract=DRIVING_SURFACE_CONTRACT_V1 if legacy else DRIVING_SURFACE_BODY_CONTRACT
    _require(isinstance(proof,dict) and type(proof.get('ok')) is bool
             and proof.get('contract')==contract,
             'missing or invalid sampled Driving surface contract')
    fixed=dict(contract=contract,horizon_s=2.,dt=_number(row['dt']),
        grid_spacing_m=.1,pose_spacing_m=.1,profile_spacing_s=.05,maximum_road_z_error_m=.5,
        grid_layout='fixed_world_xy_lattice_plus_exact_body_boundary_v1',world_grid_origin_xy=[0.,0.],
        inside_rule='abs((point-center).heading)<=half_length and abs((point-center).right)<=half_width; no tolerance',
        heading_source='contact_model_geometry_and_profile_angles',
        scope=('discrete complete-prefix poses and whole effective-body grids; not continuous polygon containment' if legacy else
               'discrete complete-prefix poses and whole checked-body grids; not continuous polygon containment'))
    if not legacy:
        _require(extent_role in ('physical','tracking_effective'),'unknown Driving body extent role')
        fixed['extent_role']=extent_role
    _require(_proof_equal(proof,fixed),'Driving surface clock, sampling, elevation or scope changed')
    if proof.get('reason')=='driving_surface_unavailable':
        _require(proof['ok'] is False and isinstance(proof.get('detail'),str),
                 'unavailable Driving diagnostic was relabelled as success')
        return dict(available=False,surface_ok=False,independent_map_query=False,
                    scope='runtime_unavailable_diagnostic_not_a_surface_proof')
    extent=np.asarray(row['physical_ego_extent'] if extent_role=='physical' else row['ego_extent'],dtype=float)
    model=contact_model(_candidate(record),_number(row['dt']),extent)
    prefix,horizon=_rebuild_road_horizon(record,_number(row['dt']))
    maximum=float(horizon['maximum_progress_m'])
    _require(abs(max(float(np.max(p)) for p in model['progress'])-maximum)<=1e-8,
             'Driving surface support differs from the collision execution horizon')
    poses,sources=_surface_pose_plan(model,maximum)
    import carla
    rotation=carla.Rotation(yaw=_number(pose['yaw']),pitch=_number(pose.get('pitch',0.)),
                            roll=_number(pose.get('roll',0.)))
    right=rotation.get_right_vector();forward=rotation.get_forward_vector()
    basis=np.array([[right.x,right.y],[forward.x,forward.y]],dtype=float)
    own=[_number(pose['x']),_number(pose['y']),_number(pose.get('z',0.)),
         float(right.x),float(right.y),float(forward.x),float(forward.y)]
    bodies=proof['body_checks']
    _require(isinstance(bodies,list) and 0<len(bodies)<=len(poses)
             and type(proof.get('poses_checked')) is int and proof['poses_checked']==len(bodies),
             'Driving surface body plan is incomplete or its check counter differs')
    plans=[]
    materialized=poses if legacy or proof['ok'] else poses[:len(bodies)]
    for local in materialized:
        center=_road_world(local[None,:2],pose)[0][0].astype(float)
        heading=np.array([math.sin(local[2]),math.cos(local[2])]).dot(basis)
        norm=float(np.linalg.norm(heading));_require(norm>=.9,'Driving surface heading transform is degenerate')
        heading/=norm;grid,queries,metadata=_surface_grid(center,heading,extent)
        plans.append((center,heading,grid,queries,metadata))
    expected=dict(input_sha256=horizon['input_sha256'],
        geometry=model['geometry'].tolist(),geometry_sha256=_road_array_hash(model['geometry']),
        road_prefix=prefix.tolist(),road_prefix_sha256=_road_array_hash(prefix),maximum_progress_m=maximum,
        profile_progress_m=horizon['profile_progress_m'],local_poses=poses.tolist(),
        local_poses_sha256=_road_array_hash(poses),pose_sources=sources,own_pose_basis=own,
        timestamp=_number(row['now']),poses_planned=len(poses),
        planned_grid_points=sum(len(p[2]) for p in plans) if legacy or proof['ok'] else None,
        planned_query_points=sum(len(p[3]) for p in plans) if legacy or proof['ok'] else None,
        resolver=dict(kind='pinned_legal_neighbour_LaneFootprintMap',class_source_sha256=LANE_FOOTPRINT_MAP_SHA256,
            runtime_code_identity_checked=True,context_unchanged=True,one_resolver_layer=True))
    expected['effective_extent' if legacy else 'checked_extent']=extent.tolist()
    if not legacy:
        expected.update(planned_grid_materialized=proof['ok'],
            materialized_grid_points=sum(len(p[2]) for p in plans),materialized_query_points=sum(len(p[3]) for p in plans))
    _require(_proof_equal(proof,expected),
             'Driving surface input geometry, complete prefix, contact headings, full extent or shared map/clock differs')
    _require(_same(proof['effective_extent' if legacy else 'checked_extent'],extent,0.),
             'Driving component changed its exact physical or tracking extent role')
    _require(set(proof['resolver'])==set(expected['resolver']),
             'Driving surface resolver has an unknown identity/context declaration')
    totals={name:0 for name in ('query_requests','query_cache_hits','resolver_calls','actual_raw_map_queries')}
    body_hits=0;failure=None
    for index,body in enumerate(bodies):
        local=poses[index];center,heading,grid,queries,metadata=plans[index]
        _require(_proof_equal(body,dict(index=index,local_pose=local.tolist(),sources=sources[index],
            world_center=center.tolist(),world_heading=heading.tolist(),**metadata,
            grid_points=len(grid),grid_sha256=_road_array_hash(grid),query_points=len(queries),
            query_points_sha256=_road_array_hash(queries))),
            'Driving surface body, edge/interior query ordering or geometry hash differs')
        _require(type(body.get('ok')) is bool and type(body.get('body_cache_hit')) is bool,
                 'Driving body result or cache marker is not Boolean')
        for name in totals:
            _require(type(body.get(name)) is int and body[name]>=0,'invalid Driving surface query counter: '+name)
            totals[name]+=body[name]
        requests=body['query_requests'];hits=body['query_cache_hits'];calls=body['resolver_calls'];raw=body['actual_raw_map_queries']
        _require(0<requests<=len(queries) and 0<=hits<=requests and calls==requests-hits
                 and calls<=raw<=2*calls,'Driving surface cache/query accounting omits actual observations')
        if body['body_cache_hit']:
            body_hits+=1
            _require(hits==requests and calls==raw==0,'reused Driving body claims new map queries')
        driving=body['driving_queries'];height=_number(body['maximum_z_error_m'])
        _require(type(driving) is int and 0<=driving<=requests and height>=0.,
                 'invalid Driving/elevation observation counters')
        if body['ok']:
            _require(body.get('failure') is None and requests==len(queries) and driving==requests and height<=.5,
                     'successful Driving body omits a grid point or contains a failed surface/elevation query')
        else:
            _require(index==len(bodies)-1,'Driving body queries continued past the first failed pose')
            item=body['failure'];lookup=item['lookup']
            _require(type(item.get('query_index')) is int and item['query_index']==requests-1
                     and _same(item['world_xy'],queries[requests-1],0.)
                     and isinstance(lookup,dict) and type(lookup.get('driving')) is bool,
                     'Driving surface first failure is not its actual ordered query')
            waypoint=lookup.get('waypoint');z_error=lookup.get('z_error_m')
            if waypoint is None:
                _require(lookup['driving'] is False and z_error is None,'missing waypoint claims Driving/elevation support')
            else:
                _require(all(type(waypoint.get(k)) is int for k in ('road_id','section_id','lane_id'))
                         and (not lookup['driving'] or waypoint['lane_id']!=0) and isinstance(waypoint.get('lane_type'),str)
                         and type(waypoint.get('is_junction')) is bool
                         and abs(_number(z_error)-abs(_number(waypoint['z'])-own[2]))<1e-9
                         and height+1e-9>=_number(z_error),
                         'Driving failure has an invalid waypoint or elevation record')
            if item.get('reason')=='outside_driving_surface':
                _require(lookup['driving'] is False and driving==requests-1,
                         'outside-surface failure contradicts its Driving query count')
            else:
                _require(item.get('reason')=='wrong_driving_surface_elevation' and lookup['driving'] is True
                         and driving==requests and _number(z_error)>.5 and height>.5,
                         'unknown Driving failure or unverified height violation')
            failure=dict(pose_index=index,**item)
    _require(all(type(proof.get(name)) is int and proof[name]==value for name,value in totals.items())
             and type(proof.get('body_cache_hits')) is int and proof['body_cache_hits']==body_hits,
             'Driving surface totals differ from the complete per-body query records')
    _require(failure is not None or len(bodies)==len(poses),'Driving surface stopped querying without a recorded first failure')
    success=failure is None and len(bodies)==len(poses)
    _require(proof['ok'] is success and _proof_equal(proof.get('failure'),failure)
             and proof.get('reason')==(('all_sampled_effective_body_points_driving' if legacy else
                                       'all_sampled_checked_body_points_driving') if success else
                                      failure['reason'] if failure else None),
             'Driving surface final result hides a failed or unqueried pose')
    return dict(available=True,surface_ok=success,poses_planned=len(poses),poses_checked=len(bodies),
        planned_grid_points=proof['planned_grid_points'],planned_query_points=proof['planned_query_points'],maximum_progress_m=maximum,
        materialized_grid_points=sum(len(p[2]) for p in plans[:len(bodies)]),
        materialized_query_points=sum(len(p[3]) for p in plans[:len(bodies)]),planned_totals_materialized=legacy or success,
        body_cache_hits=body_hits,**totals,independent_map_query=False,
        scope='independently_rebuilt_discrete_contact_poses_and_effective_body_grid_geometry; runtime_map_observations')


def _rebuild_driving_surface(row,record,pose,contact_model):
    proof=record['driving_surface']
    _require(isinstance(proof,dict),'missing full-body Driving certificate')
    if proof.get('contract')==DRIVING_SURFACE_CONTRACT_V1:
        rebuilt=_rebuild_surface_component(row,record,pose,contact_model,proof)
        return dict(rebuilt,mode='legacy_tracking_effective_v1',physical_surface_ok=None,
                    tracking_effective_surface_ok=rebuilt['surface_ok'],recovery_mode=False)
    _require(proof.get('contract')==DRIVING_SURFACE_CONTRACT and type(proof.get('ok')) is bool,
             'unknown full-body Driving wrapper contract')
    if proof.get('reason')=='driving_surface_unavailable':
        _require(proof['ok'] is False and proof.get('mode')=='rejected' and isinstance(proof.get('detail'),str),
                 'unavailable physical-road wrapper was relabelled as success')
        return dict(available=False,surface_ok=False,mode='rejected',physical_surface_ok=False,
            tracking_effective_surface_ok=False,recovery_mode=False,independent_map_query=False,
            scope='runtime_unavailable_diagnostic_not_a_surface_proof')
    _require(set(proof)=={'contract','ok','reason','mode','physical','tracking_effective','recovery'}
             and isinstance(proof['physical'],dict) and isinstance(proof['tracking_effective'],dict),
             'actual Driving wrapper skipped either mandatory physical or tracking component')
    physical=np.asarray(row['physical_ego_extent'],dtype=float)
    effective=np.asarray(row['ego_extent'],dtype=float)
    _require(physical.shape==effective.shape==(2,) and np.isfinite(physical).all() and np.isfinite(effective).all()
             and min(physical)>0. and np.all(effective>=physical),
             'physical-road recovery shrinks its body or changes the collision tracking extent')
    p=_rebuild_surface_component(row,record,pose,contact_model,proof['physical'],'physical')
    e=_rebuild_surface_component(row,record,pose,contact_model,proof['tracking_effective'],'tracking_effective')
    recovery=dict(eligible=False,reason='not_initial_tracking_margin_failure',containment_numeric_tolerance_m=1e-10)
    if not p['surface_ok']:
        recovery['reason']='physical_body_not_certified'
    else:
        inflated=proof['tracking_effective'];failure=inflated.get('failure');bodies=inflated.get('body_checks',[])
        if (inflated.get('reason')=='outside_driving_surface' and isinstance(failure,dict)
                and failure.get('pose_index')==0 and bodies and bodies[0].get('local_pose')==[0.,0.,0.]
                and 'actual_origin_yaw_zero' in bodies[0].get('sources',[])):
            body=bodies[0];center=np.asarray(body['world_center']);heading=np.asarray(body['world_heading'])
            point=np.asarray(failure['world_xy']);right=np.array([-heading[1],heading[0]])
            coordinates=np.array([np.dot(point-center,heading),np.dot(point-center,right)])
            in_physical=bool(np.all(np.abs(coordinates)<=physical+1e-10))
            in_effective=bool(np.all(np.abs(coordinates)<=effective+1e-10))
            eligible=not in_physical and in_effective
            recovery.update(first_failure_pose_index=0,first_failure_query_index=failure['query_index'],
                point_world_xy=point.tolist(),point_origin_body_xy=coordinates.tolist(),
                physical_contains_failure_point=in_physical,tracking_effective_contains_failure_point=in_effective,
                eligible=bool(eligible),reason='initial_tracking_ring_only' if eligible else 'failure_not_in_tracking_ring')
    _require(isinstance(proof['recovery'],dict) and set(proof['recovery'])==set(recovery)
             and proof['recovery'].get('containment_numeric_tolerance_m')==1e-10
             and _proof_equal(proof['recovery'],recovery),
             'Driving recovery is not the actual origin-only failed tracking ring outside a certified physical body')
    success=bool(p['surface_ok'] and e['surface_ok'] or recovery['eligible'])
    mode=('effective_complete' if p['surface_ok'] and e['surface_ok'] else
          'initial_tracking_margin_recovery' if recovery['eligible'] else 'rejected')
    reason=('physical_and_tracking_effective_body_certified' if mode=='effective_complete' else
            'physical_complete_initial_tracking_ring_clip' if mode=='initial_tracking_margin_recovery' else
            'physical_body_rejected' if not p['surface_ok'] else 'tracking_effective_body_rejected')
    _require(proof['ok'] is success and proof.get('mode')==mode and proof.get('reason')==reason,
             'Driving wrapper waived physical coverage or a future/non-ring tracking failure')
    result=dict(available=p['available'] and e['available'],surface_ok=success,mode=mode,
        physical_surface_ok=p['surface_ok'],tracking_effective_surface_ok=e['surface_ok'],
        recovery_mode=mode=='initial_tracking_margin_recovery',physical=p,tracking_effective=e,
        independent_map_query=False,
        scope='physical full-prefix hard; tracking full-prefix hard unless current origin-only tracking ring is clipped; not continuous containment')
    for name in ('poses_planned','poses_checked','planned_grid_points','planned_query_points','materialized_grid_points',
                 'materialized_query_points','query_requests','query_cache_hits','resolver_calls','actual_raw_map_queries','body_cache_hits'):
        values=[component.get(name) for component in (p,e)]
        result[name]=(None if name in ('planned_grid_points','planned_query_points') and any(value is None for value in values)
                      else sum(value or 0 for value in values))
    result['known_planned_grid_points_total']=sum(component.get('planned_grid_points') or 0 for component in (p,e))
    result['known_planned_query_points_total']=sum(component.get('planned_query_points') or 0 for component in (p,e))
    result['unavailable_components']=sum(not component['available'] for component in (p,e))
    result['planned_totals_materialized']=bool(p.get('planned_totals_materialized') and e.get('planned_totals_materialized'))
    return result


def _recheck_rounded_junction_dot(map_loader,center,z,heading,junction,recorded):
    """Resolve a float32 unit-axis overshoot from the original local OpenDRIVE."""
    import carla
    _require(map_loader is not None and 1. < recorded <= 1.+float(np.finfo(np.float32).eps),
             'junction lane heading exceeds its physical range')
    road_map,map_hash=map_loader()
    location=carla.Location(x=float(center[0]),y=float(center[1]),z=_number(z))
    wp=road_map.get_waypoint(location,project_to_road=False)
    _require(wp is not None and wp.lane_type==carla.LaneType.Driving and wp.is_junction
             and wp.get_junction().id==junction,
             'rounded junction lane heading lacks same-junction Driving support')
    axis=wp.transform.get_forward_vector()
    raw=float(np.dot(heading,[axis.x,axis.y]))
    axis_norm=math.sqrt(axis.x**2+axis.y**2+axis.z**2)
    _require(raw==recorded and abs(axis_norm-1.)<=float(np.finfo(np.float32).eps)
             and .25<=raw/axis_norm<=1.+1e-9,
             'rounded junction lane heading differs from its original map axis')
    return dict(map_sha256=map_hash,center_lane=[wp.road_id,wp.section_id,wp.lane_id],
                forward_xyz=[axis.x,axis.y,axis.z],raw_dot=raw,normalized_dot=raw/axis_norm)


def _rebuild_junction_road(road,points,reference,pose,effective_extent,heading_map=None):
    """Rebuild sampled geometry and corridor conditions.

    Boundary and grid observations remain the recorded runtime measurements.
    A rounded forward-axis overflow additionally needs an exact local map witness.
    """
    _require(road.get('contract')=='junction_connector_road_samples_v1', 'wrong junction road contract')
    if 'junction_union' not in road:
        _require(road.get('ok') is False and road.get('reason')=='junction_road_validation_unavailable',
                 'successful junction road output lacks its complete model evidence')
        return dict(available=False,body_checks=0,accepted_overrides=0,accepted_grid_points=0,
                    independent_map_query=False)
    _require(road.get('input_points_sha256')==_road_array_hash(points),
             'junction road evidence was computed for a different hard validation path')
    proof=road['junction_union']
    native=(ROOT/'simulation/leaderboard/team_code/trustrisk/road_policy.py').read_text()
    function=native[native.index('def validate_road('):]
    _require(proof['native_source_sha256']==hashlib.sha256(function.encode()).hexdigest()
             and abs(_number(proof['grid_spacing_m'])-.1)<1e-12
             and abs(_number(proof['native_boundary_allowance_m'])-.05)<1e-12
             and abs(_number(proof['maximum_road_z_error_allowed_m'])-.5)<1e-12
             and proof['reference_sha256']==_road_array_hash(reference),
             'junction road model changed native source, sampling bounds or public reference')
    _require(road.get('original_native_metrics_unchanged') is True
             and road.get('native_diagnostic_must_be_recorded_separately') is True,
             'junction derivation hides its native diagnostic distinction')
    samples,headings=_road_samples(points,pose)
    world_reference,_=_road_world(reference,pose);world_reference=world_reference.astype(float)
    world_reference=world_reference[np.r_[True,np.linalg.norm(np.diff(world_reference,axis=0),axis=1)>1e-8]]
    _require(len(world_reference)>=2,'junction public route lacks spatial support')
    delta=np.diff(world_reference,axis=0);lengths=np.linalg.norm(delta,axis=1)
    arc=np.r_[0.,np.cumsum(lengths)]
    bodies=proof['body_checks'];overrides=proof['overrides'];denials=proof['denials']
    _require(isinstance(bodies,list) and isinstance(overrides,list) and isinstance(denials,list)
             and type(proof['accepted_boundary_overrides']) is int
             and proof['accepted_boundary_overrides']==len(overrides), 'invalid junction override counters')
    references={index:[] for index in range(len(bodies))}
    for accepted,attempts in ((True,overrides),(False,denials)):
        for attempt in attempts:
            _require(type(attempt['sample']) is int and 0<=attempt['sample']<len(samples)
                     and attempt['cause'] in ('centre_lane_transition','body_boundary')
                     and attempt['side'] in ('left','right'), 'junction attempt is not a native boundary check')
            if 'body_check_index' not in attempt:
                _require(not accepted,'junction override has no sampled body evidence')
                continue
            index=attempt['body_check_index']
            _require(type(index) is int and 0<=index<len(bodies)
                     and attempt['boundary_type']=='none'
                     and attempt['junction_id']==bodies[index]['junction_id']
                     and bodies[index]['accepted'] is accepted,
                     'junction override does not reference a complete matching body check')
            references[index].append(attempt['sample'])
    accepted_points=0;heading_rechecks=[]
    for index,body in enumerate(bodies):
        _require(type(body.get('accepted')) is bool and references[index], 'orphan or invalid junction body evidence')
        body_pose=body['body_pose'];center=np.asarray(body_pose['center'],dtype=float)
        heading=np.asarray(body_pose['heading'],dtype=float)
        _require(center.shape==heading.shape==(2,) and np.isfinite(center).all()
                 and np.isfinite(heading).all() and abs(float(np.linalg.norm(heading))-1.)<1e-9,
                 'invalid junction body centre or heading')
        for sample in references[index]:
            _require(_same(center,samples[sample],1e-10) and _same(heading,headings[sample],1e-10),
                     'junction body was tested at a different point or heading from the actual hard road path')
        route=body['public_route']
        relative=center-world_reference[:-1]
        u=np.sum(relative*delta,axis=1)/lengths**2
        projected=world_reference[:-1]+np.clip(u,0.,1.)[:,None]*delta
        segment=int(np.argmin(np.linalg.norm(projected-center,axis=1)))
        tangent=delta[segment]/lengths[segment];normal=np.array([-tangent[1],tangent[0]])
        station=float(arc[segment]+u[segment]*lengths[segment])
        lateral=abs(float(np.dot(center-world_reference[segment],normal)))
        heading_dot=float(np.dot(heading,tangent));half_width=_number(route['allowed_half_lane_width_m'])
        route_ok=(-1.<=station<=arc[-1]+1e-6 and lateral<=half_width and heading_dot>=.25)
        expected_route=dict(reference_sha256=_road_array_hash(reference),segment_index=segment,
            unclamped_u=float(u[segment]),projection_s_m=station,lateral_error_m=lateral,
            heading_dot_public=heading_dot,minimum_forward_dot=.25,start_back_allowance_m=1.,
            route_support_m=float(arc[-1]),ok=bool(route_ok))
        _require(half_width>0. and _proof_equal(route,expected_route),
                 'junction body public-route projection/corridor proof differs')
        _require(type(body['junction_id']) is int and body['junction_id']>=0
                 and isinstance(route['reference_lane'],list) and len(route['reference_lane'])==3
                 and all(type(k) is int for k in route['reference_lane']) and route['reference_lane'][2]!=0,
                 'junction body has no valid public corridor identity')
        if body['accepted']:
            lane_dot=_number(route['heading_dot_lane'])
            _require(route_ok and .25<=lane_dot,
                     'junction override has no valid same-direction public corridor support')
            if lane_dot>1.+1e-9:
                witness=_recheck_rounded_junction_dot(heading_map,center,pose['z'],heading,body['junction_id'],lane_dot)
                heading_rechecks.append(dict(body_check_index=index,**witness))
        if 'grid_points' not in body:
            _require(not body['accepted'],'accepted junction body has no complete grid')
            continue
        length=_number(body_pose['half_length_m']);width=_number(body_pose['half_width_m'])
        _require(length+1e-9>=effective_extent[0] and width+1e-9>=effective_extent[1],
                 'junction grid shrinks the declared tracking-expanded body')
        used=np.asarray(road['execution_extent_used'],dtype=float)
        _require(_same([length,width],[used[0],used[1]+.05],1e-10),
                 'junction body extents differ from the actual road validation extents')
        nx=max(1,int(math.ceil(2.*length/.1)));ny=max(1,int(math.ceil(2.*width/.1)))
        along=np.linspace(-length,length,nx+1);across=np.linspace(-width,width,ny+1)
        right=np.array([-heading[1],heading[0]])
        grid=(center+along[:,None,None]*heading+across[None,:,None]*right).reshape(-1,2)
        _require(body['grid_shape']==[nx+1,ny+1] and body['grid_points']==len(grid)
                 and body['grid_sha256']==_road_array_hash(grid)
                 and abs(_number(body['grid_spacing_max_m'])-max(2.*length/nx,2.*width/ny))<1e-12
                 and _number(body['grid_spacing_max_m'])<=.1+1e-12,
                 'junction recorded grid geometry or hash differs')
        _require(type(body['driving_points']) is int and type(body['same_junction_points']) is int
                 and 0<=body['same_junction_points']<=body['driving_points']<=len(grid)
                 and type(body['explicit_boundary_marking_points']) is int
                 and 0<=body['explicit_boundary_marking_points']<=len(grid)
                 and _number(body['maximum_road_z_error_m'])>=0.,
                 'junction failed or successful map lookup counts are inconsistent')
        if body['accepted']:
            _require(body['driving_points']==body['same_junction_points']==len(grid)
                     and body['explicit_boundary_marking_points']==0
                     and _number(body['maximum_road_z_error_m'])<=.5,
                     'junction override does not cover the complete declared sampled body')
        lanes=body['lane_counts']
        _require(isinstance(lanes,list) and (lanes or not body['accepted'])
                 and all(type(lane.get('count')) is int and lane['count']>0
                 and lane.get('junction_id')==body['junction_id']
                 and all(type(lane.get(key)) is int for key in ('road_id','section_id','lane_id'))
                 and lane['lane_id']!=0 for lane in lanes)
                 and sum(lane['count'] for lane in lanes)<=body['same_junction_points']
                 and (not body['accepted'] or sum(lane['count'] for lane in lanes)==len(grid)),
                 'junction body map lookup counts or identities are incomplete')
        if body['accepted']:accepted_points+=len(grid)
    _require(proof['declared_grid_points']==sum(body.get('grid_points',0) for body in bodies),
             'junction declared grid count differs from its body records')
    rebuilt=dict(available=True,path_samples=len(samples),body_checks=len(bodies),accepted_overrides=len(overrides),
                 accepted_grid_points=accepted_points,independent_map_query=False)
    if heading_rechecks:
        rebuilt['exact_lane_heading_rechecks']=heading_rechecks
    return rebuilt


def _model_identity(result, folder):
    loads = _rows(folder, '*_model_loads.jsonl')
    _require(len(loads) == 2 and all(row.get('status') == 'torch.load_returned' for row in loads),
             'expected two actual model file loads')
    _require(len({row['path'] for row in loads}) == 2, 'duplicated model paths')
    _require(sorted(row['sha256'] for row in loads) == result['model_hashes'],
             'model load report mismatch')
    for row in loads:
        path = Path(row['path'])
        if not path.is_file() and str(path).startswith(LEGACY):
            path = ROOT/str(path)[len(LEGACY):]
        _require(path.is_file() and _digest(path) == row['sha256'],
                 'loaded model file is unavailable or changed: ' + str(path))
    return True


def verify(result, folder, identity, done, timing, controls, speed):
    """Return a fail-closed report without rewriting native safety observations."""
    folder = Path(folder).resolve()
    checks = result['checks']
    checks.update({name:False for name in CHECKS})
    errors = {}
    def check(name, function):
        try:
            checks[name] = bool(function())
            if not checks[name]:
                errors[name] = 'evidence condition failed'
        except Exception as error:
            checks[name] = False
            errors[name] = type(error).__name__ + ': ' + str(error)
        return checks[name]

    result['progressive'] = dict(contract=CONTRACT, errors=errors,
                                  native_metrics_rewritten=False)
    try:
        frames = _rows(folder, 'field_frames.jsonl')
        frame_map = _indexed(frames)
        navigation = _indexed(_rows(folder, '*_navigation_control.jsonl'))
        audits = _indexed(speed)
        applied = _indexed(controls)
        inference = _indexed(done)
        delivered = _indexed([row for row in timing if row['state'] == 'DELIVERED'])
        perception_rows = _rows(folder, '*_perception.jsonl')
        predictions = _indexed([dict(step=row['context']['step'], values=row['predictions'])
                                for row in perception_rows])
        prediction_contexts={row['context']['step']:row['context'] for row in perception_rows}
        scenes=_indexed(_rows(folder,'*_scene.jsonl'),'frame')
        field = [row for row in frames if row['field_built']]
        selected = [row for row in frames if row['gate'] == 'selected']
        handoffs = [row for row in frames if row['gate'] == 'handoff']
        executed_mode=identity.get('braking_source')=='executed_steer_hold_v1'
        execution_controller=identity.get('execution_controller')
        _require(execution_controller in (None,EXECUTION_CONTROLLER_V1,EXECUTION_CONTROLLER),
                 'unknown progressive execution controller')
        _require(frames and identity.get('contract') == CONTRACT, 'missing progressive contract')
        for row in frames:
            _require(type(row['level']) is int and row['level'] in (0,1,2,3), 'invalid final TrustRisk level')
            _require(_number(row['speed']) >= 0., 'negative command speed')
            _number(row['now'])
            _require(_number(row['plan_ms']) >= 0. and _number(row['sensor_ms']) >= 0.,
                     'negative measured processing time')
            if 'sensor_to_control_ms' in row:
                _require(_number(row['sensor_to_control_ms']) >= 0., 'invalid end-to-end processing time')
            _points(row['xy'], 10)
            _require(row['contributors'] in (1,2), 'invalid model contributor count')
            _require(isinstance(row['tracks'], list) and isinstance(row['candidates'], list),
                     'invalid field/candidate collection')
        checks['progressive_records_valid'] = True
    except Exception as error:
        errors['progressive_records_valid'] = type(error).__name__ + ': ' + str(error)
        return result

    check('decision_frames', lambda: list(frame_map) == list(inference))
    def identity_valid():
        hashes = identity['sha256']
        _require(isinstance(hashes, dict) and hashes, 'missing source identity')
        for required in ('l2_field/contact.py','l2_field/field.py','risk_field_agent.py','eval_research.sh'):
            _require(required in hashes, 'unhashed required source: ' + required)
        if execution_controller is not None:
            for required in ('l2_field/execution_control.py','navigation_control.py'):
                _require(required in hashes, 'unhashed execution source: ' + required)
        for name, expected in hashes.items():
            path = (folder/name).resolve()
            _require(folder in path.parents and path.is_file() and _digest(path) == expected,
                     'staged source changed: ' + name)
        return True
    check('staged_identity', identity_valid)
    check('native_dependency_identity', lambda: (
        _digest(ROOT/'simulation/leaderboard/team_code/trustrisk/physical_geometry.py')
        == identity['native_geometry_sha256']
        and _digest(ROOT/'simulation/leaderboard/team_code/trustrisk/multilevel_decision.py')
        == identity['native_parent_sha256']))
    check('loads_observed', lambda: _model_identity(result, folder))
    def actual_script():
        process = json.loads((folder/'evaluator_process.json').read_text())
        return (process.get('status') == 'EXITED' and process.get('returncode') == 0
                and process['command'][0] == 'bash'
                and Path(process['command'][1]).resolve() == folder/'eval_research.sh')
    check('actual_agent_script', actual_script)

    def gates():
        owned = False
        for row in frames:
            if row['field_built'] or row['gate']=='field_emergency':
                _require(row['gate'] in ('selected','handoff','field_emergency'),
                         'uncertified progressive output gate')
                _require(row['contract'] == CONTRACT and row['trigger_level'] == 2
                         and (row['level'] in (2,3) or row['gate']=='handoff'), 'invalid progressive activation')
                original = row['original_level']
                active = row['active_owned']
                _require(type(active) is bool and type(original) is int and original in (0,1,2,3), 'invalid ownership record')
                _require(original == 2 or (active and owned and original in (0,1,3)),
                         'non-L2 activation without previously established ownership')
                extent = np.asarray(row['ego_extent'],dtype=float)
                _require(extent.shape == (2,) and np.isfinite(extent).all() and np.min(extent)>0.,
                         'invalid own-vehicle footprint')
            else:
                _require(row['trigger_level'] == row['level'] and row['gate'] == 'inactive',
                         'unexpected inactive gate')
                _require(row.get('original_level',row['level']) != 2
                         and row.get('active_owned',False) is False,
                         'an L2 or owned attempt fell back to uncertified native movement')
            if row['gate'] == 'selected':
                _require(row['field_built'] and row['origin'] == 'progressive_joint' and row['level']==2,
                         'selection lacks a progressive field')
                owned = True
            if row['gate'] == 'handoff':
                _require(row['field_built'] and row['active_owned'] is True
                         and row['level'] in (0,1) and row['level']==row['original_level']
                         and row['handoff']['alignment'].get('ok') is True,
                         'invalid nominal handoff')
                owned=False
        return True
    check('gate', gates)
    check('dual_input', lambda: any(row['contributors'] == 2 for row in frames))
    delay = .4 if result['condition'] == 'C1' else 0.
    def clocks(requested=False):
        for row in frames:
            stamp = row['stamps']
            now = _number(row['now'])
            _require(abs(_number(stamp['ego'])-now) < 1e-5, 'ego capture clock mismatch')
            has_rsu = 'rsu' in stamp
            _require(has_rsu == (row['step'] in delivered)
                     and row['contributors'] == (2 if has_rsu else 1), 'delivery/contributor mismatch')
            if not has_rsu:
                continue
            packet = delivered[row['step']]
            _require(len(packet['sensors']) == 1, 'unexpected RSU sensor packet')
            sensor = packet['sensors'][0]
            source = _number(stamp['rsu'])
            age = now-source
            _require(age >= -1e-5 and abs(source-_number(sensor['source_time'])) < 1e-5
                     and abs(now-_number(packet['consume_time'])) < 1e-5
                     and abs(age-_number(sensor['aoi_s'])) < 1e-5,
                     'actual RSU source/consumer clock mismatch')
            if requested:
                _require(abs(_number(packet['configured_delay'])-delay) < 1e-5
                         and age >= delay-1e-5
                         and now+1e-5 >= _number(packet['scheduled_release_time']),
                         'requested delay was not actually delivered')
        return True
    check('rsu_clock', clocks)
    check('requested_delay', lambda: clocks(True))
    def forecast_clocks():
        for row in frames:
            if row['field_built'] or row['gate']=='field_emergency':
                actual=_number(audits[row['step']]['decision']['planner_dt'])
                context=prediction_contexts[row['step']]
                _require(abs(actual-_number(row['dt']))<1e-6
                         and abs(actual-_number(context['future_dt']))<1e-6
                         and context['horizon_steps']==10 and abs(actual*10.-2.)<1e-6,
                         'proof clock differs from actual planner/predictor clock')
        return True
    check('forecast_clock',forecast_clocks)

    postprocess_manifest=(json.loads((folder/'policy_manifest.json').read_text())
                          if (folder/'policy_manifest.json').is_file() else {})
    postprocess_required=(execution_controller==EXECUTION_CONTROLLER
        or identity.get('native_command_postprocess') is not None
        or postprocess_manifest.get('native_command_postprocess') is not None)
    normalized_rebuilds=[];normalization_source=None
    def normalized_commands():
        nonlocal normalization_source
        if not postprocess_required:
            _require(not any('native_command_postprocess' in nav for nav in navigation.values()),
                     'new normalization records are not bound to their native source contract')
            return True
        _require(execution_controller==EXECUTION_CONTROLLER and checks['staged_identity'] and checks['native_dependency_identity'],
                 'native final-command contract is not the declared V2 execution policy')
        for name in ('actual_command_postprocess_source.py','speed_probe.py','navigation_control.py',
                     'l2_field/execution_control.py','policy_manifest.json','risk_field_agent.py'):
            _require(name in identity['sha256'],'unhashed final-command source/observer: '+name)
        normalization_source=_native_command_postprocess_source(folder,identity)
        # Read the frozen observer AST, independently of the controller's
        # reported context. The actual decision property and interface flag
        # are deliberately distinct observations.
        observer=ast.parse((folder/'speed_probe.py').read_text())
        expected_values={
            'control_mode':ast.parse('str(result.control_mode)',mode='eval').body,
            'physical_execution':ast.parse("bool(getattr(result,'physical_execution',False))",mode='eval').body,
            'trust_risk_enabled':ast.parse("bool(route_info.get('trust_risk_enabled',False))",mode='eval').body,
            'trust_risk_control_mode':ast.parse("str(route_info.get('trust_risk_control_mode','off'))",mode='eval').body}
        for key,value in expected_values.items():
            found=[node for node in ast.walk(observer) if isinstance(node,ast.keyword) and node.arg==key
                   and ast.dump(node.value,include_attributes=False)==ast.dump(value,include_attributes=False)]
            _require(len(found)==1,'speed observer does not independently record actual decision/route context: '+key)
        for control in controls:
            if control['provider']!='METHOD':continue
            step=control['step'];nav=navigation[step];speed_record=audits[step]
            enabled=speed_record['trust_risk_enabled'];mode=speed_record['trust_risk_control_mode']
            _require(type(enabled) is bool and isinstance(mode,str),'missing actual native route decision context')
            decision=speed_record.get('decision')
            if enabled:
                _require(isinstance(decision,dict) and type(decision.get('step')) is int and decision['step']==step
                         and isinstance(decision.get('control_mode'),str) and decision['control_mode']==mode
                         and type(decision.get('physical_execution')) is bool,
                         'normalization context is not the same-frame actual decision property')
                physical=decision['physical_execution']
            else:
                _require(mode=='off','disabled native decision has an active control mode')
                physical=False
            context=dict(decision_active=enabled,control_mode=mode,physical_execution=physical)
            proof=nav['native_command_postprocess'];final,flags=_rebuild_normalized_command(proof,context)
            raw=proof['raw_control'];dedicated=nav.get('execution_controller')==EXECUTION_CONTROLLER
            if dedicated:
                _require(context==dict(decision_active=True,control_mode='recommended_trajectory',physical_execution=True),
                         'selected geometric command uses another actual native state override')
                result=nav['progressive_control']['result'];request=nav['progressive_control']['request'];longitudinal=result['proof']['longitudinal']
                _require(_proof_equal(result['proof']['postprocess'],proof),
                         'planner and actual navigation normalized different raw commands')
                limits=request['limits'];hold=_number(request['hold_s']);speed=max(0.,_number(request['ego_speed_mps']))
                target=max(0.,min(_number(request['target_speed_mps']),_number(limits['maximum_speed_mps'])))
                error=target-speed;raw_t=raw_b=0.
                if target<.1:raw_b=1.
                elif error>0.:raw_t=min(_number(limits['max_throttle']),error/(_number(limits['throttle_acceleration_upper_mps2'])*hold))
                elif error<0.:raw_b=min(1.,min(_number(limits['maximum_deceleration_mps2']),-error/hold)/_number(limits['brake_deceleration_nominal_mps2']))
                if raw_b>0.:raw_t=0.
                expected_raw=dict(steer=result['proof']['steering']['normalized_steer'],throttle=raw_t,brake=raw_b)
                _require(_proof_equal(raw,expected_raw) and _proof_equal(longitudinal,dict(raw_throttle=raw_t,raw_brake=raw_b,
                    throttle=final['throttle'],brake=final['brake'])) and _proof_equal(result,final),
                    'independent raw speed-error command or its normalized planner result differs')
            else:
                steering=nav['nominal_steer'] if nav['authority']=='NAV_PP_V1' else nav['original_steer']
                _require(_proof_equal(raw,dict(steer=steering,throttle=nav['original_throttle'],brake=nav['original_brake'])),
                         'native normalization raw command is not the single delegated original PID/NAV output')
            actual=control['returned_controls'][0]
            _require(all(abs(_number(actual[key])-_number(final[key]))<1e-6 for key in final)
                     and abs(_number(nav['applied_steer'])-final['steer'])<1e-9
                     and abs(_number(nav['throttle'])-final['throttle'])<1e-9 and abs(_number(nav['brake'])-final['brake'])<1e-9
                     and all(abs(_number(speed_record['returned_control'][key])-_number(final[key]))<1e-9 for key in final),
                     'native normalized command differs from actual speed/NAV/VehicleControl application')
            gate=frame_map[step]['gate'];role=('selected' if gate=='selected' else 'handoff' if gate=='handoff' else
                                            'emergency' if gate=='field_emergency' else 'inactive')
            changed=any(raw[key]!=final[key] for key in final)
            normalized_rebuilds.append(dict(step=step,role=role,context=context,raw_control=dict(raw),normalized_control=final,
                raw_to_final_changed=changed,brake_deadband_changed=bool(flags['brake_deadband_applied'] and raw['brake']>0.
                    and raw['brake']!=final['brake']),throttle_cutoff_changed=bool(flags['throttle_cutoff_applied'] and raw['throttle']>0.
                    and raw['throttle']!=final['throttle']),**flags))
        return True
    check('native_command_postprocess_rebuilt',normalized_commands)
    normalized_summary=None
    if postprocess_required:
        normalized_summary=dict(required=True,contract=NATIVE_COMMAND_POSTPROCESS['contract'],
            source_relative_path=NATIVE_COMMAND_POSTPROCESS['source_relative_path'],source_sha256=NATIVE_COMMAND_POSTPROCESS['source_sha256'],
            staged_source='actual_command_postprocess_source.py',source_pinned=normalization_source is not None,
            selected_rebuilt=sum(r['role']=='selected' for r in normalized_rebuilds),handoff_rebuilt=sum(r['role']=='handoff' for r in normalized_rebuilds),
            emergency_rebuilt=sum(r['role']=='emergency' for r in normalized_rebuilds),inactive_rebuilt=sum(r['role']=='inactive' for r in normalized_rebuilds),
            control_records_rebuilt=len(normalized_rebuilds),raw_to_final_changed_records=sum(r['raw_to_final_changed'] for r in normalized_rebuilds),
            brake_deadband_records=sum(r['brake_deadband_changed'] for r in normalized_rebuilds),
            throttle_cutoff_records=sum(r['throttle_cutoff_changed'] for r in normalized_rebuilds),error=errors.get('native_command_postprocess_rebuilt'))

    def final_controls():
        for row in frames:
            audit = audits[row['step']]
            _require(audit['decision']['level'] == row['level']
                     and abs(_number(audit['command_speed_mps'])-row['speed']) < 1e-5,
                     'final decision level or speed mismatch')
            local = _points(row['xy'],10).copy();local[:,1] *= -1.
            _require(_same(local,audit['input_waypoints']), 'controller waypoint input differs')
        previous = None
        for control in controls:
            if control['provider'] == 'METHOD':
                nav = navigation[control['step']]
                returned = control['returned_controls']
                dedicated=(execution_controller is not None
                           and control['step'] in frame_map
                           and frame_map[control['step']]['gate']=='selected')
                unchanged=(_nav_longitudinal_unchanged(nav) if execution_controller==EXECUTION_CONTROLLER else True)
                _require(len(returned)==1 and (nav.get('longitudinal_unchanged') is False
                         if dedicated else nav.get('longitudinal_unchanged') is unchanged),
                         'invalid actual navigation longitudinal authority')
                _require(nav.get('execution_controller') == (execution_controller if dedicated else None),
                         'undeclared or incorrectly activated execution controller')
                _require(dedicated or nav.get('progressive_control') is None,
                         'dedicated controller request outside selected L2 authority')
                _require(all(abs(_number(returned[0][key])-_number(nav[field])) < 1e-6
                             for key,field in (('steer','applied_steer'),('throttle','throttle'),('brake','brake'))),
                         'navigation returned control differs from vehicle application')
                previous = returned
            elif control['provider'] == 'HELD_PREVIOUS' and previous is not None:
                _require(control['returned_controls'] == previous, 'held actual control changed')
            elif control['provider'] == 'STAGING':
                previous = None
        return True
    check('controls', final_controls)

    def forecasts():
        for row in field:
            original = {item['track_id']:item for item in predictions[row['step']]['values']}
            _require(len(original) == len(predictions[row['step']]['values']), 'duplicate fused forecast ids')
            fused = [track for track in row['tracks'] if track['source']=='fused']
            actual = {track['id']:track for track in fused}
            _require(len(actual)==len(fused) and set(original)==set(actual), 'fused forecast id set changed')
            age = row['now']-row['stamps']['rsu'] if row['contributors']==2 else 0.
            for key,track in actual.items():
                prior = original[key]
                expected_sigma = np.r_[prior['sigma'][0],prior['sigma']]
                expected_sigma = np.hypot(expected_sigma,age*float(prior.get('metadata',{}).get('speed',0.)))
                _require(track['predictor']==prior['source'] and track['label']==prior['label']
                         and _same(_points(track['xy'])[1:],prior['positions'])
                         and _same(track['sigma'],expected_sigma)
                         and abs(_number(track['confidence'])-_number(prior['confidence'])) < 1e-6,
                         'fused original forecast sequence or uncertainty changed')
        return True
    check('exact_fused_forecasts', forecasts)

    reference_provenance=[]
    def public_reference_provenance():
        name='l2_field/public_map_reference.py'
        if name in identity['sha256']:
            source=ast.parse((folder/name).read_text())
            recovery_capable=any(isinstance(node,ast.FunctionDef) and node.name=='recover_terminal_reference'
                                 for node in source.body)
            if recovery_capable:
                for row in frames:
                    if not row.get('field_built'):continue
                    _require('published_reference' in row and 'terminal_map_support' in row
                             and (row['published_reference']!=[] or 'terminal_reference_recovery' in row),
                             'new policy omits the source of its actual public planning reference')
        records=[row for row in frames if 'terminal_map_support' in row or 'terminal_reference_recovery' in row]
        if not records:return True
        _require(checks['staged_identity'] and checks['native_dependency_identity']
                 and 'l2_field/public_map_reference.py' in identity['sha256'],
                 'terminal public-map extension source is not pinned')
        route_document=json.loads((folder/'navigation_route.json').read_text())
        route=route_document['route']
        world=np.asarray([[p['x'],p['y'],p.get('z',0.)] for p in route] if isinstance(route[0],dict)
                         else route,dtype=float)
        _require(world.ndim==2 and world.shape[1]==3 and len(world)>=2 and np.isfinite(world).all(),
                 'invalid unchanged published world route')
        world=world[np.r_[True,np.linalg.norm(np.diff(world[:,:2],axis=0),axis=1)>1e-6]]
        _require(len(world)>=2,'published route has no forward support')
        for row in records:
            pose=prediction_contexts[row['step']]['ego_pose']
            position=np.array([_number(pose['x']),_number(pose['y'])])
            # Offline rotation math only: no Client/world/map is created.
            # Native _world_to_local uses CARLA's full pitch/roll axes and
            # float32 arithmetic, rather than a planar double-precision yaw.
            import carla
            rotation=carla.Rotation(yaw=_number(pose['yaw']),pitch=_number(pose.get('pitch',0.)),
                                    roll=_number(pose.get('roll',0.)))
            forward=rotation.get_forward_vector();right=rotation.get_right_vector()
            def local_transform(points):
                points=np.asarray(points,dtype=np.float32)
                dx=points[:,0]-float(position[0]);dy=points[:,1]-float(position[1])
                return np.column_stack((dx*float(right.x)+dy*float(right.y),
                    dx*float(forward.x)+dy*float(forward.y))).astype(np.float32)
            recovery={}
            if 'terminal_reference_recovery' in row:
                navigation_rebuild=_rebuild_exhausted_navigation(row,route_document,folder,identity)
                published,local,proof,recovery=_rebuild_terminal_recovery(row,world,position,forward,local_transform)
                recovery.update(navigation_rebuild)
                if proof is None:
                    reference_provenance.append(dict(step=row['step'],extended=False,prefix_points=0,
                        appended_points=0,extension_arc_m=0.,published_goal_unchanged=True,
                        shared_world_to_local_verified=False,independent_map_successor_query=False,**recovery))
                    continue
            else:
                proof=row['terminal_map_support'];published=_points(row['published_reference'])
                local=_points(row['reference'])
            _require(proof.get('method')=='unique_nonjunction_public_lane_endpoint_continuation_v1'
                     and proof.get('inputs')=='published_world_route_own_transform_public_map_only'
                     and proof.get('scope')=='spatial_map_support_not_new_navigation_or_prediction_horizon'
                     and type(proof.get('extended')) is bool
                     and _same(proof['published_endpoint_world'],world[-1],0.)
                     and len(local)>=len(published) and _same(local[:len(published)],published,0.),
                     'published goal or original reference prefix changed during map support extension')
            delta=np.diff(world[:,:2],axis=0);lengths=np.linalg.norm(delta,axis=1)
            u=np.clip(np.sum((position-world[:-1,:2])*delta,axis=1)/lengths**2,0.,1.)
            nearest=world[:-1,:2]+u[:,None]*delta
            index=int(np.argmin(np.linalg.norm(nearest-position,axis=1)))
            remaining=float(lengths[index:].sum()-u[index]*lengths[index])
            _require(abs(_number(proof['projected_remaining_m'])-remaining)<1e-5
                     and _number(proof['remaining_m'])>=0.
                     and abs(_number(proof['trigger_remaining_m'])-16.)<1e-9
                     and 0.<_number(proof['maximum_extension_m'])<=15.
                     and abs(_number(proof['step_m'])-.25)<1e-9,
                     'terminal eligibility, coordinate clock or support budget differs')
            appended=np.asarray(proof['appended_world'],dtype=float)
            keys=proof['waypoint_lane_keys']
            if not proof['extended']:
                _require(not len(appended) and not keys and len(local)==len(published)
                         and _number(proof['extension_arc_m'])==0.,
                         'unextended public reference silently appended support')
            else:
                _require(max(remaining,_number(proof['remaining_m']))<16.
                         and appended.ndim==2 and appended.shape[1]==2 and len(appended)>0
                         and np.isfinite(appended).all() and len(keys)==len(appended)
                         and len(local)==len(published)+len(appended)
                         and all(isinstance(k,list) and len(k)==3
                                 and all(type(v) is int for v in k) and k[2]!=0 for k in keys),
                         'terminal extension lacks one valid lane record per actual world point')
                _require(_same(local[len(published):],local_transform(appended),1e-6),
                         'appended map points use a different ego coordinate transform')
                # extend_terminal_reference explicitly promotes the native
                # float32 transform result to float64 before its angle proof.
                endpoint_local=np.asarray(local_transform(world[-2:,:2]),dtype=float)
                endpoint=endpoint_local[-1]
                error=float(np.linalg.norm(published[-1]-endpoint))
                tangent=published[-1]-published[-2]
                route_tangent=endpoint_local[-1]-endpoint_local[-2]
                denominator=float(np.linalg.norm(tangent)*np.linalg.norm(route_tangent))
                _require(denominator>1e-6,'public endpoint has no valid direction')
                direction=float(np.dot(tangent,route_tangent)/denominator)
                _require(error<=.5 and abs(_number(proof['reference_endpoint_error_m'])-error)<1e-6
                         and .9396926207859084<=direction<=1.+1e-9
                         and abs(_number(proof['reference_endpoint_direction_dot'])-direction)<1e-6
                         and 0.<=_number(proof['anchor_error_m'])<=.5
                         and .9396926207859084<=_number(proof['anchor_direction_dot'])<=1.+1e-9,
                         'map continuation is not anchored and forward-aligned to the published goal')
                key=proof['anchor_lane_key']
                _require(isinstance(key,list) and len(key)==3 and all(type(v) is int for v in key) and key[2]!=0,
                         'terminal map anchor lacks its actual lane record')
                chords=np.linalg.norm(np.diff(np.vstack((world[-1,:2],appended)),axis=0),axis=1)
                _require(np.min(chords)>1e-6 and np.max(chords[1:],initial=0.)<=.5+1e-6
                         and float(chords.sum())<=_number(proof['maximum_extension_m'])+1e-7
                         and abs(float(chords.sum())-_number(proof['extension_arc_m']))<1e-6
                         and len({tuple(np.round(p,6)) for p in appended})==len(appended),
                         'terminal support has a loop, unsupported jump or a different distance budget')
            reference_provenance.append(dict(step=row['step'],extended=proof['extended'],
                prefix_points=len(published),appended_points=len(appended),
                extension_arc_m=proof['extension_arc_m'],published_goal_unchanged=True,
                shared_world_to_local_verified=True,independent_map_successor_query=False,**recovery))
        return True
    check('public_reference_provenance',public_reference_provenance)

    executed=[];chosen=[];proof_records=[]
    def selections():
        for row in selected:
            accepted = [item for item in row['candidates'] if item.get('gate')=='accepted'
                        and item['path']==row['final'] and _same(item['xy'],row['xy'])]
            _require(len(accepted)==1, 'missing or ambiguous accepted candidate')
            item=accepted[0]
            _require(type(item['native_admissible']) is bool, 'native admissibility was not preserved')
            _require(abs(_number(item['speed'])-row['speed']) < 1e-5, 'selected speed differs')
            control=applied[row['step']]
            _require(control['provider']=='METHOD'
                     and navigation[row['step']]['authority']=='SELECTED_LATERAL',
                     'selected lateral plan did not own the actual vehicle controller')
            chosen.append((row,item))
            proof_records.append((row,item))
            executed.append(row['step'])
        return True
    check('selected_control_chain', selections)
    def handoff_controls():
        for row in handoffs:
            item=row['handoff']['candidate']
            control=applied[row['step']]
            _require(control['provider']=='METHOD'
                     and navigation[row['step']]['authority']=='NAV_PP_V1',
                     'handoff did not actually restore nominal navigation authority')
            source=row['handoff'].get('execution_source')
            if source==NOMINAL_EXECUTION_SOURCE:
                _require(checks['staged_identity'] and checks['native_dependency_identity'],
                         'actual nominal handoff source is unverified')
                _rebuild_nominal_handoff(row,item,navigation[row['step']],audits[row['step']],
                    control['returned_controls'][0],folder,identity)
            else:
                _require(source is None, 'unknown handoff execution model')
                _require(row['final']=='keep+cruise' and item['path']==row['final']
                         and type(item['native_admissible']) is bool and _same(item['xy'],row['xy'])
                         and abs(_number(item['speed'])-row['speed'])<1e-5,
                         'handoff certificate differs from the actual nominal command')
                actual_bounds=row['handoff']['actual_selected_execution_bounds']
                _require(isinstance(actual_bounds,list) and len(actual_bounds)==2
                         and len(item['execution_bounds'])==2
                         and all(_same(_points(actual,10),_points(recorded,10))
                                 for actual,recorded in zip(actual_bounds,item['execution_bounds'])),
                         'handoff certificate differs from the original selected execution bounds')
            proof_records.append((row,item))
        return True
    check('handoff_control_chain', handoff_controls)

    execution_rebuilds=[]
    def execution_controls():
        if execution_controller is None:
            return True
        _require(checks['staged_identity'] and checks['native_dependency_identity']
                 and checks['selected_control_chain'] and checks['controls'] and executed_mode,
                 'execution source or actual selected-control evidence is not verified')
        _require(not postprocess_required or checks['native_command_postprocess_rebuilt'],
                 'actual selected command lacks independent native normalization reconstruction')
        module=_verified_module(folder/'l2_field/execution_control.py',
            identity['sha256']['l2_field/execution_control.py'],'progressive_audited_execution_control')
        _require(module.VERSION==execution_controller, 'wrong execution implementation contract')
        identity_files=list(folder.glob('*_navigation_control.identity.json'))
        _require(len(identity_files)==1, 'expected one actual navigation physics identity')
        own_identity=json.loads(identity_files[0].read_text())
        _require(own_identity.get('version')=='NAV_PP_V1', 'wrong native navigation identity')
        own=own_identity['physics']
        _require(isinstance(own,list) and len(own)==3, 'missing installed own-vehicle steering physics')
        physics=dict(wheelbase_m=_number(own[0]),maximum_steer_angle_rad=_number(own[1]),
                     steering_curve_kmh=own[2])
        _require(physics['wheelbase_m']>1. and 0.<physics['maximum_steer_angle_rad']<math.pi/2.,
                 'invalid installed own-vehicle steering geometry')
        curve=physics['steering_curve_kmh']
        _require(isinstance(curve,list) and all(isinstance(p,list) and len(p)==2
                 and _number(p[0])>=0. and _number(p[1])>0. for p in curve)
                 and all(b[0]>a[0] for a,b in zip(curve,curve[1:])), 'invalid installed steering curve')
        for row,item in chosen:
            step=row['step'];nav=navigation[step];speed_record=audits[step]
            evidence=nav['progressive_control'];request=evidence['request']
            _require(isinstance(request,dict) and request.get('version')==execution_controller
                     and set(request)=={'version','step','selected_step','geometry','ego_speed_mps',
                         'target_speed_mps','hold_s','lookahead_seconds','physics','limits'}
                     and type(request.get('step')) is int and request['step']==step
                     and type(request.get('selected_step')) is int and request['selected_step']==step
                     and nav['step']==step and applied[step]['step']==step,
                     'execution request does not belong to the current selected simulation step')
            _require(_same(_points(request['geometry']),_points(item['geometry']),tolerance=0.),
                     'execution geometry differs from the collision-certified selected candidate')
            actual_speed=_number(speed_record['ego_speed'])
            _require(abs(_number(request['ego_speed_mps'])-actual_speed)<1e-6
                     and abs(_number(nav['ego_speed'])-actual_speed)<1e-6,
                     'execution request speed differs from same-frame measured controller speed')
            target=_number(request['target_speed_mps'])
            _require(abs(target-_number(item['speed']))<1e-6
                     and abs(target-_number(row['speed']))<1e-6
                     and abs(target-_number(speed_record['command_speed_mps']))<1e-6,
                     'execution target speed differs from the selected actual command')
            _require(set(request['physics'])==set(physics) and _proof_equal(request['physics'],physics)
                     and _proof_equal(nav['own_physics'],physics),
                     'execution physics differs from actual installed own-vehicle identity')
            emergency=row.get('emergency_candidate',item['brake'])
            mapping=emergency['kinematic_proof']['steering_mapping']
            _require(all(_proof_equal(mapping[key],physics[key]) for key in physics),
                     'execution physics differs from same-frame held-steer rollout mapping')
            _require(abs(_number(mapping['ego_speed_mps'])-max(0.,actual_speed))<1e-6,
                     'execution speed differs from same-frame physical rollout input')
            _require(_proof_equal(request['limits'],module.DEFAULT_LIMITS)
                     and abs(_number(request['hold_s'])-.2)<1e-9
                     and abs(_number(request['hold_s'])-_number(row['dt']))<1e-9
                     and abs(_number(request['lookahead_seconds'])-.6)<1e-9,
                     'execution control limits or clock differ from the hashed controller contract')
            rebuilt=module.compute_control(request)
            _require(_proof_equal(evidence['result'],rebuilt),
                     'independently recomputed execution control/proof differs')
            actual=applied[step]['returned_controls'][0]
            _require(actual.get('reverse') is False,
                     'forward-only geometric planner applied an actual reverse command')
            for key,nav_key in (('steer','applied_steer'),('throttle','throttle'),('brake','brake')):
                value=_number(rebuilt[key])
                _require(abs(value-_number(actual[key]))<1e-6
                         and abs(value-_number(nav[nav_key]))<1e-6
                         and abs(value-_number(speed_record['returned_control'][key]))<1e-6,
                         'recomputed execution action differs from actual vehicle/controller application')
            execution_rebuilds.append(dict(step=step,version=execution_controller,
                steer=rebuilt['steer'],throttle=rebuilt['throttle'],brake=rebuilt['brake'],
                geometry_sha256=rebuilt['proof']['geometry_sha256']))
        return True
    check('execution_control_rebuilt',execution_controls)

    rebuilds=[];backup_rebuilds=[]
    def reconstruct(brake=False):
        _require(checks['staged_identity'] and checks['native_dependency_identity']
                 and checks['selected_control_chain'] and checks['handoff_control_chain'],
                 'unverified source or selected/handoff control evidence')
        continuous_contact, Field = _load_contact(folder,identity)
        for row,item in proof_records:
            record = item['brake'] if brake else item
            model = _candidate(record)
            field_model = Field(row['tracks'],_number(row['dt']))
            proof = continuous_contact(field_model,model,row['dt'],row['ego_extent'])
            advisory=bool(brake and _advisory(item))
            _require(proof.get('contract')==CONTRACT and type(proof.get('ok')) is bool
                     and (advisory or proof['ok'] is True)
                     and _proof_equal(record['contact'],proof),
                     'independent '+('brake' if brake else 'candidate')+' contact proof failed at step '+str(row['step']))
            if not brake:
                rebuilds.append(dict(step=row['step'],gate=row['gate'],native_admissible=item['native_admissible'],
                                     contact=proof))
            else:
                backup_rebuilds.append(dict(step=row['step'],advisory=advisory,contact=proof))
        return True
    check('continuous_contact_rebuilt', reconstruct)
    check('brake_contact_rebuilt', lambda: reconstruct(True))
    def braking_control(row,record):
        origin=record['kinematic_proof']
        _require(origin.get('contract')=='native_braking_rollout_v1'
                 and origin.get('diagnostic_only') is True
                 and record['path']=='keep+emergency_stop' and _number(record['speed'])==0.,
                 'backup is not a declared native-model emergency action')
        backup=record['backup_control']
        _require(_number(backup['throttle'])==0. and _number(backup['brake'])==1.,
                 'backup does not request full brake with zero throttle')
        step=row['step']
        if origin.get('source')=='executed_steer_hold_v1':
            prior=applied[step-1]
            _require(len(prior['returned_controls'])==1 and applied[step]['frame']-prior['frame']==1,
                     'no immediately preceding actual control frame')
            steer=_number(prior['returned_controls'][0]['steer'])
            _require(origin.get('native_method')=='manager._emergency_stop_candidate'
                     and origin.get('steering_source')=='actor.get_control().steer'
                     and origin.get('steer_source')=='actor.get_control().steer'
                     and abs(_number(origin['prior_applied_steer'])-steer)<1e-6
                     and abs(_number(backup['steer'])-steer)<1e-6,
                     'held-steer braking did not use the immediately preceding actual vehicle control')
            for name,expected in (('prior_control_step',step-1),('prior_control_frame',prior['frame'])):
                if name in origin:_require(origin[name]==expected,'incorrect prior-control provenance')
            mapping=origin['steering_mapping']
            expected_source='NAV_PP_V1/v2x_controller.preview_nominal'
            _require(origin['mapping_source']==expected_source and mapping['source']==expected_source,
                     'unrecognised executed-steering curvature conversion')
            wheelbase=_number(mapping['wheelbase_m']);maximum=_number(mapping['maximum_steer_angle_rad'])
            speed=_number(mapping['ego_speed_mps']);curve=mapping['steering_curve_kmh']
            actual_speed=_number(audits[step]['ego_speed'])
            if 'raw_ego_speed_mps' in mapping or 'speed_mapping' in mapping:
                raw_speed=_number(mapping['raw_ego_speed_mps'])
                _require(mapping['speed_mapping']=='max(0, raw_ego_speed_mps)'
                         and abs(raw_speed-actual_speed)<1e-6
                         and abs(speed-max(0.,raw_speed))<1e-6,
                         'signed raw speed or max-zero steering-speed mapping differs from actual controller input')
            _require(wheelbase>1. and 0.<maximum<math.pi/2. and speed>=0.
                     and abs(speed-max(0.,actual_speed))<1e-5
                     and abs(_number(mapping['curve_query_kmh'])-3.6*speed)<1e-6
                     and abs(_number(mapping['normalized_steer'])-steer)<1e-6,
                     'invalid steering physics or current-speed mapping record')
            _require(isinstance(curve,list) and all(isinstance(p,list) and len(p)==2
                     and _number(p[0])>=0. and _number(p[1])>0. for p in curve)
                     and all(b[0]>a[0] for a,b in zip(curve,curve[1:])), 'invalid recorded steering curve')
            scale=float(np.interp(3.6*speed,[p[0] for p in curve],[p[1] for p in curve])) if curve else 1.
            angle=steer*maximum*scale
            _require(abs(angle)<math.pi/2. and abs(_number(mapping['steering_scale'])-scale)<1e-6,
                     'steering-curve scale was not reconstructed correctly')
            curvature=math.tan(angle)/wheelbase
            _require(abs(_number(origin['curvature'])-curvature)<1e-6
                     and abs(_number(mapping['curvature_inv_m'])-curvature)<1e-6,
                     'held-steer curvature differs from reconstructed physical mapping')
        else:
            _require(not executed_mode and origin.get('source')=='manager._emergency_stop_candidate'
                     and origin.get('steering_source')=='manager._nominal_steer'
                     and abs(_number(backup['steer'])-_number(navigation[step]['nominal_steer']))<1e-6,
                     'legacy native braking control does not use current nominal steering')
        return True
    def backup_controls():
        for row,item in proof_records:
            if _advisory(item):
                braking_control(row,item['brake'])
        return True
    check('backup_control_record',backup_controls)
    check('selected_road_checks', lambda: checks['selected_control_chain'] and checks['handoff_control_chain']
          and all(_road(item) and _road(item['brake'],not _advisory(item)) for _,item in proof_records))
    check('progressive_kinematics', lambda: checks['selected_control_chain'] and checks['handoff_control_chain']
          and all(_kinematics(item) and (_advisory(item) or _kinematics(item['brake'],True))
                  for _,item in proof_records))
    emergency_records=[]
    def emergency_brakes():
        for row in frames:
            if row['gate']=='field_emergency':
                control=applied[row['step']]
                _require(row['level']==3 and control['provider']=='METHOD' and row['speed']==0.
                         and control['returned_controls'][0]['brake']>=.99
                         and control['returned_controls'][0]['throttle']==0.,
                         'L3 did not apply an actual emergency stop')
                record=row.get('emergency_candidate')
                if record is not None:
                    braking_control(row,record)
                    _require(record['path']==row['final'] and _same(record['xy'],row['xy'])
                             and abs(_number(control['returned_controls'][0]['steer'])-
                                     _number(record['backup_control']['steer']))<1e-6,
                             'actual emergency trajectory or brake steering differs from its certificate')
                    emergency_records.append((row,record))
                else:
                    _require(not executed_mode and abs(_number(control['returned_controls'][0]['steer'])-
                            _number(navigation[row['step']]['nominal_steer']))<1e-6,
                            'executed-steer emergency is missing its complete candidate certificate')
        return True
    check('field_emergency_brake',emergency_brakes)
    emergency_rebuilt=[]
    def emergency_contacts():
        _require(checks['field_emergency_brake'] and checks['staged_identity']
                 and checks['native_dependency_identity'],'emergency source/control evidence is not verified')
        continuous_contact,Field=_load_contact(folder,identity)
        for row,record in emergency_records:
            proof=continuous_contact(Field(row['tracks'],_number(row['dt'])),_candidate(record),
                                     row['dt'],row['ego_extent'])
            _require(proof.get('contract')==CONTRACT and type(proof.get('ok')) is bool
                     and _proof_equal(record['contact'],proof),'emergency contact diagnostic was not faithfully rebuilt')
            emergency_rebuilt.append(dict(step=row['step'],forecast_available=row['field_built'],contact=proof))
        return True
    check('emergency_contact_rebuilt',emergency_contacts)
    immediate_rebuilt=[]
    def immediate_brake_bounds():
        records=[(row,item['brake']) for row,item in proof_records]
        records.extend((row,row['emergency_candidate']) for row in frames
                       if isinstance(row.get('emergency_candidate'),dict))
        records=[(row,record) for row,record in records
                 if 'slow_execution_override' in record.get('kinematic_proof',{})]
        if not records:return True
        _require(checks['staged_identity'] and checks['native_dependency_identity']
                 and checks['backup_control_record'] and checks['field_emergency_brake'],
                 'immediate braking native source or held-control evidence is unverified')
        # Native cfg() also permits environment overrides. This pinned policy
        # accepts the recorded YAML/default configuration; differing effective
        # parameters require an explicit identity before they can be accepted.
        _require('agent.yaml' in identity['sha256'],
                 'immediate braking requires the actual agent configuration identity')
        config_path=folder/'agent.yaml'
        _require(_digest(config_path)==identity['sha256']['agent.yaml'],
                 'actual agent braking configuration changed')
        import yaml
        config=yaml.safe_load(config_path.read_text())
        native=config.get('trust_risk',{}).get('multilevel',{})
        parameters=dict(emergency_deceleration_mps2=_number(native.get('emergency_deceleration',5.)),
                        response_latency_s=_number(native.get('response_latency',.2)))
        seen=set()
        for row,record in records:
            origin=record['kinematic_proof'];override=origin['slow_execution_override']
            if 'native_parameters' in override:
                _require(_proof_equal(override['native_parameters'],dict(parameters,planner_dt=row['dt'])),
                         'effective native braking parameters differ from the pinned configuration')
            key=(row['step'],json.dumps(record,sort_keys=True,separators=(',',':')))
            if key in seen:continue
            seen.add(key)
            immediate_rebuilt.append(_rebuild_immediate_brake(
                row,record,_number(audits[row['step']]['ego_speed']),parameters))
        return True
    check('immediate_brake_bound_rebuilt',immediate_brake_bounds)
    road_horizon_rebuilds=[]
    def road_horizons():
        records=[(row,item) for row,item in proof_records]
        records.extend((row,item['brake']) for row,item in proof_records)
        records.extend((row,row['emergency_candidate']) for row in frames
                       if isinstance(row.get('emergency_candidate'),dict))
        records=[(row,record) for row,record in records if 'road_horizon' in record]
        if not records:return True
        _require(checks['staged_identity'] and checks['native_dependency_identity']
                 and 'l2_field/road_horizon.py' in identity['sha256'],
                 'execution-horizon road policy is not pinned')
        seen=set()
        for row,record in records:
            key=(row['step'],json.dumps(record,sort_keys=True,separators=(',',':')))
            if key in seen:continue
            seen.add(key)
            prefix,proof=_rebuild_road_horizon(record,_number(row['dt']))
            road_points=np.asarray(record['road_points'],dtype=float)
            _require(road_points.ndim==2 and road_points.shape[1]==2 and len(road_points)>0
                     and _same(road_points,prefix,0.),
                     'hard road validation points differ from the complete reachable geometric arc')
            _require(record['road'].get('scope')==proof['scope']
                     and record['road'].get('road_points_sha256')==proof['road_points_sha256'],
                     'hard road observation is not bound to its actual complete two-second prefix')
            original=record['full_geometry_road']
            _require(isinstance(original,dict) and type(original.get('ok')) is bool
                     and isinstance(original.get('reason'),str),
                     'original complete-geometry road diagnostic was not retained')
            _road(record,False)
            road_horizon_rebuilds.append(dict(step=row['step'],path=record['path'],
                maximum_progress_m=proof['maximum_progress_m'],remote_support_m=proof['remote_support_m'],
                complete_geometry_support_m=proof['complete_geometry_support_m'],
                road_points=len(prefix),full_geometry_road_ok=original['ok'],
                road_points_sha256=proof['road_points_sha256']))
        return True
    check('road_horizon_rebuilt',road_horizons)
    junction_rebuilds=[]
    def junction_roads():
        adapter_required=None;adapter_sources={}
        cached_heading_map=None
        def heading_map():
            nonlocal cached_heading_map
            if cached_heading_map is None:
                import carla
                filename='Town05_geometry.xodr'
                data=(folder/filename).read_bytes()
                digest=hashlib.sha256(data).hexdigest()
                site=json.loads((folder/'site.json').read_text())
                _require(identity['sha256'].get(filename)==digest and site.get('opendrive_sha256')==digest,
                         'junction heading recheck lacks the original pinned map')
                cached_heading_map=(carla.Map(site['map'],data.decode()),digest)
            return cached_heading_map
        records=[(row,item) for row,item in proof_records]
        records.extend((row,item['brake']) for row,item in proof_records)
        records.extend((row,row['emergency_candidate']) for row in frames
                       if isinstance(row.get('emergency_candidate'),dict))
        seen=set()
        for row,record in records:
            roads=[('road',record['road'],record.get('road_points',record['geometry']),record.get('native_road')),
                   ('nominal',record['nominal_road'],record['xy'],record.get('native_nominal_road'))]
            originals=record.get('native_execution_bounds_road',[None,None])
            _require(isinstance(originals,list) and len(originals)==2,'invalid native road-bound diagnostic list')
            roads.extend((name,road,path,original) for name,road,path,original in zip(('slow','fast'),
                record['execution_bounds_road'],record['execution_bounds'],originals))
            if 'full_geometry_road' in record:
                roads.append(('full_geometry',record['full_geometry_road'],record['geometry'],
                              record.get('native_full_geometry_road')))
            for purpose,road,points,original in roads:
                if road.get('contract')!='junction_connector_road_samples_v1':continue
                _require(checks['staged_identity'] and checks['native_dependency_identity']
                         and 'l2_field/junction_road.py' in identity['sha256'],
                         'derived junction road policy is not pinned')
                _require(isinstance(original,dict) and type(original.get('ok')) is bool
                         and isinstance(original.get('reason'),str)
                         and isinstance(record.get('native_full_geometry_road'),dict)
                         and type(record['native_full_geometry_road'].get('ok')) is bool,
                         'derived junction result discarded the original native road diagnostics')
                if adapter_required is None:
                    adapter_required=_native_adapter_capability(folder,identity)
                key=(row['step'],purpose,json.dumps(road,sort_keys=True),_road_array_hash(points))
                if key in seen:continue
                seen.add(key)
                adapter=_rebuild_native_adapter(road,folder,identity,adapter_required,adapter_sources)
                rebuilt=_rebuild_junction_road(road,np.asarray(points,dtype=float),
                    row.get('reference'),prediction_contexts[row['step']]['ego_pose'],
                    np.asarray(row['ego_extent'],dtype=float),heading_map)
                reconciliation=_reconcile_native_road(road,original,rebuilt,adapter)
                junction_rebuilds.append(dict(step=row['step'],path=record['path'],purpose=purpose,
                    native_adapter=adapter,native_reconciliation=reconciliation,**rebuilt))
        return True
    check('junction_road_rebuilt',junction_roads)
    surface_rebuilds=[]
    surface_required='l2_field/driving_surface.py' in identity['sha256']
    surface_policy=dict(source_pinned=False,contract=None)
    def driving_surfaces():
        records=[(row,item,'moving_or_handoff') for row,item in proof_records]
        records.extend((row,item['brake'],'advisory_backup') for row,item in proof_records)
        records.extend((row,record,'actual_emergency') for row,record in emergency_records)
        present=any('driving_surface' in record for _,record,_ in records)
        if not surface_required:
            _require(not present,'new Driving evidence is not bound to its staged implementation')
            return True
        _require(checks['staged_identity'] and checks['native_dependency_identity']
                 and checks['selected_control_chain'] and checks['handoff_control_chain']
                 and checks['field_emergency_brake'],'Driving surface source or actual control chain is unverified')
        for name in ('l2_field/driving_surface.py','l2_field/contact.py','l2_field/road_horizon.py',
                     'l2_field/junction_road.py','l2_field/bypass.py','l2_field/risk_planner.py','policy_manifest.json'):
            _require(name in identity['sha256'],'unhashed mandatory Driving surface source: '+name)
        contract=json.loads((folder/'policy_manifest.json').read_text()).get('driving_surface_contract')
        _require(contract in (DRIVING_SURFACE_CONTRACT_V1,DRIVING_SURFACE_CONTRACT),
                 'unknown staged Driving surface manifest contract')
        surface_policy['contract']=contract
        risk_source=ast.parse((folder/'l2_field/risk_planner.py').read_text())
        capability_name=('FULL_BODY_DRIVING_SURFACE_REQUIRED' if contract==DRIVING_SURFACE_CONTRACT_V1 else
                         'PHYSICAL_BODY_DRIVING_SURFACE_REQUIRED')
        capability=[ast.literal_eval(node.value) for node in risk_source.body if isinstance(node,ast.Assign)
                    and any(isinstance(target,ast.Name) and target.id==capability_name
                            for target in node.targets)]
        _require(len(capability)==1 and capability[0] is True,
                 'Driving surface is not mandatory in the actual frozen planner/manifest')
        module_source=ast.parse((folder/'l2_field/driving_surface.py').read_text())
        declared=[ast.literal_eval(node.value) for node in module_source.body if isinstance(node,ast.Assign)
                  and any(isinstance(target,ast.Name) and target.id=='CONTRACT' for target in node.targets)]
        _require(declared==[contract],'Driving implementation and manifest contracts differ')
        _require(_native_adapter_capability(folder,identity)==NATIVE_ADAPTER_CONTRACT
                 and _definition_sha256((folder/'l2_field/bypass.py').read_text(),('LaneFootprintMap',))==LANE_FOOTPRINT_MAP_SHA256
                 and _definition_sha256((ROOT/'simulation/leaderboard/team_code/trustrisk/road_policy.py').read_text(),
                                        ('validate_road',))==NATIVE_ROAD_SOURCE_SHA256,
                 'Driving surface changed the known permission-preserving resolver or native identity')
        surface_policy['source_pinned']=True
        continuous_contact,_=_load_contact(folder,identity)
        contact_model=continuous_contact.__globals__['_model']
        for row in frames:
            if row['field_built'] or row['gate'] in ('selected','handoff','field_emergency'):
                marker=('full_body_driving_surface_required' if contract==DRIVING_SURFACE_CONTRACT_V1 else
                        'physical_body_driving_surface_required')
                _require(row.get(marker) is True
                         and (contract==DRIVING_SURFACE_CONTRACT_V1 or row.get('driving_surface_contract')==contract),
                         'new planner omitted the mandatory Driving surface frame marker')
        for row,record,role in records:
            _require(isinstance(record.get('driving_surface'),dict) and record['driving_surface'].get('contract')==contract,
                     'new selected/handoff/backup/emergency certificate lacks its exact frozen surface contract')
            rebuilt=_rebuild_driving_surface(row,record,prediction_contexts[row['step']]['ego_pose'],contact_model)
            if role=='moving_or_handoff':
                _require(rebuilt['surface_ok'] is True,
                         'a selected or handed-off motion passed despite failed full effective-body Driving coverage')
            surface_rebuilds.append(dict(step=row['step'],path=record['path'],gate=row['gate'],role=role,**rebuilt))
        return True
    check('driving_surface_rebuilt',driving_surfaces)
    surface_summary=None
    if surface_required:
        def known_total(name):return sum(item.get(name) or 0 for item in surface_rebuilds)
        def full_total(name):return None if any(item.get(name) is None for item in surface_rebuilds) else known_total(name)
        surface_summary=dict(contract=surface_policy['contract'],source_pinned=surface_policy['source_pinned'],
            source_sha256={name:identity['sha256'].get(name) for name in
                ('l2_field/driving_surface.py','l2_field/contact.py','l2_field/road_horizon.py',
                 'l2_field/junction_road.py','l2_field/bypass.py')},
            selected_certificates=sum(item['role']=='moving_or_handoff' and item['gate']=='selected' for item in surface_rebuilds),
            handoff_certificates=sum(item['role']=='moving_or_handoff' and item['gate']=='handoff' for item in surface_rebuilds),
            advisory_backup_certificates=sum(item['role']=='advisory_backup' for item in surface_rebuilds),
            actual_emergency_certificates=sum(item['role']=='actual_emergency' for item in surface_rebuilds),
            backup_false=sum(item['role']=='advisory_backup' and not item['surface_ok'] for item in surface_rebuilds),
            emergency_false=sum(item['role']=='actual_emergency' and not item['surface_ok'] for item in surface_rebuilds),
            available=sum(item['available'] for item in surface_rebuilds),unavailable=sum(not item['available'] for item in surface_rebuilds),
            **{name:known_total(name) for name in
               ('poses_planned','poses_checked','materialized_grid_points','materialized_query_points','query_requests','query_cache_hits',
                'resolver_calls','actual_raw_map_queries','body_cache_hits')},
            planned_grid_points=full_total('planned_grid_points'),planned_query_points=full_total('planned_query_points'),
            known_planned_grid_points_total=sum(item.get('known_planned_grid_points_total',item.get('planned_grid_points')) or 0 for item in surface_rebuilds),
            known_planned_query_points_total=sum(item.get('known_planned_query_points_total',item.get('planned_query_points')) or 0 for item in surface_rebuilds),
            unmaterialized_certificates=sum(not item.get('planned_totals_materialized',False) for item in surface_rebuilds),
            effective_complete_certificates=sum(item['mode']=='effective_complete' for item in surface_rebuilds),
            initial_tracking_margin_recovery_certificates=sum(item['mode']=='initial_tracking_margin_recovery' for item in surface_rebuilds),
            rejected_certificates=sum(item['mode']=='rejected' for item in surface_rebuilds),
            legacy_tracking_effective_v1_certificates=sum(item['mode']=='legacy_tracking_effective_v1' for item in surface_rebuilds),
            selected_recovery_certificates=sum(item['gate']=='selected' and item['role']=='moving_or_handoff' and item.get('recovery_mode') for item in surface_rebuilds),
            handoff_recovery_certificates=sum(item['gate']=='handoff' and item['role']=='moving_or_handoff' and item.get('recovery_mode') for item in surface_rebuilds),
            physical_component_recorded=sum(type(item.get('physical_surface_ok')) is bool for item in surface_rebuilds),
            physical_component_false=sum(item.get('physical_surface_ok') is False for item in surface_rebuilds),
            tracking_effective_component_false=sum(item.get('tracking_effective_surface_ok') is False for item in surface_rebuilds),
            grid_spacing_m=.1,pose_spacing_m=.1,profile_spacing_s=.05,independent_map_query=False,
            grid_layout='fixed_world_xy_lattice_plus_exact_body_boundary_v1',world_grid_origin_xy=[0.,0.],
            scope=('legacy full tracking-effective road samples' if surface_policy['contract']==DRIVING_SURFACE_CONTRACT_V1 else
                   'full physical road samples hard; full tracking-effective hard except explicitly certified current-origin ring recovery'),
            continuous_polygon_containment=False,component_counts_may_repeat_geometry_with_distinct_extents=True,
            numeric_totals_scope='known materialized component records; unavailable components separately counted',
            logical_queries_may_reuse_same_frame_exact_points_or_bodies=True)
    prefix_capability=False
    if 'l2_field/risk_planner.py' in identity['sha256']:
        prefix_policy=ast.parse((folder/'l2_field/risk_planner.py').read_text())
        prefix_capability=any(isinstance(node,ast.Assign) and isinstance(node.value,ast.NameConstant)
            and node.value.value is True and any(isinstance(t,ast.Name) and t.id=='ACTUAL_COMMAND_PREFIX_REQUIRED'
                                                for t in node.targets) for node in prefix_policy.body)
    prefix_required=prefix_capability or 'l2_field/execution_prefix.py' in identity['sha256']
    carryover_contract=postprocess_manifest.get('longitudinal_response_contract')
    prefix_model_contract=(CARRYOVER_MODEL_CONTRACT if carryover_contract==CARRYOVER_RESPONSE_CONTRACT
                           else EXECUTION_PREFIX_MODEL_CONTRACT)
    prefix_rebuilds=[];prefix_summary=None
    prior_controls={}
    def rebuild_frame_prefix_state(row,prefix,geometry):
        step=row['step'];frame=applied[step]['frame']
        return _rebuild_prefix_state(row,prefix,scenes[frame],prediction_contexts[step],geometry,
                                     prefix_model_contract,prior_controls.get(frame-1))

    def execution_prefixes():
        records=[(row,item,'moving_or_handoff') for row,item in proof_records]
        records.extend((row,item['brake'],'advisory_backup') for row,item in proof_records)
        records.extend((row,record,'actual_emergency') for row,record in emergency_records)
        _require(carryover_contract in (None,CARRYOVER_RESPONSE_CONTRACT)
                 and (prefix_required or carryover_contract is None),'unknown or unstaged prior propulsion contract')
        if carryover_contract is not None:
            prior_controls.update(_indexed(controls,'frame'))
        if not prefix_required:
            _require(not any('execution_prefix' in record for _,record,_ in records)
                     and 'l2_field/prefix_contact.py' not in identity['sha256'],
                     'new command-prefix evidence is not bound to its actual staged source')
            return True
        _require(checks['staged_identity'] and checks['native_dependency_identity'] and checks['controls']
                 and checks['execution_control_rebuilt'] and checks['selected_control_chain']
                 and checks['handoff_control_chain'] and checks['field_emergency_brake'] and checks['driving_surface_rebuilt'],
                 'command-prefix source, actual control or retained two-second full-body road chain is unverified')
        required=('l2_field/execution_prefix.py','l2_field/prefix_contact.py','l2_field/risk_planner.py',
                  'l2_field/execution_control.py','l2_field/contact.py','l2_field/field.py',
                  'l2_field/driving_surface.py','l2_field/junction_road.py','l2_field/bypass.py',
                  'navigation_control.py','scene_geometry.py','policy_manifest.json')
        _require(all(name in identity['sha256'] for name in required),'new held-command model omitted a hashed runtime dependency')
        manifest=json.loads((folder/'policy_manifest.json').read_text())
        _require(manifest.get('execution_prefix_contract')==EXECUTION_PREFIX_CONTRACT,
                 'command-prefix staged manifest lacks its mandatory contract')
        policy=ast.parse((folder/'l2_field/risk_planner.py').read_text())
        declarations={target.id:ast.literal_eval(node.value) for node in policy.body if isinstance(node,ast.Assign)
                      for target in node.targets if isinstance(target,ast.Name) and target.id in
                      ('ACTUAL_COMMAND_PREFIX_REQUIRED','EXECUTION_PREFIX_CONTRACT')}
        _require(declarations==dict(ACTUAL_COMMAND_PREFIX_REQUIRED=True,EXECUTION_PREFIX_CONTRACT=EXECUTION_PREFIX_CONTRACT),
                 'actual planner does not require its execution-prefix certificate')
        declared=ast.parse((folder/'l2_field/execution_prefix.py').read_text())
        constants={target.id:ast.literal_eval(node.value) for node in declared.body if isinstance(node,ast.Assign)
                   for target in node.targets if isinstance(target,ast.Name) and target.id in
                   ('CONTRACT','MODEL_CONTRACT','ERROR_ENDPOINT_M','HOLD_S','DT_S')}
        _require(constants==dict(CONTRACT=EXECUTION_PREFIX_CONTRACT,MODEL_CONTRACT=prefix_model_contract,
                                ERROR_ENDPOINT_M=.04,HOLD_S=.2,DT_S=.005),
                 'held-command model source altered its frozen bank horizon or engineering error setting')
        cache_contract=[ast.literal_eval(node.value) for node in declared.body if isinstance(node,ast.Assign)
                        and any(isinstance(target,ast.Name) and target.id=='ROAD_CONTEXT_CACHE_CONTRACT' for target in node.targets)]
        _require(cache_contract in ([],['same_frame_bound_road_context_cache_v1']),
                 'unknown mandatory bound road-map cache contract')
        files=list(folder.glob('*_navigation_control.identity.json'))
        _require(len(files)==1,'command prefix lacks its actual installed navigation identity')
        installed=json.loads(files[0].read_text());geometry=installed['execution_geometry']
        physics=_rebuild_prefix_geometry(geometry,geometry)
        _require(_proof_equal(installed['physics'],[physics['wheelbase_m'],physics['maximum_steer_angle_rad'],physics['steering_curve_kmh']]),
                 'rear-axle geometry uses different physics than the actual installed NAV controller')
        contact,Field=_load_prefix_contact(folder,identity)
        for row in frames:
            if row['field_built'] or row['gate'] in ('selected','handoff','field_emergency'):
                _require(row.get('actual_command_prefix_required') is True
                         and row.get('execution_prefix_contract')==EXECUTION_PREFIX_CONTRACT,
                         'new runtime omitted its mandatory first-held-command marker')
        for row,record,role in records:
            prefix=record.get('execution_prefix')
            _require(isinstance(prefix,dict) and prefix.get('contract')==EXECUTION_PREFIX_CONTRACT and type(prefix.get('ok')) is bool,
                     'selected/handoff/backup/emergency lacks its exact command-prefix contract')
            step=row['step'];nav=navigation[step];actual=applied[step]['returned_controls'][0]
            control=prefix['control'];kind=control['kind'];model=prefix.get('model')
            if kind=='prepared_'+str(execution_controller):
                _require(role=='moving_or_handoff' and row['gate']=='selected'
                         and control==dict(kind=kind,request=nav['progressive_control']['request'],result=nav['progressive_control']['result']),
                         'prepared candidate command differs from the actual once-executed L2 request/result')
                command={key:control['result'][key] for key in ('steer','throttle','brake')}
            elif kind=='NAV_longitudinal_domain':
                _require(role=='moving_or_handoff' and row['gate']=='handoff'
                         and control==dict(kind=kind,steer=nav['nominal_steer'],
                             domain=dict(throttle=[0,1],brake=[0,1],simultaneous=False),longitudinal_profiles=[-13,0,8])
                         and all(0.<=_number(actual[key])<=1. for key in ('throttle','brake'))
                         and actual['throttle']*actual['brake']==0. and abs(actual['steer']-control['steer'])<1e-6,
                         'handoff does not bind its final single-run NAV output to the known steering/full longitudinal domain')
                command=dict(steer=control['steer'],throttle=0.,brake=0.)
            else:
                _require(kind=='exact_brake' and role in ('advisory_backup','actual_emergency')
                         and control==dict(kind=kind,command=dict(steer=record['backup_control']['steer'],throttle=0.,brake=1.)),
                         'backup prefix does not use exact held-steer full braking')
                command=control['command']
            if role!='advisory_backup':
                binding=dict(kind=kind,step=step,model_input_sha256=None if model is None else model['input_sha256'],
                    matched=True,actual_control={key:actual[key] for key in ('steer','throttle','brake')})
                observed_binding=nav.get('execution_prefix_control_binding')
                _require(isinstance(observed_binding,dict) and set(observed_binding)==set(binding)
                         and _proof_equal(observed_binding,{key:value for key,value in binding.items() if key!='actual_control'})
                         and isinstance(observed_binding.get('actual_control'),dict)
                         and set(observed_binding['actual_control'])=={'steer','throttle','brake'}
                         and all(abs(_number(observed_binding['actual_control'][key])-_number(actual[key]))<1e-6
                                 for key in ('steer','throttle','brake')),
                         'prepared command certificate is not bound to the actual returned current-frame control')
                if kind!='NAV_longitudinal_domain':
                    _require(all(abs(_number(actual[key])-_number(command[key]))<1e-6 for key in command),
                             'actual applied command differs from its causal bank command')
            if model is None:
                _require(role in ('advisory_backup','actual_emergency') and prefix['ok'] is False
                         and prefix['road'].get('ok') is False and prefix['road'].get('reason')=='execution_prefix_unavailable'
                         and prefix['contact'].get('ok') is False and prefix['roi_support'].get('ok') is False,
                         'an unavailable causal model was hidden or accepted as a moving certificate')
                prefix_rebuilds.append(dict(step=step,path=record['path'],gate=row['gate'],role=role,available=False,prefix_ok=False))
                continue
            _require(not cache_contract or isinstance(prefix['road'].get('resolver',{}).get('cache_context'),dict),
                     'new bound-map sampler omitted its current-frame cache identity')
            own,_=rebuild_frame_prefix_state(row,prefix,geometry)
            expected_request=dict(command=command,command_kind=kind)
            if kind=='NAV_longitudinal_domain':expected_request['longitudinal_profiles']=[-13.,0.,8.]
            _require(_proof_equal(model['request'],expected_request),'model command differs from its prepared actual control/domain')
            _rebuild_prefix_model(model)
            rebuilt_contact=contact(Field(row['tracks'],_number(row['dt'])),model,row['ego_extent'])
            _require(_proof_equal(prefix['contact'],rebuilt_contact),'independent all-source prefix swept-contact reconstruction differs')
            road=_rebuild_prefix_road(row,prefix);roi=_rebuild_prefix_roi(row,prefix,np.asarray(row['ego_extent']))
            success=bool(road['road_ok'] and rebuilt_contact['ok'] and roi)
            _require(prefix['ok'] is success and (role!='moving_or_handoff' or success),
                     'selected/handoff command passed despite a failed causal road/contact/ROI conjunct')
            prefix_rebuilds.append(dict(step=step,path=record['path'],gate=row['gate'],role=role,available=True,prefix_ok=success,
                road=road,contact_ok=rebuilt_contact['ok'],roi_ok=roi,hypotheses=len(row['tracks']),branches=len(model['branches']),
                model_input_sha256=model['input_sha256'],own_state_sha256=own['sha256']))
            if carryover_contract is not None:
                prefix_rebuilds[-1]['prior_applied_throttle']=own['prior_applied_throttle']
        if carryover_contract is not None:
            # Prefix-gate rejections never reach the later corridor or preview audits.
            for row in frames:
                rejected=[item.get('rejection') for item in row['candidates'] if item.get('gate')=='execution_prefix']
                if row.get('nominal_execution_gate')=='execution_prefix':
                    rejected.append(row.get('nominal_execution_rejection'))
                for prefix in rejected:
                    _require(isinstance(prefix,dict) and prefix.get('contract')==EXECUTION_PREFIX_CONTRACT
                             and prefix.get('ok') is False,'rejected command prefix omitted or claims success')
                    model=prefix.get('model')
                    if model is None:
                        _require(prefix.get('road',{}).get('reason')=='execution_prefix_unavailable'
                                 and prefix.get('contact',{}).get('ok') is False and prefix.get('roi_support',{}).get('ok') is False,
                                 'rejected command prefix concealed an unavailable model')
                        continue
                    rebuild_frame_prefix_state(row,prefix,geometry)
                    _rebuild_prefix_model(model)
                    kind=prefix['control']['kind']
                    source=prefix['control']
                    if kind=='NAV_longitudinal_domain':
                        rejected_command=dict(steer=source['steer'],throttle=0.,brake=0.)
                    else:
                        _require(kind=='prepared_'+str(execution_controller),'unrecognized rejected command type')
                        rejected_command={axis:source['result'][axis] for axis in ('steer','throttle','brake')}
                    _require(model['request']['command_kind']==kind and model['request']['command']==rejected_command,
                             'rejected command prefix reconstructed from a different command')
                    rebuilt_contact=contact(Field(row['tracks'],row['dt']),model,row['ego_extent'])
                    road=_rebuild_prefix_road(row,prefix)
                    roi=_rebuild_prefix_roi(row,prefix,np.asarray(row['ego_extent']))
                    _require(_proof_equal(prefix['contact'],rebuilt_contact)
                             and not (road['road_ok'] and roi and rebuilt_contact['ok']),
                             'rejected carryover prefix has no independently reproduced failed gate')
        return True
    check('execution_prefix_rebuilt',execution_prefixes)
    if prefix_required:
        prefix_summary=dict(contract=EXECUTION_PREFIX_CONTRACT,source_pinned=checks['staged_identity'],
            source_sha256={name:identity['sha256'].get(name) for name in ('l2_field/execution_prefix.py','l2_field/prefix_contact.py','navigation_control.py','scene_geometry.py')},
            selected_certificates=sum(r['role']=='moving_or_handoff' and r['gate']=='selected' for r in prefix_rebuilds),
            handoff_certificates=sum(r['role']=='moving_or_handoff' and r['gate']=='handoff' for r in prefix_rebuilds),
            advisory_backup_certificates=sum(r['role']=='advisory_backup' for r in prefix_rebuilds),
            actual_emergency_certificates=sum(r['role']=='actual_emergency' for r in prefix_rebuilds),
            backup_false=sum(r['role']=='advisory_backup' and not r['prefix_ok'] for r in prefix_rebuilds),
            emergency_false=sum(r['role']=='actual_emergency' and not r['prefix_ok'] for r in prefix_rebuilds),
            unavailable=sum(not r['available'] for r in prefix_rebuilds),branches=30,node_dt_s=.005,horizon_s=.2,
            fixed_residual_endpoint_error_m=.04,parameter_domain_guarantee=False,dynamics_guarantee=False,
            continuous_contact_scope='declared piecewise-linear bank-hull centres/yaws plus fixed B(t), all supplied hypotheses',
            road_scope='41 discrete physical bank hull samples with full corners/centres/edges/world-grid; no continuous road guarantee')
        if carryover_contract==CARRYOVER_RESPONSE_CONTRACT:
            counts=Counter(record['branches'] for record in prefix_rebuilds if record['available'])
            prefix_summary.update(branches=None,model_contract=prefix_model_contract,
                longitudinal_response_contract=carryover_contract,branch_count_histogram={str(n):counts[n] for n in (30,40)})
    corridor_manifest_error=None
    try:
        corridor_manifest=(json.loads((folder/'policy_manifest.json').read_text())
                           if (folder/'policy_manifest.json').is_file() else {})
        _require(isinstance(corridor_manifest,dict),'invalid route-corridor manifest object')
    except Exception as error:
        corridor_manifest={};corridor_manifest_error=str(error)
    corridor_extra_modules=corridor_manifest.get('extra_modules',[])
    if not isinstance(corridor_extra_modules,list):
        corridor_manifest_error='invalid extra_modules list';corridor_extra_modules=[]
    corridor_capability=False
    if 'l2_field/risk_planner.py' in identity['sha256']:
        corridor_policy_source=ast.parse((folder/'l2_field/risk_planner.py').read_text())
        corridor_capability=any(isinstance(node,ast.Assign) and isinstance(node.value,ast.NameConstant)
            and node.value.value is True and any(isinstance(target,ast.Name) and target.id=='ROUTE_CORRIDOR_REQUIRED'
                                                for target in node.targets) for node in corridor_policy_source.body)
    corridor_required=('l2_field/route_corridor.py' in identity['sha256'] or corridor_capability
                       or corridor_manifest.get('route_corridor_contract') is not None
                       or 'route_corridor.py' in corridor_extra_modules or corridor_manifest_error is not None)
    corridor_rebuilds=[];corridor_summary=None;corridor_context_rebuilds=[]
    def route_corridors():
        _require(corridor_manifest_error is None,'invalid staged corridor manifest: '+str(corridor_manifest_error))
        records=[(row,item,'moving_or_handoff') for row,item in proof_records]
        records.extend((row,item['brake'],'advisory_backup') for row,item in proof_records)
        records.extend((row,item,'actual_emergency') for row,item in emergency_records)
        seen={id(item) for _,item,_ in records}
        for row in frames:
            for item in row['candidates']:
                if corridor_required:
                    at_corridor=item.get('gate') in ('accepted','certified','route_corridor')
                    _require(at_corridor==isinstance(item.get('route_corridor'),dict),
                             'candidate gate and presence of the mandatory corridor certificate disagree')
                if 'route_corridor' in item and id(item) not in seen:
                    records.append((row,item,'evaluated_candidate'));seen.add(id(item))
            rejected=row.get('nominal_execution_rejection')
            if row.get('nominal_execution_gate')=='route_corridor' or isinstance(rejected,dict) and 'route_corridor' in rejected:
                _require(row.get('nominal_execution_gate')=='route_corridor' and isinstance(rejected,dict)
                         and isinstance(rejected.get('route_corridor'),dict),'nominal corridor rejection omitted its candidate evidence')
                records.append((row,rejected,'rejected_handoff'))
        if not corridor_required:
            _require(not any('route_corridor' in item for _,item,_ in records)
                     and not any(row.get('route_corridor_required') or 'route_corridor_context' in row for row in frames),
                     'new route-corridor evidence is not bound to staged implementation')
            return True
        _require(checks['staged_identity'] and checks['native_dependency_identity']
                 and checks['selected_control_chain'] and checks['handoff_control_chain']
                 and checks['driving_surface_rebuilt'] and checks['execution_prefix_rebuilt']
                 and checks['public_reference_provenance'],
                 'route-corridor source, body geometry, actual command or public-reference chain is unverified')
        required=('l2_field/route_corridor.py','l2_field/risk_planner.py','l2_field/driving_surface.py',
                  'l2_field/execution_prefix.py','policy_manifest.json','navigation_route.json','Town05_geometry.xodr','site.json')
        _require(all(name in identity['sha256'] for name in required),'route-corridor omitted a pinned public dependency')
        _require(corridor_capability and corridor_manifest.get('route_corridor_contract')==ROUTE_CORRIDOR_CONTRACT
                 and 'route_corridor.py' in corridor_manifest.get('extra_modules',[]),
                 'actual planner or staged manifest does not require the route-corridor contract')
        policy_contracts=[ast.literal_eval(node.value) for node in corridor_policy_source.body
            if isinstance(node,ast.Assign) and any(isinstance(target,ast.Name) and target.id=='ROUTE_CORRIDOR_CONTRACT'
                                                  for target in node.targets)]
        _require(policy_contracts==[ROUTE_CORRIDOR_CONTRACT],'staged planner corridor contract differs from its manifest')
        declarations=ast.parse((folder/'l2_field/route_corridor.py').read_text())
        declared=[ast.literal_eval(node.value) for node in declarations.body if isinstance(node,ast.Assign)
                  and any(isinstance(target,ast.Name) and target.id=='CONTRACT' for target in node.targets)]
        _require(declared==[ROUTE_CORRIDOR_CONTRACT],'corridor helper contract differs from its manifest')
        map_hash=_digest(folder/'Town05_geometry.xodr');route_hash=_digest(folder/'navigation_route.json')
        site=json.loads((folder/'site.json').read_text());route_document=json.loads((folder/'navigation_route.json').read_text())
        _require(site.get('opendrive_sha256')==map_hash and route_document.get('map_sha256')==map_hash
                 and route_document.get('accepted') is True,
                 'corridor map and accepted unchanged published-route receipts disagree')
        corridor=_AuditRouteCorridor(route_document,(folder/'Town05_geometry.xodr').read_text())
        source=dict(published_route_file_sha256=route_hash,route_world_array_sha256=_road_array_hash(corridor.route),
                    public_map_sha256=map_hash,terminal_support_sha256=None)
        contexts={};by_step={}
        for row in frames:
            if row['field_built'] or row['gate'] in ('selected','handoff','field_emergency'):
                _require(row.get('route_corridor_required') is True and row.get('route_corridor_contract')==ROUTE_CORRIDOR_CONTRACT,
                         'new planner omitted its mandatory route-corridor frame marker')
                context=row.get('route_corridor_context')
                _require(isinstance(context,dict) and set(context)=={'contract','source','topology','topology_sha256'}
                         and context['contract']==ROUTE_CORRIDOR_CONTRACT and context['source']==source
                         and context['topology_sha256']==_prefix_json_hash(context['topology']),
                         'corridor context changed its complete fixed published route, XML identity or topology receipt')
                digest=context['topology_sha256']
                if digest not in contexts:
                    _require(not contexts,'fixed corridor topology changed during the run')
                    rebuilt=_corridor_topology(context['topology'],corridor);contexts[digest]=rebuilt
                    corridor_context_rebuilds.append(dict(source=source,topology_sha256=digest,**rebuilt))
                by_step[row['step']]=context
        continuous,_=_load_contact(folder,identity);contact_model=continuous.__globals__['_model']
        installed=json.loads(next(folder.glob('*_navigation_control.identity.json')).read_text())['execution_geometry']
        for row,record,role in records:
            context=by_step[row['step']];proof=record.get('route_corridor')
            _require(isinstance(proof,dict) and proof.get('contract')==ROUTE_CORRIDOR_CONTRACT
                     and proof.get('source')==source and proof.get('topology_sha256')==context['topology_sha256']
                     and type(proof.get('ok')) is bool and proof.get('scope')==
                        'fixed published route, sampled two-second physical bodies and 41 actual command bank hulls',
                     'candidate corridor is not bound to its exact fixed-route public-geometry context')
            rejected=(role=='rejected_handoff' or role=='evaluated_candidate' and record['gate']=='route_corridor')
            moving=role=='moving_or_handoff' or role=='evaluated_candidate' and not rejected
            if proof.get('physical') is None or proof.get('prefix') is None:
                _require(proof['ok'] is False and proof.get('physical') is None and proof.get('prefix') is None
                         and proof.get('reason')=='route_corridor_inputs_unavailable'
                         and isinstance(proof.get('detail'),str) and proof['detail'],'unavailable corridor sampler was hidden')
                corridor_rebuilds.append(dict(step=row['step'],path=record['path'],gate=row['gate'],role=role,
                    available=False,corridor_ok=False,physical=None,prefix=None))
                _require(not moving,'unavailable corridor sampler was accepted for motion')
                continue
            pose=prediction_contexts[row['step']]['ego_pose']
            actual_pose=scenes[applied[row['step']]['frame']]['ego']['transform']
            _require(all(abs(_number(pose.get(key,0.))-_number(actual_pose.get(key,0.)))<=1e-5
                         for key in ('x','y','z','yaw','pitch','roll')),
                     'corridor body transform/height is not the same-frame actual own pose')
            physical=record['driving_surface']['physical'];prefix=record['execution_prefix']
            _require(isinstance(prefix.get('model'),dict),'available corridor prefix omitted its exact current command model')
            if rejected:
                # A rejected candidate never reaches the preview or executed-control audit.
                # Bind its hypothetical body plans to this tick before checking its first failure.
                _require(_rebuild_driving_surface(row,record,pose,contact_model)['surface_ok']
                         and prefix.get('ok') is True,'corridor rejection omits the preceding hard body checks')
                rebuild_frame_prefix_state(row,prefix,installed)
                _rebuild_prefix_model(prefix['model'])
                _require(_rebuild_prefix_road(row,prefix)['road_ok'],'corridor rejection changed its incoming bank road proof')
            physical_input=dict(kind='full_2s_physical_body',extent=row['physical_ego_extent'],
                local_poses_sha256=physical['local_poses_sha256'],geometry_sha256=physical['geometry_sha256'],
                own_pose_basis=physical['own_pose_basis'],timestamp=physical['timestamp'])
            prefix_input=dict(kind='actual_first_hold_bank_body_hulls',extent=row['physical_ego_extent'],
                model_sha256=_prefix_json_hash(prefix['model']),world_hulls_sha256=prefix['road']['world_hulls_sha256'],
                own_state_sha256=prefix['own_state']['sha256'])
            p=_rebuild_corridor_sampler(proof['physical'],_corridor_coverage(
                _corridor_physical_queries(row,record,pose,contact_model),corridor,_number(actual_pose.get('z',0.))),
                physical['poses_planned'],physical_input)
            b=_rebuild_corridor_sampler(proof['prefix'],_corridor_coverage(
                _corridor_prefix_queries(row,prefix),corridor,_number(prefix['own_state']['actor_transform']['z'])),41,prefix_input)
            success=bool(p['ok'] and b['ok'])
            corridor_rebuilds.append(dict(step=row['step'],path=record['path'],gate=row['gate'],role=role,
                available=True,corridor_ok=success,physical=p,prefix=b))
            _require(proof['ok'] is success and proof.get('reason')==('all_sampled_body_support_inside_fixed_corridor' if success else
                'outside_fixed_route_corridor') and (not moving or success) and (not rejected or not success),
                'candidate result or gate contradicts independently reconstructed two-second or actual-bank corridor support')
        return True
    check('route_corridor_rebuilt',route_corridors)
    if corridor_required:
        samplers=[item[name] for item in corridor_rebuilds if item['available'] for name in ('physical','prefix')]
        def component_summary(name):
            items=[item[name] for item in corridor_rebuilds if item['available']]
            return dict(certificates=len(items),ok=sum(item['ok'] for item in items),false=sum(not item['ok'] for item in items),
                **{key:sum(item[key] for item in items) for key in ('poses_planned','poses_checked','query_requests',
                    'query_cache_hits','inside_queries','materialized_grid_points','materialized_query_points')})
        corridor_summary=dict(contract=ROUTE_CORRIDOR_CONTRACT,source_pinned=checks['staged_identity'],
            source_sha256={name:identity['sha256'].get(name) for name in
                ('l2_field/route_corridor.py','l2_field/risk_planner.py','l2_field/driving_surface.py','l2_field/execution_prefix.py',
                 'navigation_route.json','Town05_geometry.xodr','site.json')},
            contexts=corridor_context_rebuilds,selected_certificates=sum(item['role']=='moving_or_handoff' and item['gate']=='selected' for item in corridor_rebuilds),
            handoff_certificates=sum(item['role']=='moving_or_handoff' and item['gate']=='handoff' for item in corridor_rebuilds),
            advisory_backup_certificates=sum(item['role']=='advisory_backup' for item in corridor_rebuilds),
            actual_emergency_certificates=sum(item['role']=='actual_emergency' for item in corridor_rebuilds),
            evaluated_candidate_certificates=sum(item['role']=='evaluated_candidate' for item in corridor_rebuilds),
            rejected_handoff_certificates=sum(item['role']=='rejected_handoff' for item in corridor_rebuilds),
            selected_false=sum(item['role']=='moving_or_handoff' and item['gate']=='selected' and not item['corridor_ok'] for item in corridor_rebuilds),
            handoff_false=sum(item['role']=='moving_or_handoff' and item['gate']=='handoff' and not item['corridor_ok'] for item in corridor_rebuilds),
            evaluated_candidate_false=sum(item['role']=='evaluated_candidate' and not item['corridor_ok'] for item in corridor_rebuilds),
            backup_false=sum(item['role']=='advisory_backup' and not item['corridor_ok'] for item in corridor_rebuilds),
            emergency_false=sum(item['role']=='actual_emergency' and not item['corridor_ok'] for item in corridor_rebuilds),
            unavailable=sum(not item['available'] for item in corridor_rebuilds),
            **{key:sum(item[key] for item in samplers) for key in ('poses_planned','poses_checked','query_requests',
                'query_cache_hits','inside_queries','materialized_grid_points','materialized_query_points')},
            physical=component_summary('physical'),prefix=component_summary('prefix'),
            independent_public_geometry_rebuilt=checks['route_corridor_rebuilt'],independent_runtime_map_query=False,
            runtime_cache_hits_validated_arithmetically=True,independent_runtime_cache_history_replay=False,
            lateral_hops_max=1,physical_horizon_s=2.,actual_bank_horizon_s=.2,actual_bank_samples=41,
            continuous_polygon_containment=False,scope='independent XML geometry and fixed public-route anchors; discrete physical body grids and 41 bank-plus-B hull grids; no continuous road containment or dynamics guarantee')
    preview_capability=False
    if 'l2_field/risk_planner.py' in identity['sha256']:
        preview_policy=ast.parse((folder/'l2_field/risk_planner.py').read_text())
        preview_capability=any(isinstance(node,ast.Assign) and isinstance(node.value,ast.NameConstant)
            and node.value.value is True and any(isinstance(t,ast.Name) and t.id=='CONTROL_PREVIEW_RANKING_REQUIRED'
                                                for t in node.targets) for node in preview_policy.body)
    preview_required=preview_capability or 'l2_field/control_preview.py' in identity['sha256']
    preview_rebuilds=[];preview_summary=None
    def control_previews():
        if not preview_required:
            _require(not any('control_preview_selection' in row or any('control_preview' in item for item in row['candidates'])
                             for row in frames), 'optional preview evidence is not bound to its staged source')
            return True
        _require(prefix_required and checks['execution_prefix_rebuilt'] and checks['staged_identity']
                 and checks['native_dependency_identity'] and (not corridor_required or checks['route_corridor_rebuilt']),
                 'road ranking lacks its retained actual-command and route-corridor hard certificates')
        required=('l2_field/control_preview.py','l2_field/execution_prefix.py','l2_field/risk_planner.py','policy_manifest.json')
        _require(all(name in identity['sha256'] for name in required),'unhashed mandatory optional-ranking source')
        manifest=json.loads((folder/'policy_manifest.json').read_text())
        _require(manifest.get('control_preview_contract')==CONTROL_PREVIEW_CONTRACT,
                 'staged manifest omitted the limited road-preview contract')
        policy=ast.parse((folder/'l2_field/risk_planner.py').read_text())
        declarations={target.id:ast.literal_eval(node.value) for node in policy.body if isinstance(node,ast.Assign)
                      for target in node.targets if isinstance(target,ast.Name) and target.id in
                      ('CONTROL_PREVIEW_RANKING_REQUIRED','CONTROL_PREVIEW_CONTRACT','CONTROL_PREVIEW_MAXIMUM_ATTEMPTS')}
        _require(declarations==dict(CONTROL_PREVIEW_RANKING_REQUIRED=True,CONTROL_PREVIEW_CONTRACT=CONTROL_PREVIEW_CONTRACT,
                                   CONTROL_PREVIEW_MAXIMUM_ATTEMPTS=19), 'actual planner changed the optional ranking budget/contract')
        module_source=ast.parse((folder/'l2_field/control_preview.py').read_text())
        constants={target.id:ast.literal_eval(node.value) for node in module_source.body if isinstance(node,ast.Assign)
                   for target in node.targets if isinstance(target,ast.Name) and target.id in ('CONTRACT','MODEL_CONTRACT','PREVIEW_HORIZON_S','SCOPE')}
        _require(constants==dict(CONTRACT=CONTROL_PREVIEW_CONTRACT,MODEL_CONTRACT=CONTROL_PREVIEW_MODEL_CONTRACT,
                                PREVIEW_HORIZON_S=.4,SCOPE=CONTROL_PREVIEW_SCOPE),'road preview implementation changed its horizon or ranking-only scope')
        receipt=list(folder.glob('*_navigation_control.identity.json'))
        _require(len(receipt)==1,'preview lacks the actual own navigation installation')
        installed=json.loads(receipt[0].read_text());geometry=installed['execution_geometry']
        physics=_rebuild_prefix_geometry(geometry,geometry)
        execution=_verified_module(folder/'l2_field/execution_control.py',identity['sha256']['l2_field/execution_control.py'],
                                   'progressive_preview_verified_control')
        prefix_contact,Field=_load_prefix_contact(folder,identity)
        continuous,_=_load_contact(folder,identity);contact_model=continuous.__globals__['_model']
        last_shift=0.
        for row in frames:
            if row['field_built'] or row['gate'] in ('selected','handoff','field_emergency'):
                _require(row.get('control_preview_ranking_required') is True
                         and row.get('control_preview_contract')==CONTROL_PREVIEW_CONTRACT,
                         'new runtime omitted its optional-ranking frame marker')
            selection=row.get('control_preview_selection');items=row['candidates']
            if selection is None:
                _require(row['gate']!='selected' and not items
                         and not any('control_preview' in item for item in items),
                         'processed moving candidates or selected motion omitted the actual ranking decision')
                continue
            _require(row['gate']!='handoff' and isinstance(selection,dict)
                     and set(selection)=={'contract','maximum_attempts','attempted_indices','first_core_safe_index','selected_index',
                         'reason','selected_preview_ok','core_evaluated_count','core_safe_count','preview_attempts'}
                     and selection.get('contract')==CONTROL_PREVIEW_CONTRACT and selection.get('maximum_attempts')==19
                     and type(selection.get('selected_preview_ok')) is bool
                     and isinstance(selection.get('attempted_indices'),list)
                     and all(type(index) is int for index in selection['attempted_indices'])
                     and all(selection.get(key) is None or type(selection.get(key)) is int
                             for key in ('first_core_safe_index','selected_index')),
                     'invalid road-preview decision/budget record')
            for item in items:
                shift=_number(item['shift']);expected_cost=(-1.5*_number(item['progress_m'])+.12*_number(item['mean'])
                    +.05*_number(item['peak'])+.12*shift**2+.03*(shift-last_shift)**2+_number(item['corridor']['cost']))
                _require(abs(_number(item['cost'])-expected_cost)<1e-9*max(1.,abs(expected_cost)),
                         'preview ranking altered the original candidate cost or previous selected lateral shift')
            ranked=sorted(range(len(items)),key=lambda index:(items[index]['cost'],index))
            processed=[index for index in ranked if items[index]['gate']!='ranked']
            _require(processed==ranked[:len(processed)],'preview ranking skipped a better original-cost candidate')
            allowed={'contact','road','driving_surface','execution_prefix','route_corridor','certified','accepted'}
            _require(all(items[index]['gate'] in allowed for index in processed),'unknown processed core gate in preview ranking')
            attempted=[index for index in processed if items[index]['gate'] in ('certified','accepted')]
            _require(selection['attempted_indices']==attempted and len(attempted)<=19
                     and type(selection['core_evaluated_count']) is int and selection['core_evaluated_count']==len(processed)
                     and type(selection['core_safe_count']) is int and selection['core_safe_count']==len(attempted)
                     and type(selection['preview_attempts']) is int and selection['preview_attempts']==len(attempted)
                     and [index for index in range(len(items)) if 'control_preview' in items[index]]==sorted(attempted),
                     'ranking budget counts hard rejections, omits a core-safe preview, or invents an extra attempt')
            attempts=[]
            for index in attempted:
                item=items[index];base=item['execution_prefix'];step=row['step']
                _require(_road(item) and _kinematics(item) and item['contact']['ok'] is True
                         and item['driving_surface']['ok'] is True and base.get('ok') is True
                         and (not corridor_required or item.get('route_corridor',{}).get('ok') is True),
                         'optional preview consumed a candidate that failed an original hard check')
                own,_=rebuild_frame_prefix_state(row,base,geometry)
                control=base['control'];request=control['request']
                _require(control['kind']=='prepared_'+str(execution_controller) and type(request['step']) is int
                         and request['step']==step==request['selected_step'] and request['geometry']==item['geometry']
                         and abs(_number(request['ego_speed_mps'])-_number(navigation[step]['ego_speed']))<1e-6
                         and request['target_speed_mps']==item['speed'] and request['physics']==physics
                         and request['limits']==execution.DEFAULT_LIMITS and request['lookahead_seconds']==.6 and request['hold_s']==.2,
                         'preview was prepared from an arbitrary candidate/control/state/physics request')
                computed=execution.compute_control(request)
                _require(_proof_equal(control['result'],computed)
                         and base['model']['request']['command']=={key:computed[key] for key in ('steer','throttle','brake')}
                         and base['model']['request']['command_kind']==control['kind'],
                         'preview hypothetical command differs from that candidate exact prepared actual first hold')
                _rebuild_prefix_model(base['model'])
                hard_contact=prefix_contact(Field(row['tracks'],row['dt']),base['model'],row['ego_extent'])
                _require(hard_contact['ok'] is True and _proof_equal(base['contact'],hard_contact)
                         and _rebuild_prefix_road(row,base)['road_ok'] and _rebuild_prefix_roi(row,base,row['ego_extent']),
                         'optional-ranking base omitted the unchanged actual .2 s hard conjunction')
                old_contact=continuous(Field(row['tracks'],row['dt']),_candidate(item),row['dt'],row['ego_extent'])
                _require(old_contact['ok'] is True and _proof_equal(item['contact'],old_contact)
                         and _rebuild_driving_surface(row,item,prediction_contexts[step]['ego_pose'],contact_model)['surface_ok'],
                         'preview ranking weakened the retained full two-second contact or body-road certificate')
                rebuilt=_rebuild_control_preview(item['control_preview'],base,row)
                attempts.append(dict(index=index,path=item['path'],**rebuilt))
            first=attempted[0] if attempted else None
            reason=None;selected_index=None
            for position,attempt in enumerate(attempts):
                if not attempt['available']:
                    _require(position==len(attempts)-1,'ranking continued after unavailable optional preview')
                    reason='unavailable_first_core_fallback';selected_index=first;break
                if attempt['preview_ok']:
                    _require(position==len(attempts)-1,'ranking passed over its first preview-true candidate')
                    reason='first_preview_pass';selected_index=attempt['index'];break
            if reason is None:
                if len(attempts)==19:reason='budget_exhausted_first_core_fallback';selected_index=first
                else:
                    _require(len(processed)==len(items),'ranking stopped before its pool or 19-attempt budget was exhausted')
                    reason='pool_exhausted_first_core_fallback' if attempted else 'no_core_safe_candidate';selected_index=first
            selected_preview=bool(selected_index is not None and next(a for a in attempts if a['index']==selected_index)['preview_ok'])
            _require(selection['first_core_safe_index']==first and selection['selected_index']==selected_index
                     and selection['reason']==reason and selection['selected_preview_ok'] is selected_preview,
                     'road-preview decision altered the first safe fallback, first true preference, or budget outcome')
            if selected_index is None:
                _require(row['gate']=='field_emergency' and row.get('selected_candidate_index') is None,
                         'moving-safe pool was empty but the ranking claimed an accepted motion')
            else:
                _require(row['gate']=='selected' and row.get('selected_candidate_index')==selected_index
                         and [i for i,item in enumerate(items) if item['gate']=='accepted']==[selected_index]
                         and items[selected_index]['path']==row['final']
                         and row.get('remote_geometry_fallback') is (not items[selected_index]['full_geometry_road']['ok']),
                         'preview False introduced an extra stop or final ownership differs from the selected safe preview/fallback')
                last_shift=_number(items[selected_index]['shift'])
            preview_rebuilds.append(dict(step=row['step'],selection=dict(selection),attempts=attempts,
                source_order_rebuilt=True,original_cost_rebuilt=True,ranking_only=True))
        return True
    check('control_preview_ranking_rebuilt',control_previews)
    if preview_required:
        selections=[row['selection'] for row in preview_rebuilds]
        attempts=[attempt for row in preview_rebuilds for attempt in row['attempts']]
        selected_rows=[row for row in selections if row['selected_index'] is not None]
        preview_summary=dict(contract=CONTROL_PREVIEW_CONTRACT,source_pinned=checks['staged_identity'],
            source_sha256={name:identity['sha256'].get(name) for name in
                ('l2_field/control_preview.py','l2_field/execution_prefix.py','l2_field/risk_planner.py')},
            ranking_frames=len(selections),selected_certificates=len(selected_rows),
            preview_true_selected=sum(row['selected_preview_ok'] for row in selected_rows),
            fallback_selected=sum(not row['selected_preview_ok'] for row in selected_rows),
            budget_fallback_selected=sum(row['reason']=='budget_exhausted_first_core_fallback' for row in selected_rows),
            pool_fallback_selected=sum(row['reason']=='pool_exhausted_first_core_fallback' for row in selected_rows),
            unavailable_fallback_selected=sum(row['reason']=='unavailable_first_core_fallback' for row in selected_rows),
            no_core_safe_frames=sum(row['reason']=='no_core_safe_candidate' for row in selections),attempts=len(attempts),
            available_attempts=sum(row['available'] for row in attempts),unavailable_attempts=sum(not row['available'] for row in attempts),
            road_pass_attempts=sum(row['available'] and row['preview_ok'] for row in attempts),
            road_fail_attempts=sum(row['available'] and not row['preview_ok'] for row in attempts),
            maximum_attempts_per_frame=19,horizon_s=.4,actual_horizon_s=.2,dt_s=.005,error_endpoint_m=.08,
            ranking_only=True,preview_contact_evaluated=False,preview_is_execution_or_dynamics_guarantee=False)
    tracking_bounds=[]
    def tracking_envelopes():
        for row in frames:
            if not (row['field_built'] or row['gate']=='field_emergency'):continue
            new_source=any(record.get('kinematic_proof',{}).get('source')=='executed_steer_hold_v1'
                for frame,record in [(r,item['brake']) for r,item in proof_records]+emergency_records
                if frame['step']==row['step'])
            if not (executed_mode or new_source or 'physical_ego_extent' in row or 'tracking' in row):continue
            physical=np.asarray(row['physical_ego_extent'],dtype=float)
            effective=np.asarray(row['ego_extent'],dtype=float)
            bound=_number(row['tracking']['bound_m'])
            _require(physical.shape==effective.shape==(2,) and np.isfinite(physical).all()
                     and np.min(physical)>0. and bound>=.05 and _same(effective,physical+bound),
                     'effective footprint is not the physical body plus the declared tracking tube')
            frame=applied[row['step']]['frame']
            if frame in scenes:
                scene=scenes[frame]['ego']
                _require(physical[0]+1e-6>=_number(scene['ex']) and physical[1]+1e-6>=_number(scene['ey']),
                         'declared physical body shrinks the observed actual bounding box')
            else:
                _require(row is frames[0],'physical body observation missing after bootstrap')
            tracking_bounds.append(bound)
        return True
    check('tracking_envelope',tracking_envelopes)
    tracking_replay=dict(required=False,frames=0,sample_instances=0,unobserved_bootstrap_steps=[])
    def replay_tracking():
        required=executed_mode or any(isinstance(row.get('tracking'),dict)
            and row['tracking'].get('contract')=='measured_progressive_tracking_v1' for row in frames)
        tracking_replay['required']=required
        if not required:return True
        _require(checks['staged_identity'],'tracking source identity was not verified')
        module=_verified_module(folder/'l2_field/tracking.py',
            identity['sha256']['l2_field/tracking.py'],'progressive_audited_tracking')
        envelope=None;previous=None
        certified_by_step={row['step']:item for row,item in proof_records+emergency_records}
        for index,row in enumerate(frames):
            step=row['step'];frame=applied[step]['frame'];context=prediction_contexts[step]
            _require(context['frame']==frame,'tracking observation and actual control world frame differ')
            pose={name:_number(context['ego_pose'][name]) for name in ('x','y','yaw')}
            if frame in scenes:
                observed=scenes[frame]['ego']['transform']
                _require(all(abs(pose[name]-_number(observed[name]))<1e-5 for name in pose),
                         'tracking pose differs from the independently observed same-frame ego pose')
            else:
                _require(index==0,'tracking ego pose is missing after the bootstrap frame')
                tracking_replay['unobserved_bootstrap_steps'].append(step)
            physical=np.asarray(row['physical_ego_extent'],dtype=float)
            if envelope is None:envelope=module.TrackingEnvelope(physical)
            _require(_same(physical,envelope.physical_extent),'physical vehicle footprint changed between observations')
            envelope.observe(previous,pose,row['now'])
            previous=None
            certificate=envelope.certificate(row['now'])
            _require(_proof_equal(row['tracking'],certificate),
                     'independent tracking history/corner/tube/bound reconstruction differs at step '+str(step))
            _require(_same(row['ego_extent'],certificate['effective_extent']),
                     'proof used a different footprint from independently rebuilt tracking tube')
            tracking_replay['frames']+=1
            tracking_replay['sample_instances']+=len(certificate['samples'])
            nominal_handoff=(row['gate']=='handoff' and
                row['handoff'].get('execution_source')==NOMINAL_EXECUTION_SOURCE)
            if row['gate'] in ('selected','field_emergency') or nominal_handoff:
                _require(applied[step]['provider']=='METHOD' and step in certified_by_step,
                         'tracking history references an unapplied or uncertified selected/emergency object')
                selected_record=certified_by_step[step]
                previous=dict(now=row['now'],pose=pose,xy=selected_record['xy'],
                    execution_bounds=selected_record['execution_bounds'],geometry=selected_record['geometry'],
                    physical_extent=physical.tolist(),dt=row['dt'],step=step,frame=frame,
                    source='executed_progressive_'+row['gate'],contract=CONTRACT)
        return True
    check('tracking_samples_rebuilt',replay_tracking)
    prospective=dict(required=execution_controller is not None,
        numeric_allowance_m=.001,sampling_clock_s=.05,checked_ticks=0,certificates=0,
        maximum_outside_m=0.,violations=[],intervals=[],
        extent_source='the_previous_decision_effective_extent_before_any_future_residual',
        scope='actual_50ms_body_samples_inside_the_previously_certified_tube; not_between_tick_proof')
    def prior_execution_tubes():
        # Old archived policies did not claim this separate acceptance test.
        # New execution policies must pass it in addition to the retrospective
        # tracking calibration replay above.
        if not prospective['required']:return True
        _require(checks['staged_identity'] and checks['tracking_samples_rebuilt']
                 and checks['selected_control_chain'] and checks['field_emergency_brake'],
                 'prior-tube source, ego observations or executed plan are unverified')
        module=_verified_module(folder/'l2_field/tracking.py',
            identity['sha256']['l2_field/tracking.py'],'progressive_audited_prior_tube')
        records=[(row,item) for row,item in proof_records if row['gate']=='selected' or
                 row['gate']=='handoff' and row['handoff'].get('execution_source')==NOMINAL_EXECUTION_SOURCE]
        records+=emergency_records
        method_frames=sorted(control['frame'] for control in controls if control['provider']=='METHOD')
        last_frame=max(scenes) if scenes else -1
        for row,record in records:
            step=row['step'];frame=applied[step]['frame']
            _require(frame in scenes and prediction_contexts[step]['frame']==frame,
                     'prior tube lacks its actual decision-frame pose')
            before={key:_number(prediction_contexts[step]['ego_pose'][key]) for key in ('x','y','yaw')}
            theta=math.radians(before['yaw'])
            basis=np.array([[-math.sin(theta),math.cos(theta)],[math.cos(theta),math.sin(theta)]])
            start_time=_number(scenes[frame]['t'])
            next_methods=[value for value in method_frames if value>frame]
            next_method=next_methods[0] if next_methods else frame+4
            end=min(frame+4,next_method,last_frame)
            previous=dict(xy=record['xy'],execution_bounds=record['execution_bounds'],
                          geometry=record['geometry'])
            effective=np.asarray(row['ego_extent'],dtype=float)
            interval=dict(step=step,decision_frame=frame,end_frame=end,
                bound_at_decision_m=_number(row['tracking']['bound_m']),
                effective_extent=effective.tolist(),checked_ticks=0,maximum_outside_m=0.)
            for observed_frame in range(frame+1,end+1):
                _require(observed_frame in scenes, 'missing actual 50ms scene sample inside a held control')
                scene=scenes[observed_frame];elapsed=_number(scene['t'])-start_time
                _require(abs(elapsed-.05*(observed_frame-frame))<1e-5
                         and 0.<elapsed<=.2+1e-5, 'actual held-control sampling clock differs')
                elapsed=min(elapsed,.2)
                hull=module._tube(previous,elapsed,effective)
                ego=scene['ego']
                center=(np.array([_number(ego['x']),_number(ego['y'])])-
                        np.array([before['x'],before['y']])).dot(basis)
                yaw=math.radians((_number(ego['yaw'])-before['yaw']+180.)%360.-180.)
                physical=np.array([_number(ego['ex']),_number(ego['ey'])])
                _require(np.min(physical)>0., 'invalid actual body in prior-tube test')
                corners=module._corners(center,yaw,physical)
                outside=max(module._outside_distance(point,hull) for point in corners)
                interval['checked_ticks']+=1
                interval['maximum_outside_m']=max(interval['maximum_outside_m'],outside)
                prospective['checked_ticks']+=1
                prospective['maximum_outside_m']=max(prospective['maximum_outside_m'],outside)
                if outside>prospective['numeric_allowance_m']:
                    prospective['violations'].append(dict(step=step,decision_frame=frame,
                        actual_frame=observed_frame,elapsed_s=elapsed,outside_m=outside,
                        bound_at_decision_m=interval['bound_at_decision_m'],
                        effective_extent=effective.tolist(),actual_corners_local=corners.tolist()))
            prospective['intervals'].append(interval);prospective['certificates']+=1
        return not prospective['violations']
    check('prior_execution_tube',prior_execution_tubes)
    prospective_prefix=dict(required=prefix_required,numeric_allowance_m=.001,sampling_clock_s=.05,
        checked_ticks=0,certificates=0,maximum_outside_m=0.,violations=[],intervals=[],
        body_extent='actual observed physical bounding box',
        error_support='fixed prior B(t)=.04*t/.2 in decision-local right/forward axes; no future backfill',
        scope='actual 50ms physical body samples inside the prior causal physical bank hull plus B(t); not between-tick dynamics proof')
    def prior_command_prefixes():
        if not prefix_required:return True
        _require(checks['execution_prefix_rebuilt'] and checks['controls'],
                 'actual first-hold containment lacks its independently rebuilt prior causal command model')
        records=[(row,item) for row,item in proof_records]+emergency_records
        by_frame={item['frame']:item for item in controls};method_frames=sorted(item['frame'] for item in controls if item['provider']=='METHOD')
        last_frame=max(scenes) if scenes else -1
        for row,record in records:
            prefix=record['execution_prefix'];model=prefix.get('model');step=row['step'];frame=applied[step]['frame']
            _require(model is not None and frame in scenes,'actual command lacks a prior causal bank or decision-frame observation')
            own=prefix['own_state'];pose=own['actor_transform'];basis=np.asarray(own['planar_basis_world_xy'])
            start_time=_number(scenes[frame]['t']);next_methods=[value for value in method_frames if value>frame]
            next_method=next_methods[0] if next_methods else frame+4
            end=min(frame+4,next_method,last_frame)
            interval=dict(step=step,decision_frame=frame,end_frame=end,checked_ticks=0,maximum_outside_m=0.,
                model_input_sha256=model['input_sha256'],terminal_truncated=end<frame+4 and end==last_frame)
            expected=applied[step]['returned_controls']
            for held_frame in range(frame,end):
                _require(held_frame in by_frame and by_frame[held_frame]['returned_controls']==expected
                         and by_frame[held_frame]['provider']==('METHOD' if held_frame==frame else 'HELD_PREVIOUS'),
                         'causal command clock is not the same applied action through its measured first-hold responses')
            for actual_frame in range(frame+1,end+1):
                _require(actual_frame in scenes,'missing 50ms actual body response inside the first command hold')
                scene=scenes[actual_frame];elapsed=_number(scene['t'])-start_time
                _require(abs(elapsed-.05*(actual_frame-frame))<1e-5 and 0.<elapsed<=.2+1e-5,
                         'actual causal-bank response uses a different clock')
                elapsed=min(.2,elapsed)
                # The exact frame delta fixes the bank knot. Do not interpolate
                # B at a later measured timestamp or reuse a later envelope.
                hull=_prefix_local_hull(model,row['physical_ego_extent'],.05*(actual_frame-frame))
                ego=scene['ego'];center=(np.array([_number(ego['x']),_number(ego['y'])])-np.array([pose['x'],pose['y']])).dot(basis.T)
                yaw=math.radians((_number(ego['yaw'])-_number(pose['yaw'])+180.)%360.-180.)
                forward=np.array([math.sin(yaw),math.cos(yaw)]);right=np.array([math.cos(yaw),-math.sin(yaw)])
                extent=np.array([_number(ego['ex']),_number(ego['ey'])])
                _require(min(extent)>0. and np.all(np.asarray(row['physical_ego_extent'])+1e-6>=extent),
                         'causal bank shrinks the actual observed physical vehicle')
                corners=np.array([center+a*extent[0]*forward+b*extent[1]*right for a,b in ((-1,-1),(-1,1),(1,-1),(1,1))])
                outside=max(_prefix_outside(point,hull) for point in corners)
                interval['checked_ticks']+=1;interval['maximum_outside_m']=max(interval['maximum_outside_m'],outside)
                prospective_prefix['checked_ticks']+=1;prospective_prefix['maximum_outside_m']=max(prospective_prefix['maximum_outside_m'],outside)
                if outside>.001:prospective_prefix['violations'].append(dict(step=step,decision_frame=frame,
                    actual_frame=actual_frame,elapsed_s=elapsed,outside_m=outside,actual_corners_local=corners.tolist(),
                    prior_hull_sha256=_road_array_hash(hull),prior_error_support_m=.04*.05*(actual_frame-frame)/.2))
            prospective_prefix['intervals'].append(interval);prospective_prefix['certificates']+=1
        return not prospective_prefix['violations']
    check('prior_execution_prefix_hull',prior_command_prefixes)
    check('overlap_free', lambda: result['overlap_frames']==0)

    ms=[row['plan_ms'] for row in field]
    result['field']=dict(levels=dict(Counter(row['level'] for row in frames)),built=len(field),
        searched=sum(bool(row['candidates']) for row in field),applied=len(executed),applied_steps=executed,
        nonzero_offset_applied=sum(abs(row.get('shift',0.))>.01 for row in selected if row['step'] in executed),
        cooperative_forecast_frames=sum(row['contributors']==2 and any(t['source']=='fused' for t in row['tracks']) for row in field),
        gates=dict(Counter(row['gate'] for row in frames)),
        plan_p50_p95_ms=np.percentile(ms,[50,95]).tolist() if ms else [],
        plan_max_ms=max(ms,default=0.),
        source_inference_p95_ms=float(np.percentile([row['sensor_ms'] for row in frames],95)))
    cycle=[row['sensor_to_control_ms'] for row in frames if 'sensor_to_control_ms' in row]
    if cycle:
        result['field']['sensor_to_control_p50_p95_ms']=np.percentile(cycle,[50,95]).tolist()
    result['progressive'].update(selected=len(selected),handoffs=len(handoffs),rebuilt=rebuilds,
        execution_controller=execution_controller,execution_control_rebuilt=execution_rebuilds,
        immediate_brake_bounds=immediate_rebuilt,
        road_horizon_rebuilt=road_horizon_rebuilds,
        junction_road_rebuilt=junction_rebuilds,
        driving_surface_required=surface_required,driving_surface_rebuilt=surface_rebuilds,
        driving_surface_summary=surface_summary,
        execution_prefix_required=prefix_required,execution_prefix_rebuilt=prefix_rebuilds,
        execution_prefix_summary=prefix_summary,prior_execution_prefix_hull=prospective_prefix,
        route_corridor_required=corridor_required,route_corridor_rebuilt=corridor_rebuilds,route_corridor_summary=corridor_summary,
        control_preview_required=preview_required,control_preview_rebuilt=preview_rebuilds,control_preview_summary=preview_summary,
        native_command_postprocess_required=postprocess_required,normalized_command_rebuilt=normalized_rebuilds,
        normalized_command_summary=normalized_summary,
        advisory_backup_surface_false=sum(item['role']=='advisory_backup' and not item['surface_ok'] for item in surface_rebuilds),
        emergency_surface_false=sum(item['role']=='actual_emergency' and not item['surface_ok'] for item in surface_rebuilds),
        prior_execution_tube=prospective,
        public_reference_provenance=reference_provenance,
        backup_rebuilt=backup_rebuilds,
        emergency_rebuilt=emergency_rebuilt,
        emergency_contact_false=sum(row['contact']['ok'] is False for row in emergency_rebuilt),
        tracking_bound_max_m=max(tracking_bounds,default=None),
        tracking_replay=tracking_replay,
        tracking_samples_independently_rebuilt=checks['tracking_samples_rebuilt'] and tracking_replay['required'],
        tracking_calibration_independently_rebuilt=False,
        advisory_backups=sum(row['advisory'] for row in backup_rebuilds),
        advisory_backup_contact_false=sum(row['advisory'] and row['contact']['ok'] is False for row in backup_rebuilds),
        selected_native_admissible_false=sum(item['native_admissible'] is False for _,item in chosen),
        certified_native_admissible_false=sum(item['native_admissible'] is False for _,item in proof_records),
        evaluated_candidate_native_admissible_false=sum(
            item.get('native_admissible') is False for row in field for item in row['candidates']),
        old_native_metrics_are_diagnostic=True)
    return result
