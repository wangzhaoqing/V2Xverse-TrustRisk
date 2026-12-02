"""Causal held-command actor-body prefix; explicit engineering bank, not dynamics proof."""
import copy
import hashlib
import json
import math

import numpy as np

from team_code.trustrisk.road_policy import validate_road as _native_road
from .junction_road import _adapter,LANE_FOOTPRINT_MAP_SOURCE_SHA256
from .driving_surface import _lookup,_RawCounter
from .road_horizon import array_sha256
from .execution_control import compute_control


CONTRACT='causal_rear_axle_execution_prefix_v1'
MODEL_CONTRACT='rear_axle_command_body_prefix_propulsion_carryover_v2'
LEGACY_MODEL_CONTRACT='rear_axle_command_body_prefix_curvature_delay_v1'
PRIOR_THROTTLE_SOURCE='same-frame own actor get_control().throttle before issuing new command'
GEOMETRY_CONTRACT='same_frame_own_world_wheel_geometry_v1'
STATE_CONTRACT='same_frame_own_actor_execution_state_v1'
ERROR_ENDPOINT_M=.04
CALIBRATION_SHA256='9672ff164609b70804e8cf15f03418de9e2c7dbc240830732cf3261d0f7ae857'
GRID_SPACING_M=.1
MAX_ROAD_Z_ERROR_M=.5
ROAD_CONTEXT_CACHE_CONTRACT='same_frame_bound_road_context_cache_v1'
HOLD_S=.2
DT_S=.005
YAW_TRANSITIONS_S=(0.,.05,.2)


def _number(value,label):
    if isinstance(value,bool):raise ValueError(label+' must be finite')
    result=float(value)
    if not math.isfinite(result):raise ValueError(label+' must be finite')
    return result


def _throttle(value):
    value=_number(value,'prior_applied_throttle')
    if not 0.<=value<=1.:
        raise ValueError('Prior applied throttle must be in [0, 1]')
    return value


def _longitudinal_profiles(request):
    throttle=_number(request['command']['throttle'],'throttle')
    brake=_number(request['command']['brake'],'brake')
    prior=_throttle(request['prior_applied_throttle'])
    if request.get('command_kind')=='NAV_longitudinal_domain':
        if request.get('longitudinal_profiles')!=[-13.,0.,8.]:
            raise ValueError('NAV full longitudinal domain required')
        return [('domain_brake13_lower',-13.),('domain_coast',0.),('domain_throttle8_upper',8.)]
    profiles=[('brake13_lower',-13.),('command8_nominal',8.*throttle-8.*brake),
              ('throttle8_or_coast_upper',8.*throttle)]
    # A reduction in commanded throttle need not remove the previous
    # propulsion immediately. Retain every immediate-response scenario as
    # well as the prior command's upper acceleration through the first hold.
    if prior>throttle:
        profiles.append(('previous_throttle8_carryover_upper',8.*prior))
    return profiles


def expected_branch_count(model):
    contract=model.get('contract')
    if contract=='same_initial_command_road_preview_model_v1':
        contract=model.get('source_actual_model_contract')
    if contract==LEGACY_MODEL_CONTRACT:
        return 30
    if contract!=MODEL_CONTRACT:
        raise ValueError('Unknown first-hold dynamics model')
    return 10*len(_longitudinal_profiles(model['request']))


def generate_prefixes(request):
    """Return causal held-command branches in actor-local coordinates.

    Input own velocity/yaw rate must come from this decision or earlier own
    observations. ``rear_to_actor_forward_m`` is the positive longitudinal
    offset from rear axle to actor origin, bound to installed own geometry
    by the request hash. Current own state is read before command execution.

    The body is rigidly attached to the rear point. A finite measured lateral
    residual at that point is held or linearly decayed, separately from the
    actor-center lateral velocity explained by body rotation. Commanded yaw
    rate is mapped through the installed wheelbase/maximum/speed curve.
    """
    raw=json.loads(json.dumps(request,allow_nan=False))
    actor_u=_number(raw['initial_forward_mps'],'initial_forward_mps')
    actor_v=_number(raw['initial_actor_right_mps'],'initial_actor_right_mps')
    omega0=_number(raw['initial_yaw_rate_rad_s'],'initial_yaw_rate_rad_s')
    rear_offset=_number(raw['rear_to_actor_forward_m'],'rear_to_actor_forward_m')
    rear_right=_number(raw.get('rear_to_actor_right_m',0.),'rear_to_actor_right_m')
    # Actor = rear + rear_right*body_right + rear_offset*body_forward.
    # The same rigid transform changes both current rear velocity and pose.
    u0=max(0.,actor_u+omega0*rear_right)
    hold=_number(raw['hold_s'],'hold_s');dt=_number(raw['dt_s'],'dt_s')
    if not 0.<rear_offset<4. or abs(rear_right)>.1 or abs(hold-HOLD_S)>1e-12 or abs(dt-DT_S)>1e-12:
        raise ValueError('Unsupported rear-offset or frozen offline prefix clock')
    command=raw['command']
    steer=_number(command['steer'],'steer')
    throttle=_number(command['throttle'],'throttle');brake=_number(command['brake'],'brake')
    if not -1.<=steer<=1. or not 0.<=throttle<=1. or not 0.<=brake<=1. or throttle*brake>0.:
        raise ValueError('Invalid held normalized command')
    physics=raw['physics'];wheelbase=_number(physics['wheelbase_m'],'wheelbase')
    maximum=_number(physics['maximum_steer_angle_rad'],'maximum_steer_angle_rad')
    curve=sorted([[_number(p[0],'curve_speed'),_number(p[1],'curve_scale')]
                  for p in physics['steering_curve_kmh']])
    if (wheelbase<=1. or not 0.<maximum<math.pi/2.
        or any(x<0. or y<=0. for x,y in curve)
        or any(b[0]<=a[0] for a,b in zip(curve,curve[1:]))):
        raise ValueError('Invalid own steering physics')
    def curvature(speed):
        scale=float(np.interp(max(0.,speed)*3.6,[p[0] for p in curve],[p[1] for p in curve])) if curve else 1.
        return math.tan(steer*maximum*scale)/wheelbase
    residual0=actor_v-omega0*rear_offset
    current_curvature=omega0/u0 if u0>1e-9 else 0.
    # A lower braking scenario also covers retained deceleration immediately
    # after an earlier full-brake action. These settings are scenarios only.
    profiles=_longitudinal_profiles(raw)
    times=np.arange(int(round(hold/dt))+1,dtype=float)*dt
    branches=[]
    for label,acceleration in profiles:
        for transition_model,transition in [('linear',v) for v in YAW_TRANSITIONS_S]+[('hold_then_command',.05),('hold_then_command',.2)]:
            for residual_mode in ('held','linear_decay'):
                rear=np.array([-rear_right,-rear_offset]);theta=0.
                poses=[[0.,0.,0.]];rear_poses=[[-rear_right,-rear_offset,0.]]
                yaw_rates=[current_curvature*u0 if transition>0. else curvature(u0)*u0]
                velocities=[[u0,residual0]]
                for start,end in zip(times[:-1],times[1:]):
                    middle=.5*(start+end);h=float(end-start)
                    u=max(0.,u0+acceleration*middle)
                    desired=curvature(u)*u
                    alpha=(1. if transition==0. else min(1.,middle/transition)) if transition_model=='linear' else float(middle>=transition)
                    omega=(1.-alpha)*(current_curvature*u)+alpha*desired
                    residual=residual0*(1. if residual_mode=='held' else max(0.,1.-middle/hold))
                    middle_theta=theta+.5*h*omega
                    forward=np.array([math.sin(middle_theta),math.cos(middle_theta)])
                    right=np.array([math.cos(middle_theta),-math.sin(middle_theta)])
                    rear=rear+h*(u*forward+residual*right)
                    theta+=h*omega
                    center=(rear+rear_offset*np.array([math.sin(theta),math.cos(theta)])+
                            rear_right*np.array([math.cos(theta),-math.sin(theta)]))
                    poses.append([float(center[0]),float(center[1]),float(theta)])
                    rear_poses.append([float(rear[0]),float(rear[1]),float(theta)])
                    yaw_rates.append(float(omega));velocities.append([float(u),float(residual)])
                branches.append(dict(profile=label,acceleration_mps2=acceleration,
                    transition_s=transition,transition_model=transition_model+'_measured_current_curvature_to_command_curvature_times_rear_forward_speed',
                    residual_mode=residual_mode,times_s=times.tolist(),local_poses=poses,
                    rear_local_poses=rear_poses,yaw_rate_rad_s=yaw_rates,
                    rear_body_velocity_mps=velocities))
    return dict(contract=MODEL_CONTRACT,request=raw,
        input_sha256=hashlib.sha256(json.dumps(raw,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest(),
        initial_rear_right_residual_mps=residual0,
        initial_rear_forward_mps=u0,
        initial_current_curvature_inv_m=current_curvature,
        delayed_state_model='current_curvature_times_branch_forward_speed; zero numerical forward speed uses zero delayed yawrate',
        coordinate_convention='actor_origin_right_positive_forward_body_yaw_rad',
        rear_offset_scope=raw.get('rear_offset_scope','caller_declared_not_independently_measured'),
        residual_envelope=dict(maximum_offset_m=ERROR_ENDPOINT_M,growth='linear_from_zero_over_hold',
            hold_s=HOLD_S,axes='actor_origin_local_right_forward'),
        calibration=dict(source='pre_P18_P17_46_interval_body_support_calibration',
            required_endpoint_error_m=.03085211579075169,fixed_endpoint_error_m=ERROR_ENDPOINT_M,
            source_sha256=CALIBRATION_SHA256,fixed_before_native_revision='p18'),
        physical_scope='explicit_engineering_branches_not_a_dynamics_or_reachable_set_guarantee',
        branches=branches)


def json_sha256(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _xyz(value):
    result=np.array([float(value.x),float(value.y),float(value.z)])
    if not np.isfinite(result).all():raise ValueError('Nonfinite own vector')
    return result


def _transform(transform):
    p=transform.location;r=transform.rotation
    result=dict(x=float(p.x),y=float(p.y),z=float(p.z),yaw=float(r.yaw),pitch=float(r.pitch),roll=float(r.roll))
    if not np.isfinite(list(result.values())).all():raise ValueError('Nonfinite own transform')
    return result


def _physics(value):
    if not isinstance(value,(list,tuple)) or len(value)!=3:raise ValueError('Installed execution physics required')
    result=dict(wheelbase_m=_number(value[0],'wheelbase'),maximum_steer_angle_rad=_number(value[1],'maximum'),
        steering_curve_kmh=[[_number(p[0],'curve_speed'),_number(p[1],'curve_scale')] for p in value[2]])
    if result['wheelbase_m']<=1. or not 0.<result['maximum_steer_angle_rad']<math.pi/2.:
        raise ValueError('Invalid installed execution physics')
    return result


def _snapshot(actor):
    snapshot=actor.get_world().get_snapshot()
    if type(snapshot.frame) is not int or snapshot.frame<0:raise ValueError('Current world frame required')
    elapsed=_number(snapshot.timestamp.elapsed_seconds,'world elapsed')
    return dict(frame=int(snapshot.frame),elapsed_seconds=elapsed)


def capture_execution_geometry(actor,execution_physics,frame,timestamp):
    """Bind own world-wheel positions to the same-frame full 3D actor basis.

    CARLA0.9.15 reports WheelPhysicsControl.position in WORLD centimetres.
    Installation is separate from prediction; no other actor is inspected.
    """
    if actor is None or type(frame) is not int or frame<0:raise ValueError('Actual installation actor/frame required')
    now=_number(timestamp,'installation timestamp');before=_snapshot(actor)
    if before['frame']!=frame or abs(before['elapsed_seconds']-now)>1e-6:
        raise ValueError('Stale installation snapshot')
    physical=_physics(execution_physics);transform=actor.get_transform();pose=_transform(transform)
    origin=_xyz(transform.location)
    # CARLA0.9.15 build784d9b9f get_up_vector() has an inconsistent sign for
    # tilted transforms. The actual homogeneous transform remains proper.
    matrix=np.asarray(transform.get_matrix(),dtype=float)
    if matrix.shape!=(4,4) or not np.isfinite(matrix).all() or np.max(np.abs(matrix[:3,3]-origin))>1e-7:
        raise ValueError('Invalid same-frame actor transform matrix')
    basis=matrix[:3,[1,0,2]].T
    if np.max(np.abs(basis.dot(basis.T)-np.eye(3)))>1e-5 or abs(abs(np.linalg.det(basis))-1.)>1e-5:
        raise ValueError('Invalid full own actor basis')
    own=actor.get_physics_control();wheels=list(own.wheels)
    if len(wheels)!=4:raise ValueError('Two-pair own wheel geometry required')
    world=np.array([_xyz(w.position)*.01 for w in wheels])
    local=(world-origin).dot(basis.T)
    if not np.isfinite(local).all() or np.max(np.abs(local))>5.:
        raise ValueError('Stale world-wheel or actor-origin coordinates')
    order=np.argsort(local[:,1]);rear_indices=order[:2];front_indices=order[2:]
    rear=local[rear_indices].mean(axis=0);front=local[front_indices].mean(axis=0)
    if (rear[1]>=-.2 or front[1]<=.2 or abs(rear[0])>.05 or abs(front[0])>.05
            or any(local[pair[0],0]*local[pair[1],0]>=0. or np.ptp(local[pair,1])>.05
                   for pair in (rear_indices,front_indices))):
        raise ValueError('Invalid front/rear own axle pairing')
    measured=float(np.linalg.norm(front-rear));difference=measured-physical['wheelbase_m']
    maximum=math.radians(max(float(w.max_steer_angle) for w in wheels))
    curve=[[float(p.x),float(p.y)] for p in own.steering_curve]
    if abs(difference)>.001 or abs(maximum-physical['maximum_steer_angle_rad'])>1e-9 or curve!=physical['steering_curve_kmh']:
        raise ValueError('Own axle physics differs from installed execution physics')
    after=_snapshot(actor)
    if after!=before:raise ValueError('Own geometry capture crossed a simulation frame')
    proof=dict(contract=GEOMETRY_CONTRACT,actor_id=int(actor.id),actor_type=str(actor.type_id),
        capture_frame=frame,capture_timestamp=now,world_snapshot=before,actor_transform=pose,
        actor_basis_right_forward_up=basis.tolist(),
        actor_basis_source='Transform.get_matrix columns right=1 forward=0 up=2',
        wheel_world_m=world.tolist(),wheel_actor_right_forward_up_m=local.tolist(),
        rear_wheel_indices=[int(i) for i in rear_indices],front_wheel_indices=[int(i) for i in front_indices],
        rear_axle_actor_right_forward_up_m=rear.tolist(),front_axle_actor_right_forward_up_m=front.tolist(),
        rear_to_actor_forward_m=float(-rear[1]),rear_to_actor_right_m=float(-rear[0]),
        measured_wheelbase_m=measured,cached_wheelbase_difference_m=difference,wheelbase_check_tolerance_m=.001,
        maximum_steer_angle_rad=maximum,steering_curve_kmh=curve,execution_physics=physical,
        source='own WheelPhysicsControl WORLD centimetres; same-frame actor full3D basis',
        scope='installed own axle geometry; no other actors or map truth used')
    proof['sha256']=json_sha256(proof)
    return proof


def capture_prefix_state(manager,actor,step):
    """Read current own state once, and reuse it only in this exact decision."""
    if actor is None or type(step) is not int or step<0:raise ValueError('Current own actor and decision step required')
    geometry=getattr(manager,'_progressive_execution_geometry',None)
    if not isinstance(geometry,dict) or geometry.get('contract')!=GEOMETRY_CONTRACT:
        raise ValueError('Installed same-actor execution geometry missing')
    body={k:v for k,v in geometry.items() if k!='sha256'}
    if geometry.get('sha256')!=json_sha256(body):raise ValueError('Installed geometry changed')
    physical=_physics(getattr(manager,'_progressive_execution_physics',None));before=_snapshot(actor)
    if (geometry['actor_id']!=int(actor.id) or geometry['actor_type']!=str(actor.type_id)
            or geometry['capture_frame']>before['frame'] or geometry['capture_timestamp']>before['elapsed_seconds']+1e-6
            or geometry['execution_physics']!=physical):
        raise ValueError('Wrong, future or stale execution geometry')
    now=_number(manager._current_timestamp,'planner timestamp')
    world_id=actor.get_world().id
    if type(world_id) is not int or world_id<0:raise ValueError('Current own world identity required')
    key=(int(actor.id),world_id,step,now,before['frame'],geometry['sha256'])
    cached=getattr(manager,'_progressive_execution_prefix_state',None)
    if cached is not None and cached[0]==key:return copy.deepcopy(cached[1])
    transform=actor.get_transform();pose=_transform(transform)
    velocity=_xyz(actor.get_velocity());angular=_xyz(actor.get_angular_velocity())
    prior_throttle=_throttle(actor.get_control().throttle)
    angle=math.radians(pose['yaw']);forward=np.array([math.cos(angle),math.sin(angle)]);right=np.array([-forward[1],forward[0]])
    after=_snapshot(actor)
    if after!=before:raise ValueError('Own prefix state crossed a simulation frame')
    state=dict(contract=STATE_CONTRACT,actor_id=int(actor.id),step=step,timestamp=now,
        world_frame=before['frame'],world_elapsed_seconds=before['elapsed_seconds'],actor_transform=pose,
        velocity_world_mps=velocity.tolist(),angular_velocity_world_deg_s=angular.tolist(),
        prior_applied_throttle=prior_throttle,prior_throttle_source=PRIOR_THROTTLE_SOURCE,
        initial_forward_mps=float(velocity[:2].dot(forward)),initial_actor_right_mps=float(velocity[:2].dot(right)),
        initial_yaw_rate_rad_s=math.radians(float(angular[2])),planar_basis_world_xy=[right.tolist(),forward.tolist()],
        source='same-frame own actor get_velocity and get_angular_velocity world-z deg/s',
        scope='runtime own state; no future yaw differences or other actor state')
    state['sha256']=json_sha256(state)
    result=dict(own_state=state,geometry=copy.deepcopy(geometry))
    manager._progressive_execution_prefix_state=(key,copy.deepcopy(result))
    return result


def execution_prefix_roi(manager,actor,effective_extent,step):
    state=capture_prefix_state(manager,actor,step);own=state['own_state'];geometry=state['geometry']
    extent=np.asarray(effective_extent,dtype=float)
    if extent.shape!=(2,) or not np.isfinite(extent).all() or min(extent)<=0:raise ValueError('Full tracking extent required')
    a=geometry['rear_to_actor_forward_m'];b=geometry['rear_to_actor_right_m'];omega=own['initial_yaw_rate_rad_s']
    u=max(0.,own['initial_forward_mps']+omega*b);residual=own['initial_actor_right_mps']-omega*a
    radius=u*HOLD_S+.5*8.*HOLD_S**2+abs(residual)*HOLD_S+2.*math.hypot(a,b)+float(np.linalg.norm(extent))+ERROR_ENDPOINT_M*math.sqrt(2.)
    return dict(points=[[-radius,-radius],[-radius,radius],[radius,-radius],[radius,radius]],
        bounds=[[-radius,-radius],[radius,radius]],bound_radius_m=radius,
        method='rear_arc_length_plus_rigid_offset_and_full_tracking_diagonal_plus_error_square',
        effective_extent=extent.tolist(),own_state=own,geometry=geometry,
        scope='conservative actual-prefix ROI support only; no new perception targets or prediction sources')


def convex_hull(points):
    points=sorted(set(map(tuple,np.asarray(points,dtype=float))))
    def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    lower=[];upper=[]
    for point in points:
        while len(lower)>=2 and cross(lower[-2],lower[-1],point)<=0.:lower.pop()
        lower.append(point)
    for point in reversed(points):
        while len(upper)>=2 and cross(upper[-2],upper[-1],point)<=0.:upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1]+upper[:-1],dtype=float)


def bank_body_hulls(model,extent,expected_nodes=41):
    extent=np.asarray(extent,dtype=float)
    if extent.shape!=(2,) or not np.isfinite(extent).all() or min(extent)<=0:raise ValueError('Complete body extent required')
    branches=model['branches']
    if len(branches)!=expected_branch_count(model):
        raise ValueError('Incomplete longitudinal response bank')
    times=np.asarray(branches[0]['times_s']);hulls=[];corners=[];centers=[]
    if len(times)!=expected_nodes or np.max(np.abs(times-np.arange(expected_nodes)*DT_S))>1e-12:
        raise ValueError('Complete longitudinal response bank and prefix clock required')
    for index,t in enumerate(times):
        poses=np.array([b['local_poses'][index] for b in branches],dtype=float)
        if not np.isfinite(poses).all() or any(b['times_s'][index]!=float(t) for b in branches):raise ValueError('Invalid bank body poses')
        forward=np.column_stack((np.sin(poses[:,2]),np.cos(poses[:,2])));right=np.column_stack((forward[:,1],-forward[:,0]))
        points=np.array([p[:2]+a*extent[0]*f+b*extent[1]*r for p,f,r in zip(poses,forward,right)
            for a,b in ((-1,-1),(-1,1),(1,-1),(1,1))])
        error=ERROR_ENDPOINT_M*float(t)/HOLD_S
        expanded=np.array([point+np.array([x,y]) for point in points for x,y in ((-error,-error),(-error,error),(error,-error),(error,error))])
        hulls.append(convex_hull(expanded));corners.append(points);centers.append(poses[:,:2])
    return times,hulls,corners,centers


def _world(points,own):
    pose=own['actor_transform'];basis=np.asarray(own['planar_basis_world_xy'])
    return np.asarray(points).dot(basis)+np.array([pose['x'],pose['y']])


def hull_grid(polygon,exact_points):
    low=np.ceil(polygon.min(axis=0)/GRID_SPACING_M).astype(np.int64);high=np.floor(polygon.max(axis=0)/GRID_SPACING_M).astype(np.int64)
    xs=np.arange(low[0],high[0]+1,dtype=np.int64)*GRID_SPACING_M;ys=np.arange(low[1],high[1]+1,dtype=np.int64)*GRID_SPACING_M
    grid=np.column_stack((np.repeat(xs,len(ys)),np.tile(ys,len(xs))));inside=np.ones(len(grid),dtype=bool)
    for a,b in zip(polygon,np.roll(polygon,-1,axis=0)):
        delta=b-a;relative=grid-a;inside&=(delta[0]*relative[:,1]-delta[1]*relative[:,0]>=0.)
    grid=grid[inside];queries=[];seen=set()
    def add(point):
        if tuple(point) not in seen:seen.add(tuple(point));queries.append(point)
    for point in exact_points:add(point)
    for a,b in zip(polygon,np.roll(polygon,-1,axis=0)):
        for point in np.linspace(a,b,max(1,int(math.ceil(np.linalg.norm(b-a)/GRID_SPACING_M)))+1):add(point)
    exact_count=len(queries)
    for point in grid:add(point)
    return grid,np.asarray(queries),dict(world_index_range=[int(low[0]),int(high[0]),int(low[1]),int(high[1])],
        exact_corner_center_and_hull_edge_query_points=exact_count)


def _road(manager,actor,model,physical_extent,own):
    times,hulls,corners,centers=bank_body_hulls(model,physical_extent)
    return _sample_road_hulls(manager,actor,times,hulls,corners,centers,physical_extent,own)


def _sample_road_hulls(manager,actor,times,hulls,corners,centers,physical_extent,own,
        contract='sampled_causal_bank_body_hull_driving_surface_v1',
        scope='41 discrete physical bank hulls plus linearly growing local error square; sampled road, not continuous polygon containment'):
    """Shared exact sampler; the caller supplies declared hulls and scope."""
    world_hulls=[convex_hull(_world(p,own)) for p in hulls]
    world=actor.get_world();world_id=world.id
    if type(world_id) is not int or world_id<0:raise ValueError('Current road world identity required')
    now=world.get_snapshot()
    if (int(actor.id)!=own['actor_id'] or now.frame!=own['world_frame']
            or abs(float(now.timestamp.elapsed_seconds)-own['world_elapsed_seconds'])>1e-6
            or float(manager._current_timestamp)!=own['timestamp']
            or _transform(actor.get_transform())!=own['actor_transform']):
        raise ValueError('Road context actor pose or decision clock is stale')
    context=getattr(manager,'_road_validation_context',None)
    if context is None:
        raw=world.get_map();map_source='actor_world_map_fallback'
    else:
        if (not isinstance(context,tuple) or len(context)!=2
                or _transform(context[1])!=own['actor_transform']):
            raise ValueError('Road context does not match the current actor pose')
        raw=context[0];map_source='manager_road_validation_context'
    adapter=_adapter(_native_road);cls=adapter['map_class']
    while type(raw) is cls:
        if raw.manager is not manager:raise ValueError('Wrong prefix resolver owner')
        raw=raw.road_map
    # CARLA may return distinct Python wrappers for one cached C++ Map.
    # The manager already binds one stable map to this synchronous pose.
    # Strong references prevent object-id reuse; a world change must rebind
    # the map rather than silently treating an old context as a new episode.
    binding=getattr(manager,'_progressive_execution_prefix_map_binding',None)
    if binding is not None and binding[0] is raw and binding[1]!=world_id:
        raise ValueError('Bound road map belongs to another simulation world')
    manager._progressive_execution_prefix_map_binding=(raw,world_id)
    key=(raw,world_id,int(actor.id),own['world_frame'],own['timestamp'],tuple(own['actor_transform'].values()),cls,
        cls.__init__.__code__,cls.get_waypoint.__code__,cls.get_waypoint.__defaults__)
    cached=getattr(manager,'_progressive_execution_prefix_road_cache',None)
    if cached is None or cached[0]!=key:
        cached=(key,dict(points={},hulls={}))
        manager._progressive_execution_prefix_road_cache=cached
    cache=cached[1];counter=_RawCounter(raw);resolver=cls(manager,counter)
    proof=dict(contract=contract,ok=False,reason='unvalidated',
        physical_extent=list(physical_extent),times_s=times.tolist(),local_hulls=[p.tolist() for p in hulls],
        local_hulls_sha256=[array_sha256(p) for p in hulls],world_hulls=[p.tolist() for p in world_hulls],
        world_hulls_sha256=[array_sha256(p) for p in world_hulls],grid_spacing_m=GRID_SPACING_M,
        maximum_edge_spacing_m=GRID_SPACING_M,maximum_road_z_error_m=MAX_ROAD_Z_ERROR_M,
        grid_layout='fixed_world_xy_lattice_inside_bank_hull_plus_exact_corners_centers_and_edges_v1',
        world_grid_origin_xy=[0.,0.],inside_rule='all CCW hull edge cross products >=0; no tolerance',
        resolver=dict(kind='pinned_legal_neighbour_LaneFootprintMap',class_source_sha256=LANE_FOOTPRINT_MAP_SOURCE_SHA256,
            runtime_code_identity_checked=True,context_unchanged=True,one_resolver_layer=True,
            cache_context=dict(contract=ROAD_CONTEXT_CACHE_CONTRACT,source=map_source,world_id=world_id,
                actor_id=int(actor.id),world_frame=own['world_frame'],planner_timestamp=own['timestamp'],
                world_elapsed_seconds=own['world_elapsed_seconds'],pose_matches=True)),
        poses_planned=len(times),poses_checked=0,planned_grid_points=None,planned_query_points=None,
        planned_grid_materialized=False,materialized_grid_points=0,materialized_query_points=0,
        body_checks=[],query_requests=0,query_cache_hits=0,hull_cache_hits=0,resolver_calls=0,actual_raw_map_queries=0,failure=None,
        scope=scope)
    for index,(t,polygon) in enumerate(zip(times,world_hulls)):
        exact=_world(np.vstack((corners[index],centers[index])),own)
        hull_key=(array_sha256(polygon),array_sha256(exact))
        if hull_key in cache['hulls']:
            body=copy.deepcopy(cache['hulls'][hull_key]);body['hull_cache_hit']=True
            body['query_cache_hits']=body['query_requests'];body['resolver_calls']=0;body['actual_raw_map_queries']=0
            proof['hull_cache_hits']+=1
        else:
            grid,queries,metadata=hull_grid(polygon,exact)
            body=dict(ok=False,hull_cache_hit=False,grid_points=len(grid),grid_sha256=array_sha256(grid),
                exact_points_sha256=array_sha256(exact),query_points=len(queries),query_points_sha256=array_sha256(queries),
                query_requests=0,query_cache_hits=0,resolver_calls=0,actual_raw_map_queries=0,
                driving_queries=0,maximum_z_error_m=0.,failure=None,**metadata)
            for query_index,point in enumerate(queries):
                result,hit,calls=_lookup(manager,resolver,counter,cache['points'],point,own['actor_transform']['z'])
                body['query_requests']+=1;body['query_cache_hits']+=int(hit)
                body['resolver_calls']+=int(not hit);body['actual_raw_map_queries']+=calls
                body['driving_queries']+=int(result['driving'])
                if result['z_error_m'] is not None:body['maximum_z_error_m']=max(body['maximum_z_error_m'],result['z_error_m'])
                reason=('outside_driving_surface' if not result['driving'] else
                    'wrong_driving_surface_elevation' if result['z_error_m']>MAX_ROAD_Z_ERROR_M else None)
                if reason:
                    body['failure']=dict(reason=reason,query_index=query_index,world_xy=point.tolist(),lookup=result);break
            body['ok']=body['failure'] is None and body['query_requests']==len(queries)
            cache['hulls'][hull_key]=copy.deepcopy(body)
        body.update(index=index,time_s=float(t));proof['body_checks'].append(body);proof['poses_checked']+=1
        proof['materialized_grid_points']+=body['grid_points'];proof['materialized_query_points']+=body['query_points']
        for name in ('query_requests','query_cache_hits','resolver_calls','actual_raw_map_queries'):proof[name]+=body[name]
        if not body['ok']:
            proof['failure']=dict(pose_index=index,time_s=float(t),**body['failure']);break
    proof['ok']=proof['failure'] is None and proof['poses_checked']==len(times)
    if proof['ok']:
        proof.update(planned_grid_materialized=True,planned_grid_points=proof['materialized_grid_points'],planned_query_points=proof['materialized_query_points'])
    proof['reason']='all_sampled_causal_bank_hulls_driving' if proof['ok'] else proof['failure']['reason']
    return proof


def certify_execution_prefix(manager,candidate,actor,effective_extent,control,step):
    """Prepare same-command causal bank and sampled road; caller adds contact.

    The caller retains all existing 2 s contact/road/physical-surface gates and
    combines this road, independent prefix contact and ROI support with AND.
    """
    proof=dict(contract=CONTRACT,model=None,road=None,control=copy.deepcopy(control),own_state=None,geometry=None)
    try:
        state=capture_prefix_state(manager,actor,step);own=state['own_state'];geometry=state['geometry']
        proof.update(own_state=own,geometry=geometry)
        physical=np.asarray(manager._ego_extent(),dtype=float);effective=np.asarray(effective_extent,dtype=float)
        if physical.shape!=(2,) or effective.shape!=(2,) or not np.isfinite(physical).all() or not np.isfinite(effective).all() or min(physical)<=0 or np.any(effective<physical):
            raise ValueError('Complete physical and tracking extents required')
        kind=control['kind'];physics=_physics(manager._progressive_execution_physics)
        if kind=='prepared_L2_GEOMETRIC_ACCEL_V2':
            request=control['request'];result=compute_control(request)
            if (request['step']!=step or request['selected_step']!=step or request['physics']!=physics
                    or request['ego_speed_mps']!=manager._current_ego_speed or request['target_speed_mps']!=candidate.command_speed
                    or request['geometry']!=candidate.path.points.tolist() or result!=control['result']):
                raise ValueError('Prepared moving command differs from actual selected execution request')
            command={k:result[k] for k in ('steer','throttle','brake')}
        elif kind=='exact_brake':
            command=control['command']
            backup=getattr(candidate,'backup_control',None)
            if (command.get('throttle')!=0. or command.get('brake')!=1. or backup is None
                    or command!=dict(steer=backup['steer'],throttle=0.,brake=1.)):
                raise ValueError('Emergency prefix must match exact held-steer full brake')
        elif kind=='NAV_longitudinal_domain':
            if (control.get('domain')!=dict(throttle=[0,1],brake=[0,1],simultaneous=False)
                    or control.get('longitudinal_profiles')!=[-13,0,8] or control.get('steer')!=manager._nominal_steer):
                raise ValueError('NAV prefix requires known actual steer and complete longitudinal domain')
            command=dict(steer=control['steer'],throttle=0.,brake=0.)
        else:raise ValueError('Unrecognised prefix command contract')
        request={k:own[k] for k in ('initial_forward_mps','initial_actor_right_mps','initial_yaw_rate_rad_s','prior_applied_throttle')}
        request.update(rear_to_actor_forward_m=geometry['rear_to_actor_forward_m'],rear_to_actor_right_m=geometry['rear_to_actor_right_m'],
            rear_offset_scope='installed_same_actor_world_wheel_capture',command=command,physics=physics,hold_s=HOLD_S,dt_s=DT_S,
            command_kind=kind,own_state_sha256=own['sha256'],geometry_sha256=geometry['sha256'])
        if kind=='NAV_longitudinal_domain':request['longitudinal_profiles']=[-13.,0.,8.]
        model=generate_prefixes(request);proof['model']=model
        proof['road']=_road(manager,actor,model,physical,own)
    except (ValueError,TypeError,AttributeError,KeyError,RuntimeError,OSError) as error:
        proof['road']=dict(ok=False,reason='execution_prefix_unavailable',detail=str(error))
    return proof

