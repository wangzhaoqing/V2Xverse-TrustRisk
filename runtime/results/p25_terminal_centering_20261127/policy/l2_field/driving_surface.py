"""Physical Driving coverage with bounded initial tracking-margin recovery.

This is a hard surface check, separate from native lane/straddling semantics
and the narrow junction exception. It samples poses and whole-body grids;
it does not claim continuous polygon containment between those samples.
"""
import copy
import math

import numpy as np

from team_code.trustrisk.road_policy import validate_road as _native_road
from .contact import _model
from .road_horizon import execution_road_prefix, array_sha256
from .junction_road import _adapter, LANE_FOOTPRINT_MAP_SOURCE_SHA256


CONTRACT='sampled_physical_body_with_initial_tracking_margin_recovery_v2'
BODY_CONTRACT='sampled_body_driving_surface_v2'
RECOVERY_CONTAINMENT_TOLERANCE_M=1e-10
GRID_SPACING_M=.1
POSE_SPACING_M=.1
PROFILE_SPACING_S=.05
MAX_ROAD_Z_ERROR_M=.5
GRID_LAYOUT='fixed_world_xy_lattice_plus_exact_body_boundary_v1'
GRID_INSIDE_RULE='abs((point-center).heading)<=half_length and abs((point-center).right)<=half_width; no tolerance'


def _pose_plan(candidate,dt,extent):
    model=_model(candidate,dt,extent)
    prefix,horizon=execution_road_prefix(candidate,dt)
    maximum=float(horizon['maximum_progress_m'])
    if abs(max(max(p) for p in model['progress'])-maximum)>1e-8:
        raise ValueError('Driving and contact progress models differ')
    poses=[];sources=[];seen={}
    def add(point,angle,source):
        key=(float(point[0]),float(point[1]),float(angle))
        if key in seen:
            index=seen[key]
            if source not in sources[index]:sources[index].append(source)
        else:
            seen[key]=len(poses);poses.append(key);sources.append([source])
    add([0.,0.],0.,'actual_origin_yaw_zero')
    geometry=model['geometry'];arc=model['arc']
    if len(geometry)>1:
        for i,angle in enumerate(model['geometric_angles']):
            low=float(arc[i]);high=min(maximum,float(arc[i+1]))
            if low>maximum:break
            count=max(1,int(math.ceil(max(0.,high-low)/POSE_SPACING_M)))
            for station in np.linspace(low,high,count+1):
                point=[np.interp(station,arc,geometry[:,j]) for j in (0,1)]
                add(point,angle,'geometry_segment_'+str(i))
    times=np.linspace(0.,2.,int(round(2./PROFILE_SPACING_S))+1)
    for role,nodes,angles in zip(('nominal','slow','fast'),model['nodes'],model['angles']):
        for t in times:
            point=[np.interp(t,model['knots'],nodes[:,j]) for j in (0,1)]
            add(point,np.interp(t,model['knots'],angles),role+'_contact_clock')
    return model,prefix,horizon,np.asarray(poses,dtype=float),sources


def _body_grid(center,heading,extent):
    """Exact body boundary plus world-fixed interior lattice (no quantization).

    Interior coordinates are integer multiples of the fixed world spacing,
    filtered by the exact oriented-rectangle inequality. An arbitrary query
    is never rounded to a nearby lattice point. Edges retain their own exact
    coordinates and <=.1 m spacing, including all four physical corners.
    """
    length,width=extent
    nx=max(1,int(math.ceil(2.*length/GRID_SPACING_M)))+1
    ny=max(1,int(math.ceil(2.*width/GRID_SPACING_M)))+1
    right=np.array([-heading[1],heading[0]])
    corners=np.asarray([center+a*length*heading+b*width*right
                        for a,b in ((-1,-1),(-1,1),(1,-1),(1,1))])
    low=np.ceil(corners.min(axis=0)/GRID_SPACING_M).astype(np.int64)
    high=np.floor(corners.max(axis=0)/GRID_SPACING_M).astype(np.int64)
    xs=np.arange(low[0],high[0]+1,dtype=np.int64)*GRID_SPACING_M
    ys=np.arange(low[1],high[1]+1,dtype=np.int64)*GRID_SPACING_M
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
    metadata=dict(grid_shape=[len(xs),len(ys)],
        world_index_range=[int(low[0]),int(high[0]),int(low[1]),int(high[1])],
        boundary_query_points=len(boundary))
    return grid,queries,metadata


class _RawCounter:
    def __init__(self,road_map):self.road_map=road_map;self.calls=0
    def get_waypoint(self,*args,**kwargs):
        self.calls+=1
        return self.road_map.get_waypoint(*args,**kwargs)


def _lookup(manager,resolver,counter,cache,point,z):
    key=(float(point[0]),float(point[1]))
    if key in cache:return cache[key],True,0
    before=counter.calls
    location=manager._make_carla_location(key[0],key[1],z)
    wp=resolver.get_waypoint(location,project_to_road=False)
    driving=wp is not None and manager._lane_type_is_driving(wp)
    result=dict(driving=bool(driving),waypoint=None,z_error_m=None)
    if wp is not None:
        wz=float(wp.transform.location.z)
        if not np.isfinite(wz):raise ValueError('Nonfinite Driving surface elevation')
        result.update(z_error_m=abs(wz-z),waypoint=dict(road_id=int(wp.road_id),
            section_id=int(wp.section_id),lane_id=int(wp.lane_id),lane_type=str(wp.lane_type),
            is_junction=bool(wp.is_junction),z=wz))
    cache[key]=result
    return result,False,counter.calls-before


def _check_body_queries(manager,resolver,counter,cache,queries,z):
    """Batch contiguous known-positive hits without changing query order.

    The original exact point cache is the only source of a hit. We stop each
    run before its first unknown or failed point; an unknown still invokes
    the original lookup in order. In particular, a failure never causes any
    later point to be inspected or queried. Coordinates and cache semantics
    are unchanged; only positive-hit accounting is aggregated per run.
    """
    index=0;size=len(queries);hits=0;misses=0;raw_calls=0;driving=0;maximum=0.;failure=None
    get=cache.get
    while index<size:
        start=index;run_maximum=maximum
        while index<size:
            point=queries[index]
            result=get((float(point[0]),float(point[1])))
            if result is None or not result['driving']:break
            error=result['z_error_m']
            if error is None or error>MAX_ROAD_Z_ERROR_M:break
            if error>run_maximum:run_maximum=error
            index+=1
        count=index-start
        if count:
            hits+=count;driving+=count;maximum=run_maximum
        if index==size:break

        # This point is the first non-positive-cached point in original
        # order. _lookup retains the scalar miss/negative path verbatim.
        point=queries[index]
        result,hit,calls=_lookup(manager,resolver,counter,cache,point,z)
        hits+=int(hit);misses+=int(not hit);raw_calls+=calls
        driving+=int(result['driving'])
        if result['z_error_m'] is not None:maximum=max(maximum,result['z_error_m'])
        reason=('outside_driving_surface' if not result['driving'] else
                'wrong_driving_surface_elevation' if result['z_error_m']>MAX_ROAD_Z_ERROR_M else None)
        if reason:
            failure=dict(reason=reason,query_index=index,world_xy=point.tolist(),lookup=result)
            index+=1
            break
        index+=1
    return dict(query_requests=index,query_cache_hits=hits,resolver_calls=misses,
        actual_raw_map_queries=raw_calls,driving_queries=driving,
        maximum_z_error_m=maximum,failure=failure)


def _certify_body_surface(manager,candidate,actor,extent,extent_role):
    """Return sampled whole-body Driving evidence; no manager context mutation.

    ``extent`` is exactly the requested physical or tracking-effective body.
    No native allowance is subtracted and no new padding is introduced.
    """
    proof=dict(contract=BODY_CONTRACT,extent_role=extent_role,ok=False,reason='unvalidated',horizon_s=2.,dt=float(manager.planner_dt),
        grid_spacing_m=GRID_SPACING_M,pose_spacing_m=POSE_SPACING_M,profile_spacing_s=PROFILE_SPACING_S,
        grid_layout=GRID_LAYOUT,world_grid_origin_xy=[0.,0.],inside_rule=GRID_INSIDE_RULE,
        maximum_road_z_error_m=MAX_ROAD_Z_ERROR_M,
        heading_source='contact_model_geometry_and_profile_angles',
        scope='discrete complete-prefix poses and whole checked-body grids; not continuous polygon containment')
    try:
        if actor is None:raise ValueError('Current own actor required for Driving surface')
        extent=np.asarray(extent,dtype=float)
        if extent.shape!=(2,) or not np.isfinite(extent).all() or min(extent)<=0.:
            raise ValueError('Full finite positive checked extent required')
        model,prefix,horizon,poses,sources=_pose_plan(candidate,float(manager.planner_dt),extent)
        original=getattr(manager,'_road_validation_context',None)
        road_map,transform=(actor.get_world().get_map(),actor.get_transform()) if original is None else original
        adapter=_adapter(_native_road);map_class=adapter['map_class']
        # Existing known contexts may already carry the same pinned resolver.
        # Reuse its underlying map, never nest another resolver around it.
        while type(road_map) is map_class:
            if road_map.manager is not manager:raise ValueError('Wrong owner in Driving map resolver')
            road_map=road_map.road_map
        f=transform.get_forward_vector();r=transform.get_right_vector();p=transform.location
        world_basis=np.asarray([[r.x,r.y],[f.x,f.y]],dtype=float)
        pose_values=(float(p.x),float(p.y),float(p.z),float(r.x),float(r.y),float(f.x),float(f.y))
        if not np.isfinite(pose_values).all():raise ValueError('Invalid own Driving surface pose')
        now=float(manager._current_timestamp)
        if not np.isfinite(now):raise ValueError('Invalid synchronous Driving surface clock')
        key=(road_map,now,pose_values,map_class,map_class.__init__.__code__,
             map_class.get_waypoint.__code__,map_class.get_waypoint.__defaults__)
        state=getattr(manager,'_progressive_driving_surface_cache',None)
        if state is None or state[0]!=key:
            state=(key,dict(points={},bodies={}))
            manager._progressive_driving_surface_cache=state
        cache=state[1];counter=_RawCounter(road_map);resolver=map_class(manager,counter)
        proof.update(input_sha256=horizon['input_sha256'],checked_extent=extent.tolist(),
            geometry=model['geometry'].tolist(),geometry_sha256=array_sha256(model['geometry']),
            road_prefix=prefix.tolist(),road_prefix_sha256=array_sha256(prefix),
            maximum_progress_m=horizon['maximum_progress_m'],profile_progress_m=horizon['profile_progress_m'],
            local_poses=poses.tolist(),local_poses_sha256=array_sha256(poses),pose_sources=sources,
            own_pose_basis=list(pose_values),timestamp=now,
            resolver=dict(kind='pinned_legal_neighbour_LaneFootprintMap',
                class_source_sha256=LANE_FOOTPRINT_MAP_SOURCE_SHA256,runtime_code_identity_checked=True,
                context_unchanged=True,one_resolver_layer=True),
            poses_planned=len(poses),planned_grid_points=None,planned_query_points=None,
            planned_grid_materialized=False,materialized_grid_points=0,materialized_query_points=0,
            body_checks=[],query_requests=0,query_cache_hits=0,body_cache_hits=0,
            resolver_calls=0,actual_raw_map_queries=0,failure=None)
        for index,local_pose in enumerate(poses):
            body_key=(tuple(extent),tuple(local_pose))
            if body_key in cache['bodies']:
                body=copy.deepcopy(cache['bodies'][body_key]);body['body_cache_hit']=True
                body['query_cache_hits']=body['query_requests'];body['resolver_calls']=0;body['actual_raw_map_queries']=0
                proof['body_cache_hits']+=1
            else:
                center=np.asarray(manager._local_to_world(local_pose[None,:2],transform)[0],dtype=float)
                local_direction=np.array([math.sin(local_pose[2]),math.cos(local_pose[2])])
                heading=local_direction.dot(world_basis);norm=float(np.linalg.norm(heading))
                if norm<.9 or not np.isfinite(norm):raise ValueError('Invalid transformed contact heading')
                heading/=norm
                grid,queries,metadata=_body_grid(center,heading,extent)
                body=dict(ok=False,body_cache_hit=False,world_center=center.tolist(),world_heading=heading.tolist(),
                    grid_points=len(grid),grid_sha256=array_sha256(grid),
                    query_points=len(queries),query_points_sha256=array_sha256(queries),
                    query_requests=0,query_cache_hits=0,resolver_calls=0,actual_raw_map_queries=0,
                    driving_queries=0,maximum_z_error_m=0.,failure=None)
                body.update(metadata)
                body.update(_check_body_queries(manager,resolver,counter,cache['points'],queries,float(p.z)))
                body['ok']=body['failure'] is None and body['query_requests']==len(queries)
                cache['bodies'][body_key]=copy.deepcopy(body)
            body.update(index=index,local_pose=local_pose.tolist(),sources=sources[index])
            proof['body_checks'].append(body)
            proof['materialized_grid_points']+=body['grid_points']
            proof['materialized_query_points']+=body['query_points']
            for name in ('query_requests','query_cache_hits','resolver_calls','actual_raw_map_queries'):
                proof[name]+=body[name]
            if not body['ok']:
                proof['failure']=dict(pose_index=index,**body['failure'])
                break
        proof['poses_checked']=len(proof['body_checks'])
        proof['ok']=proof['failure'] is None and proof['poses_checked']==proof['poses_planned']
        if proof['ok']:
            proof.update(planned_grid_materialized=True,planned_grid_points=proof['materialized_grid_points'],
                         planned_query_points=proof['materialized_query_points'])
        proof['reason']='all_sampled_checked_body_points_driving' if proof['ok'] else proof['failure']['reason']
        if getattr(manager,'_road_validation_context',None) is not original:
            raise ValueError('Driving surface check changed the existing road context')
        return proof
    except (ValueError,TypeError,AttributeError,RuntimeError,OSError) as error:
        proof.update(ok=False,reason='driving_surface_unavailable',detail=str(error))
        return proof


def _initial_margin_recovery(physical,effective):
    """Only the actual origin's failed inflated-ring point may recover."""
    recovery=dict(eligible=False,reason='not_initial_tracking_margin_failure',
        containment_numeric_tolerance_m=RECOVERY_CONTAINMENT_TOLERANCE_M)
    if physical.get('ok') is not True:
        recovery['reason']='physical_body_not_certified';return recovery
    failure=effective.get('failure');checks=effective.get('body_checks',[])
    if (effective.get('reason')!='outside_driving_surface' or not isinstance(failure,dict)
            or failure.get('pose_index')!=0 or not checks or checks[0].get('local_pose')!=[0.,0.,0.]
            or 'actual_origin_yaw_zero' not in checks[0].get('sources',[])):
        return recovery
    body=checks[0];center=np.asarray(body['world_center']);heading=np.asarray(body['world_heading'])
    point=np.asarray(failure['world_xy']);right=np.array([-heading[1],heading[0]])
    coordinates=np.array([np.dot(point-center,heading),np.dot(point-center,right)])
    tolerance=RECOVERY_CONTAINMENT_TOLERANCE_M
    in_physical=bool(np.all(np.abs(coordinates)<=np.asarray(physical['checked_extent'])+tolerance))
    in_effective=bool(np.all(np.abs(coordinates)<=np.asarray(effective['checked_extent'])+tolerance))
    recovery.update(first_failure_pose_index=0,first_failure_query_index=failure['query_index'],
        point_world_xy=point.tolist(),point_origin_body_xy=coordinates.tolist(),
        physical_contains_failure_point=in_physical,tracking_effective_contains_failure_point=in_effective,
        eligible=bool(not in_physical and in_effective),
        reason='initial_tracking_ring_only' if not in_physical and in_effective else 'failure_not_in_tracking_ring')
    return recovery


def certify_driving_surface(manager,candidate,actor,extent):
    """Keep physical-road hard; recover only a pre-existing tracking-ring clip.

    Collision/contact and native road checks remain separate upstream hard
    gates with their full tracking extent. Future-only inflated-body failures
    remain hard failures; no speed, actor or scenario-specific rule is used.
    """
    result=dict(contract=CONTRACT,ok=False,mode='rejected',reason='unvalidated',
        physical=None,tracking_effective=None,recovery=None)
    try:
        physical=np.asarray(manager._ego_extent(),dtype=float)
        effective=np.asarray(extent,dtype=float)
        if (physical.shape!=(2,) or effective.shape!=(2,) or not np.isfinite(physical).all()
                or not np.isfinite(effective).all() or min(physical)<=0. or np.any(effective<physical)):
            raise ValueError('Finite positive physical extent and non-smaller tracking extent required')
        result['physical']=_certify_body_surface(manager,candidate,actor,physical,'physical')
        result['tracking_effective']=_certify_body_surface(manager,candidate,actor,effective,'tracking_effective')
        physical_proof=result['physical'];effective_proof=result['tracking_effective']
        result['recovery']=_initial_margin_recovery(physical_proof,effective_proof)
        if physical_proof['ok'] and effective_proof['ok']:
            result.update(ok=True,mode='effective_complete',reason='physical_and_tracking_effective_body_certified')
        elif result['recovery']['eligible']:
            result.update(ok=True,mode='initial_tracking_margin_recovery',reason='physical_complete_initial_tracking_ring_clip')
        else:
            result['reason']='physical_body_rejected' if not physical_proof['ok'] else 'tracking_effective_body_rejected'
    except (ValueError,TypeError,AttributeError,RuntimeError,OSError) as error:
        result.update(reason='driving_surface_unavailable',detail=str(error))
    return result
