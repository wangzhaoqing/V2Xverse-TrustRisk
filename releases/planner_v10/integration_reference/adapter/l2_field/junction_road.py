"""Sampled junction-surface exception for internal unmarked connector edges.

The pinned native validator still runs every later station and every other
rule. Only its two boundary-rejection sites can consult this guard. An
exception requires the complete sampled body inside Driving lanes of one
junction, no explicit solid/curb marking, and a correctly directed centre
inside the public-route corridor. This is sampled surface evidence, not a
continuous containment proof or general lane-change permission.
"""
import copy
import hashlib
import inspect
import math
import types

import numpy as np

from .road_horizon import array_sha256
from . import bypass as _footprint_module


CONTRACT = 'junction_connector_road_samples_v1'
NATIVE_SOURCE_SHA256 = '97bf5ce23e444591bfa1e30768328cb8e59c7cef9481c2b6619dc8a0f31f4957'
NATIVE_ADAPTER_CONTRACT = 'pinned_native_road_adapter_v2'
KNOWN_WRAPPER_SOURCE_SHA256 = '2c36a3d683d51ef9d6b3e4a2d60cd0135f0f34cb6854ae397b360104f0a34a5b'
LANE_FOOTPRINT_MAP_SOURCE_SHA256 = '75e6dce717f3334650f9729af180a75a284047af144a434178b3be9837fc4aaa'
GRID_SPACING_M = .1
NATIVE_BOUNDARY_ALLOWANCE_M = .05
MAX_ROAD_Z_ERROR_M = .5
PUBLIC_START_BACK_ALLOWANCE_M = 1.
MIN_FORWARD_DOT = .25
_COMPILED = {}
_ADAPTERS = {}


def _kind(value):
    if value is None:
        return 'unknown'
    return str(value).lower().split('.')[-1].replace('_','')


def _lane_key(waypoint):
    return (int(waypoint.road_id),int(waypoint.section_id),int(waypoint.lane_id))


def _junction_id(waypoint):
    if waypoint is None or not bool(waypoint.is_junction):
        raise ValueError('Not a junction waypoint')
    junction=waypoint.get_junction()
    if junction is None:
        raise ValueError('Missing junction identity')
    value=int(junction.id)
    if value<0:
        raise ValueError('Invalid junction identity')
    return value


def _code_shape(code):
    """Executable identity independent of a frozen copy's filename/line number."""
    constants=tuple(_code_shape(v) if isinstance(v,types.CodeType) else v
                    for v in code.co_consts)
    return (code.co_argcount,getattr(code,'co_posonlyargcount',0),code.co_kwonlyargcount,
            code.co_nlocals,code.co_stacksize,code.co_flags,code.co_code,constants,
            code.co_names,code.co_varnames,code.co_freevars,code.co_cellvars)


def _function_matches(actual,expected):
    return (inspect.isfunction(actual) and _code_shape(actual.__code__)==_code_shape(expected.__code__)
            and actual.__defaults__==expected.__defaults__
            and actual.__kwdefaults__==expected.__kwdefaults__)


def _source(function,expected,label):
    source=inspect.getsource(function)
    digest=hashlib.sha256(source.encode()).hexdigest()
    if digest!=expected:
        raise ValueError(label+' source identity mismatch: '+digest)
    return source


def _token(function):
    """Keep live object/code references: an integer id cannot be reused here.

    A cache hit also checks the mutable closure and class-method bindings.
    Replacing a function's code, its closed-over validator or the map class
    invalidates the cache before any road/guard execution.
    """
    if not inspect.isfunction(function):
        raise ValueError('Road validator must be a known Python function')
    cells=tuple(cell.cell_contents for cell in (function.__closure__ or ()))
    closed=tuple((v.__code__,v.__defaults__,v.__kwdefaults__) if inspect.isfunction(v) else None for v in cells)
    map_class=(function.__globals__.get('LaneFootprintMap') if cells
               else _footprint_module.LaneFootprintMap)
    init=getattr(map_class,'__init__',None) if map_class is not None else None
    lookup=getattr(map_class,'get_waypoint',None) if map_class is not None else None
    return (function.__code__,function.__defaults__,function.__kwdefaults__,cells,closed,map_class,
            tuple(sorted(vars(map_class))) if isinstance(map_class,type) else None,
            init,getattr(init,'__code__',None),getattr(init,'__defaults__',None),getattr(init,'__kwdefaults__',None),
            lookup,getattr(lookup,'__code__',None),getattr(lookup,'__defaults__',None),getattr(lookup,'__kwdefaults__',None))


def _compiled(native_validate):
    token=_token(native_validate)
    prior=_COMPILED.get(native_validate)
    if prior is not None and prior[0]==token:
        return prior[1]
    source=_source(native_validate,NATIVE_SOURCE_SHA256,'Native road')
    expected={}
    exec(compile(source,'<pinned_native_road_identity>','exec'),expected)
    if not _function_matches(native_validate,expected['validate_road']):
        raise ValueError('Native road runtime code identity mismatch')
    anchors=[
        ('def validate_road(manager, points, ego):',
         'def _derived_validate_road(manager, points, ego, junction_guard):'),
        ('            if direction < .25:\n',
         '            if direction < .25:\n'
         '                resolved = junction_guard.resolve_origin(location, heading, wp, i)\n'
         '                if resolved is not None:\n'
         '                    wp = resolved\n'
         '                    direction = float(np.dot(heading, forward(wp)))\n'
         '            if direction < .25:\n'),
        ("                    if not allowed:\n                        return dict(ok=False, reason='forbidden_lane_transition', sample=i,\n                                    boundary=info, side=side)",
         "                    if not allowed and not junction_guard(centre, heading, wp, info, i, 'centre_lane_transition', previous, side):\n                        return dict(ok=False, reason='forbidden_lane_transition', sample=i,\n                                    boundary=info, side=side)"),
        ("                    if allowed and valid:\n                        continue\n                    key = (manager._lane_key(station_wp), side)",
         "                    if allowed and valid:\n                        continue\n                    if junction_guard(centre, heading, station_wp, info, i, 'body_boundary', wp, side):\n                        continue\n                    key = (manager._lane_key(station_wp), side)")]
    for old,new in anchors:
        if source.count(old)!=1:
            raise ValueError('Native junction derivation anchor is not unique')
        source=source.replace(old,new)
    namespace=dict(native_validate.__globals__)
    exec(compile(source,'<pinned_junction_road_derivation>','exec'),namespace)
    result=namespace['_derived_validate_road']
    _COMPILED[native_validate]=(token,result)
    return result


def _verified_map_class(map_class,expected_globals):
    """Pin the existing permission-aware resolver without enabling bypass.

    Ordinary L2 and the known adaptive wrapper use this identical class.
    Neither a nearest-lane projection alone nor an unknown substitute class
    is permission to fill a null map query.
    """
    if type(map_class) is not type or map_class.__bases__!=(object,):
        raise ValueError('Known LaneFootprintMap class identity required')
    class_source=_source(map_class,LANE_FOOTPRINT_MAP_SOURCE_SHA256,'LaneFootprintMap')
    expected_class={'__name__':map_class.__module__}
    exec(compile(class_source,'<pinned_lane_footprint_map_identity>','exec'),expected_class)
    expected_class=expected_class['LaneFootprintMap']
    if set(vars(map_class))!=set(vars(expected_class)):
        raise ValueError('LaneFootprintMap runtime class identity mismatch')
    for method in ('__init__','get_waypoint'):
        actual=getattr(map_class,method)
        if (not _function_matches(actual,getattr(expected_class,method))
                or actual.__globals__ is not expected_globals):
            raise ValueError('LaneFootprintMap runtime method identity mismatch: '+method)
    return map_class


def _adapter(native_validate):
    token=_token(native_validate)
    prior=_ADAPTERS.get(native_validate)
    if prior is not None and prior['token']==token:
        return prior
    source=inspect.getsource(native_validate)
    digest=hashlib.sha256(source.encode()).hexdigest()
    if digest==NATIVE_SOURCE_SHA256:
        derived=_compiled(native_validate)
        map_class=_verified_map_class(_footprint_module.LaneFootprintMap,vars(_footprint_module))
        kind='progressive_lane_footprint'
    elif digest==KNOWN_WRAPPER_SOURCE_SHA256:
        if native_validate.__code__.co_freevars!=('road_check',) or len(native_validate.__closure__ or ())!=1:
            raise ValueError('Known road wrapper closure identity mismatch')
        road_check=native_validate.__closure__[0].cell_contents
        derived=_compiled(road_check)
        expected={}
        exec(compile('def _capture(road_check):\n'+source+'    return check_road\n',
                     '<pinned_adaptive_road_identity>','exec'),expected)
        if not _function_matches(native_validate,expected['_capture'](road_check)):
            raise ValueError('Known road wrapper runtime code identity mismatch')
        map_class=_verified_map_class(native_validate.__globals__.get('LaneFootprintMap'),native_validate.__globals__)
        kind='adaptive_bypass_lane_footprint'
    else:
        raise ValueError('Native road source identity mismatch: '+digest)
    metadata=dict(contract=NATIVE_ADAPTER_CONTRACT,kind=kind,native_source_sha256=NATIVE_SOURCE_SHA256,
        wrapper_source_sha256=KNOWN_WRAPPER_SOURCE_SHA256 if kind=='adaptive_bypass_lane_footprint' else None,
        lane_footprint_map_source_sha256=LANE_FOOTPRINT_MAP_SOURCE_SHA256,
        runtime_code_identity_checked=True,wrapper_closed_over_native=True if kind=='adaptive_bypass_lane_footprint' else None,
        guard_map_is_validator_map=False,map_context_kind='LaneFootprintMap',
        context_restored=False)
    record=dict(token=token,derived=derived,map_class=map_class,metadata=metadata)
    _ADAPTERS[native_validate]=record
    return record


class _Guard:
    def __init__(self,manager,actor,reference,connector=None):
        self.manager=manager
        self.connector=connector
        self.origin_association=None
        self.sample_associations=[]
        context=getattr(manager,'_road_validation_context',None)
        if context is None:
            context=(actor.get_world().get_map(),actor.get_transform())
            manager._road_validation_context=context
        self.road_map,self.pose=context
        self.reference=np.asarray(reference,dtype=float)
        if (self.reference.ndim!=2 or self.reference.shape[1]!=2 or len(self.reference)<2
                or not np.isfinite(self.reference).all()):
            raise ValueError('Current finite public route required')
        self.reference_sha256=array_sha256(self.reference)
        world=np.asarray(manager._local_to_world(self.reference,self.pose),dtype=float)
        keep=np.r_[True,np.linalg.norm(np.diff(world,axis=0),axis=1)>1e-8]
        self.world_reference=world[keep]
        if len(self.world_reference)<2:
            raise ValueError('Public route lacks spatial support')
        self.delta=np.diff(self.world_reference,axis=0)
        self.lengths=np.linalg.norm(self.delta,axis=1)
        self.arc=np.r_[0.,np.cumsum(self.lengths)]
        self.extent=np.asarray(manager._ego_extent(),dtype=float)
        if self.extent.shape!=(2,) or not np.isfinite(self.extent).all() or np.min(self.extent)<=0.:
            raise ValueError('Invalid effective body extent')
        f=self.pose.get_forward_vector();r=self.pose.get_right_vector();p=self.pose.location
        key=(self.road_map,getattr(manager,'_current_timestamp',None),
             float(p.x),float(p.y),float(p.z),float(f.x),float(f.y),float(r.x),float(r.y),
             tuple(self.extent),self.reference_sha256)
        prior=getattr(manager,'_junction_surface_body_cache',None)
        if prior is None or prior[0]!=key:
            prior=(key,{})
            manager._junction_surface_body_cache=prior
        self.cache=prior[1]
        self.body_checks=[];self.overrides=[];self.denials=[];self._local_indices={}
        self.cache_hits=0;self.map_queries=0

    def resolve_origin(self,location,heading,raw,sample=0):
        if self.connector is None:
            return None
        match=self.connector.resolve(self.road_map.road_map,location,heading,raw)
        if match is None:
            return None
        waypoint,proof=match
        proof=dict(proof,sample=int(sample),contract='same_junction_published_sample_connector_v1')
        self.sample_associations.append(proof)
        if sample==0:self.origin_association=proof
        return waypoint

    def _lookup(self,point):
        self.map_queries+=1
        location=self.manager._make_carla_location(float(point[0]),float(point[1]),float(self.pose.location.z))
        return self.road_map.get_waypoint(location,project_to_road=False)

    def _route_support(self,center,heading,junction):
        relative=center-self.world_reference[:-1]
        u=np.sum(relative*self.delta,axis=1)/self.lengths**2
        projected=self.world_reference[:-1]+np.clip(u,0.,1.)[:,None]*self.delta
        index=int(np.argmin(np.linalg.norm(projected-center,axis=1)))
        tangent=self.delta[index]/self.lengths[index]
        normal=np.array([-tangent[1],tangent[0]])
        station=float(self.arc[index]+u[index]*self.lengths[index])
        lateral=abs(float(np.dot(center-self.world_reference[index],normal)))
        heading_dot=float(np.dot(heading,tangent))
        wp=self._lookup(projected[index])
        if wp is None or not self.manager._lane_type_is_driving(wp):
            raise ValueError('Public reference is not on Driving surface')
        if _junction_id(wp)!=junction:
            raise ValueError('Public route and body are in different junctions')
        width=float(wp.lane_width)
        if not np.isfinite(width) or width<=0.:
            raise ValueError('Unknown public-route lane width')
        proof=dict(reference_sha256=self.reference_sha256,segment_index=index,
            unclamped_u=float(u[index]),projection_s_m=station,
            lateral_error_m=lateral,allowed_half_lane_width_m=.5*width,
            heading_dot_public=heading_dot,minimum_forward_dot=MIN_FORWARD_DOT,
            start_back_allowance_m=PUBLIC_START_BACK_ALLOWANCE_M,
            route_support_m=float(self.arc[-1]),reference_lane=list(_lane_key(wp)))
        ok=(-PUBLIC_START_BACK_ALLOWANCE_M<=station<=self.arc[-1]+1e-6
            and lateral<=.5*width and heading_dot>=MIN_FORWARD_DOT)
        proof['ok']=bool(ok)
        return proof

    def _body(self,center,heading,junction):
        # road_certificate has removed native's .05 from the effective width;
        # adding it back here covers the full declared tracking width.
        length=float(self.extent[0]);width=float(self.extent[1])+NATIVE_BOUNDARY_ALLOWANCE_M
        body_pose=dict(center=center.tolist(),heading=heading.tolist(),
                       half_length_m=length,half_width_m=width)
        record=dict(accepted=False,junction_id=junction,body_pose=body_pose,
            public_route=self._route_support(center,heading,junction))
        if not record['public_route']['ok']:
            record['reason']='outside_or_opposed_public_route_corridor'
            return record
        center_wp=self._lookup(center)
        if (center_wp is None or not self.manager._lane_type_is_driving(center_wp)
                or _junction_id(center_wp)!=junction):
            raise ValueError('Body centre lacks same-junction Driving support')
        location=self.manager._make_carla_location(float(center[0]),float(center[1]),float(self.pose.location.z))
        resolved=self.resolve_origin(location,heading,center_wp,-1)
        if resolved is not None:
            center_wp=resolved
            record['connector_association']=self.sample_associations[-1]
        f=center_wp.transform.get_forward_vector()
        lane_dot=float(np.dot(heading,[f.x,f.y]))
        record['public_route']['heading_dot_lane']=lane_dot
        if lane_dot<MIN_FORWARD_DOT:
            record['reason']='opposes_driving_lane'
            return record
        nx=max(1,int(math.ceil(2.*length/GRID_SPACING_M)))
        ny=max(1,int(math.ceil(2.*width/GRID_SPACING_M)))
        along=np.linspace(-length,length,nx+1)
        across=np.linspace(-width,width,ny+1)
        right=np.array([-heading[1],heading[0]])
        grid=(center+along[:,None,None]*heading+across[None,:,None]*right).reshape(-1,2)
        record.update(grid_shape=[nx+1,ny+1],grid_points=len(grid),grid_sha256=array_sha256(grid),
            grid_spacing_max_m=max(2.*length/nx,2.*width/ny),
            driving_points=0,same_junction_points=0,explicit_boundary_marking_points=0,
            maximum_road_z_error_m=0.,lane_counts=[])
        counts={};failure=None
        for point in grid:
            wp=self._lookup(point)
            if wp is None or not self.manager._lane_type_is_driving(wp):
                failure='body_leaves_driving_surface_union';break
            record['driving_points']+=1
            if _junction_id(wp)!=junction:
                failure='body_crosses_another_junction_or_nonjunction';break
            record['same_junction_points']+=1
            dz=abs(float(wp.transform.location.z)-float(self.pose.location.z))
            record['maximum_road_z_error_m']=max(record['maximum_road_z_error_m'],dz)
            if dz>MAX_ROAD_Z_ERROR_M:
                failure='body_surface_has_wrong_elevation';break
            for side in ('left','right'):
                marking=getattr(wp,side+'_lane_marking',None)
                if marking is None:
                    failure='unknown_body_lane_marking';break
                kind=_kind(marking.type)
                if 'solid' in kind or kind in ('curb','grass'):
                    record['explicit_boundary_marking_points']+=1
                    failure='explicit_solid_or_curb_not_overridden';break
                if kind not in ('none','broken','brokenbroken','bottsdots'):
                    failure='unknown_body_lane_marking';break
            if failure:break
            lane=_lane_key(wp)
            counts[lane]=counts.get(lane,0)+1
        record['lane_counts']=[dict(road_id=k[0],section_id=k[1],lane_id=k[2],
            junction_id=junction,count=v) for k,v in sorted(counts.items())]
        record['accepted']=failure is None and record['same_junction_points']==len(grid)
        record['reason']=failure or 'whole_sampled_body_in_same_junction_driving_union'
        return record

    def __call__(self,center,heading,waypoint,boundary,sample,cause,other_waypoint,side):
        attempt=dict(sample=int(sample),cause=cause,side=side,boundary_type=_kind(boundary.get('type')))
        if attempt['boundary_type']!='none':
            attempt['reason']='explicit_or_unknown_boundary_not_overridden'
            self.denials.append(attempt)
            return False
        try:
            junction=_junction_id(waypoint)
            if _junction_id(other_waypoint)!=junction:
                raise ValueError('Boundary waypoints are not in the same junction')
            center=np.asarray(center,dtype=float);heading=np.asarray(heading,dtype=float)
            if (center.shape!=(2,) or heading.shape!=(2,) or not np.isfinite(center).all()
                    or not np.isfinite(heading).all() or np.linalg.norm(heading)<.99):
                raise ValueError('Invalid body pose for junction coverage')
            heading=heading/np.linalg.norm(heading)
            key=(tuple(center),tuple(heading),junction)
            if key in self.cache:
                self.cache_hits+=1
                record=self.cache[key]
            else:
                record=self._body(center,heading,junction)
                self.cache[key]=record
            if key not in self._local_indices:
                self._local_indices[key]=len(self.body_checks)
                self.body_checks.append(copy.deepcopy(record))
            attempt.update(junction_id=junction,body_check_index=self._local_indices[key])
            if not record['accepted']:
                attempt['reason']=record['reason'];self.denials.append(attempt)
                return False
            self.overrides.append(attempt)
            return True
        except (ValueError,TypeError,AttributeError,RuntimeError) as error:
            attempt['reason']='junction_guard_unavailable:'+str(error)
            self.denials.append(attempt)
            return False

    def proof(self):
        return dict(native_source_sha256=NATIVE_SOURCE_SHA256,grid_spacing_m=GRID_SPACING_M,
            native_boundary_allowance_m=NATIVE_BOUNDARY_ALLOWANCE_M,
            maximum_road_z_error_allowed_m=MAX_ROAD_Z_ERROR_M,
            reference_sha256=self.reference_sha256,sample_connector_associations=self.sample_associations,body_checks=self.body_checks,
            overrides=self.overrides,denials=self.denials,accepted_boundary_overrides=len(self.overrides),
            actual_map_queries_this_call=self.map_queries,body_cache_hits=self.cache_hits,
            declared_grid_points=sum(r.get('grid_points',0) for r in self.body_checks),
            scope='sampled junction Driving-surface union; not continuous polygon containment')


def validate_road(manager,points,actor,reference,native_validate=None,connector=None):
    """Run derived native road checks with narrow, recorded junction guards."""
    adapter_metadata=None
    try:
        if actor is None:
            raise ValueError('Current ego actor required')
        supplied=np.asarray(points,dtype=float)
        if supplied.ndim!=2 or supplied.shape[1]!=2 or not np.isfinite(supplied).all():
            raise ValueError('Finite Nx2 road execution points required')
        if native_validate is None:
            from team_code.trustrisk.road_policy import validate_road as native_validate
        adapter=_adapter(native_validate)
        adapter_metadata=dict(adapter['metadata'])
        map_class=adapter['map_class']
        # All progressive paths use the existing permission-aware resolver,
        # without installing adaptive-bypass's other candidate/control hooks.
        # The known wrapper is reproduced here once, not called and wrapped
        # again. Guard and derived mother see the exact same map instance.
        context=None
        if map_class is not None:
            context=getattr(manager,'_road_validation_context',None)
            if context is None:
                context=(actor.get_world().get_map(),actor.get_transform())
            manager._road_validation_context=(map_class(manager,context[0]),context[1])
        try:
            guard=_Guard(manager,actor,reference,connector)
            active_context=manager._road_validation_context
            adapter_metadata['guard_map_is_validator_map']=guard.road_map is active_context[0]
            if not adapter_metadata['guard_map_is_validator_map']:
                raise ValueError('Junction guard and native validator map mismatch')
            result=adapter['derived'](manager,points,actor,guard)
            if manager._road_validation_context is not active_context:
                raise ValueError('Road validator context changed during validation')
        finally:
            if map_class is not None:
                manager._road_validation_context=context
                adapter_metadata['context_restored']=manager._road_validation_context is context
            else:
                adapter_metadata['context_restored']=True
        result=dict(result)
        if result.get('ok') and guard.overrides:
            result['reason']='sampled_public_route_and_junction_driving_union'
        result.update(contract=CONTRACT,junction_union=guard.proof(),native_adapter=adapter_metadata,
            input_points_sha256=array_sha256(supplied),
            original_native_metrics_unchanged=True,native_diagnostic_must_be_recorded_separately=True)
        if guard.origin_association is not None:
            result['origin_connector_association']=guard.origin_association
        return result
    except (ValueError,TypeError,AttributeError,OSError) as error:
        result=dict(ok=False,reason='junction_road_validation_unavailable',contract=CONTRACT,
            detail=str(error),original_native_metrics_unchanged=True)
        if adapter_metadata is not None:result['native_adapter']=adapter_metadata
        return result
