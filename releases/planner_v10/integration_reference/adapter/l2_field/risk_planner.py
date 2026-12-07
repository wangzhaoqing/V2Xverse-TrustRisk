"""L2 joint planning with an explicit continuous whole-body contact contract."""
import time
import json
import hashlib
import os
from pathlib import Path

import numpy as np

from .online import Session
from .field import OccupancyField, assemble
from .contact import continuous_contact, CONTRACT
from .lattice import extended_reference, generate, make_candidate
from .backup import executed_braking_rollout
from .tracking import TrackingEnvelope
from .handoff import route_alignment, nominal_execution_candidate, NOMINAL_EXECUTION_SOURCE
from .public_map_reference import extend_terminal_reference
from .corridor import CompleteCorridorPreference
from .road_horizon import execution_road_prefix, array_sha256
from .terminal_centering import centering_cost, recovery_reference, unoccupied_center
from .connector_association import ConnectorAssociation
from .junction_road import validate_road as validate_junction_road
from .execution_control import (compute_control,VERSION as EXECUTION_VERSION,
    HOLD_S,LOOKAHEAD_SECONDS,DEFAULT_LIMITS)


PHYSICAL_BODY_DRIVING_SURFACE_REQUIRED = True
DRIVING_SURFACE_CONTRACT = 'sampled_physical_body_with_initial_tracking_margin_recovery_v2'
ACTUAL_COMMAND_PREFIX_REQUIRED = True
EXECUTION_PREFIX_CONTRACT = 'causal_rear_axle_execution_prefix_v1'
CONTROL_PREVIEW_RANKING_REQUIRED = True
CONTROL_PREVIEW_CONTRACT = 'same_command_road_preview_ranking_v1'
CONTROL_PREVIEW_MAXIMUM_ATTEMPTS = 19
ROUTE_CORRIDOR_REQUIRED = True
ROUTE_CORRIDOR_CONTRACT = 'fixed_public_route_one_hop_body_corridor_v1'


def approach_observations(tracks, lane_center, tangent, lane_width, horizon):
    """Identify an upcoming pedestrian and a stationary vehicle in the same lane."""
    right = np.array([tangent[1], -tangent[0]])
    pedestrian = False
    stopped_vehicle = False
    for track in tracks:
        if track['source'] != 'fused' or track['confidence'] < .5:
            continue
        label = track.get('label')
        if label not in (0, 1):
            continue
        xy = np.asarray(track['xy'], dtype=float)
        relative = xy - lane_center
        forward = relative @ tangent
        within_lane = np.abs(relative @ right) <= .5 * lane_width + track['extent'][1]
        in_approach = (forward > 0.) & (forward <= horizon) & within_lane
        if label == 1 and np.any(in_approach):
            pedestrian = True
        if label == 0 and in_approach[0] and np.linalg.norm(xy[-1]-xy[0]) <= 1.2:
            stopped_vehicle = True
    return pedestrian, stopped_vehicle


def driving_surface_certificate(manager,candidate,actor,extent):
    """Mandatory physical-body proof with explicit initial margin recovery.

    The full effective extent remains the input. The surface module separately
    reads the restored physical extent and records both coverage certificates;
    this conjunction never overrides the existing four road checks.
    """
    from .driving_surface import certify_driving_surface
    return certify_driving_surface(manager,candidate,actor,extent)


def execution_prefix_roi(manager,actor,extent,step):
    from .execution_prefix import execution_prefix_roi as roi
    return roi(manager,actor,extent,step)


def execution_prefix_certificate(manager,candidate,actor,extent,control,step,field):
    from .execution_prefix import certify_execution_prefix
    from .prefix_contact import certify_prefix_contact
    proof=certify_execution_prefix(manager,candidate,actor,extent,control,step)
    proof['contact']=certify_prefix_contact(field,proof['model'],extent)
    return proof


def control_preview_certificate(manager,actor,base_prefix):
    from .control_preview import certify_control_preview
    return certify_control_preview(manager,actor,base_prefix)


def prefix_support_bounds(model,extent):
    """AABB of all model bodies and the declared time-growing error square."""
    envelope=model['residual_envelope']
    maximum=float(envelope['maximum_offset_m']);hold=float(envelope['hold_s'])
    if (maximum!=.04 or hold!=HOLD_S or envelope['growth']!='linear_from_zero_over_hold'
            or envelope['axes']!='actor_origin_local_right_forward'):
        raise ValueError('Unexpected execution-prefix error envelope')
    points=[]
    for branch in model['branches']:
        poses=np.asarray(branch['local_poses'],dtype=float)
        times=np.asarray(branch['times_s'],dtype=float)
        if (poses.shape!=(41,3) or times.shape!=(41,) or not np.isfinite(poses).all()
            or not np.isfinite(times).all() or np.max(np.abs(times-np.arange(41)*.005))>1e-10):
            raise ValueError('Incomplete execution-prefix support')
        forward=np.column_stack((np.sin(poses[:,2]),np.cos(poses[:,2])))
        right=np.column_stack((np.cos(poses[:,2]),-np.sin(poses[:,2])))
        error=maximum*times/hold
        for a in (-1.,1.):
            for b in (-1.,1.):
                corners=poses[:,:2]+a*float(extent[0])*forward+b*float(extent[1])*right
                points.extend((corners-error[:,None],corners+error[:,None]))
    if not points:raise ValueError('Missing execution-prefix branches')
    all_points=np.vstack(points)
    return [all_points.min(axis=0).tolist(),all_points.max(axis=0).tolist()]


def road_certificate(manager,module,candidate,actor,extent=None,connector=None):
    prefix,horizon=execution_road_prefix(candidate,manager.planner_dt)
    physical=manager._ego_extent
    # Native validate_road already adds 0.05 m in every boundary normal.
    # Avoid counting the same tracking width twice. For c=|cos(angle)|<=1,
    # (W+max(0,b-.05))*c+.05 >= (W+b)*c. Longitudinal extent is unchanged.
    used=None
    if extent is not None:
        used=(extent[0],max(physical()[1],extent[1]-.05))
        manager._ego_extent=lambda:used
    try:
        reference=getattr(manager,'_progressive_road_reference',None)
        paths=[prefix,candidate.waypoints]+list(candidate.execution_bounds)+[candidate.path.points]
        native=[dict(module.validate_road(manager,p,actor)) for p in paths]
        derived=[validate_junction_road(manager,p,actor,reference,module.validate_road,connector) for p in paths]
        road,nominal=derived[:2];bounds=derived[2:4]
        road.update(scope=horizon['scope'],road_points_sha256=horizon['road_points_sha256'])
        if used is not None:
            for result in native+derived:
                result.update(tracking_extent_requested=list(extent),execution_extent_used=list(used),
                              native_boundary_allowance_m=.05,tracking_width_not_double_counted=True)
        details=dict(road_points=prefix.tolist(),road_horizon=horizon,
            native_road=native[0],native_nominal_road=native[1],
            native_execution_bounds_road=native[2:4],native_full_geometry_road=native[4],
            full_geometry_road=derived[4])
        return road,bounds,nominal,details
    finally:
        manager._ego_extent=physical


def packed(candidate,contact,road,bounds,nominal,details):
    metrics=getattr(candidate,'metrics',None)
    return dict(path=candidate.name,xy=candidate.waypoints.tolist(),
        geometry=candidate.path.points.tolist(),execution_bounds=[p.tolist() for p in candidate.execution_bounds],
        speed=float(candidate.command_speed),contact=contact,road=road,execution_bounds_road=bounds,
        nominal_road=nominal,
        kinematic_proof=candidate.kinematic_proof,
        native_admissible=None if metrics is None else bool(metrics.admissible_safe),
        native_preferred=None if metrics is None else bool(metrics.preferred_safe),
        native_min_clearance=None if metrics is None or not np.isfinite(metrics.min_clearance) else float(metrics.min_clearance),
        **details)


class RiskSession(Session):
    def __init__(self,agent):
        super().__init__(agent)
        # The execution controller caches its own steering geometry at install.
        # CARLA's reported wheel positions can move with suspension afterward;
        # planning must use the parameters the real controller actually uses.
        self.manager._progressive_execution_physics=agent.infer.controller[0]._ego_steering_physics
        self.manager._progressive_execution_geometry=agent.infer.controller[0]._ego_execution_geometry
        self.manager.progressive_field_plan=self.joint_plan
        self.active=False
        self.last_shift=0.
        self.last_speed=0.
        self._map=None
        self.original_level=None
        self.was_active=False
        self._tracking=None
        self._previous_execution=None
        self._tracking_certificate=None
        self._effective_extent=None
        self._pedestrian_lane_until = -np.inf
        native_commit=self.manager._commit_manoeuvre
        def commit_only_without_field_owner(candidate,*args,**kwargs):
            if self.active:
                # The joint planner owns the actual selected path. A shadow
                # native proposal must not secretly establish a different lock.
                self._deferred_native_commit=None if candidate is None else candidate.name
                return None
            return native_commit(candidate,*args,**kwargs)
        self.manager._commit_manoeuvre=commit_only_without_field_owner

    def take_ownership(self):
        manager=self.manager
        old=bool(manager._lane_change_execution_active() or manager._post_bypass_active)
        if old:
            # Explicit policy ownership transfer, not a claimed completion of
            # the old manoeuvre. No hazard/release counter or metric is changed.
            manager._clear_lane_change_execution(completed=False,aborted=False)
            manager._clear_post_bypass()
        self.active=True
        manager._progressive_path_owner='continuous_contact_joint_planner'
        return old

    @staticmethod
    def pose(actor):
        transform=actor.get_transform()
        return dict(x=transform.location.x,y=transform.location.y,yaw=transform.rotation.yaw)

    def observe_execution(self,actor):
        if actor is None:return
        if getattr(self,'_tracking',None) is None:self._tracking=TrackingEnvelope(self.manager._ego_extent())
        self._tracking.observe(getattr(self,'_previous_execution',None),self.pose(actor),self.manager._current_timestamp)
        self._previous_execution=None
        self._tracking_certificate=self._tracking.certificate(self.manager._current_timestamp)
        self._effective_extent=self._tracking_certificate['effective_extent']

    def fixed_route_corridor(self):
        """Load the installed public route and its pinned map once per session."""
        if getattr(self,'_route_corridor',None) is None:
            from .route_corridor import RouteCorridor
            route_file=os.environ.get('TRUSTRISK_NAV_ROUTE')
            if not route_file:
                raise ValueError('Missing installed public route for the fixed corridor')
            path=Path(route_file)
            route_bytes=path.read_bytes()
            corridor=RouteCorridor(route_bytes,path.with_name('Town05_geometry.xodr').read_bytes())
            self._published_world_route=json.loads(route_bytes)['route']
            self._connector_association=ConnectorAssociation(corridor,self._published_world_route)
            self._route_corridor=corridor
        return self._route_corridor

    def braking_certificate(self,field,actor):
        if self._brake_cache is None:
            manager=self.manager
            brake=manager._progressive_emergency_candidate
            if brake is None:
                brake=executed_braking_rollout(manager,self.module,actor)
                manager._progressive_emergency_candidate=brake
            contact=continuous_contact(field,brake,manager.planner_dt,self._effective_extent)
            road,bounds,nominal,details=road_certificate(
                manager,self.module,brake,actor,self._effective_extent,self._connector_association)
            details['driving_surface']=driving_surface_certificate(manager,brake,actor,self._effective_extent)
            control=dict(kind='exact_brake',command=dict(steer=float(brake.backup_control['steer']),
                throttle=0.,brake=1.))
            details['execution_prefix']=self.prefix_certificate(field,brake,actor,control)
            details['route_corridor']=self.fixed_route_corridor().certify(manager,actor,
                details['driving_surface'],details['execution_prefix'])
            self._brake_cache=packed(brake,contact,road,bounds,nominal,details)
            self._brake_cache['backup_control']=brake.backup_control
        return self._brake_cache

    def prepared_control(self,candidate):
        if hasattr(candidate,'nominal_execution_proof'):
            return dict(kind='NAV_longitudinal_domain',steer=float(self.manager._nominal_steer),
                domain=dict(throttle=[0.,1.],brake=[0.,1.],simultaneous=False),
                longitudinal_profiles=[-13.,0.,8.])
        physics=self.manager._progressive_execution_physics
        own=dict(wheelbase_m=float(physics[0]),maximum_steer_angle_rad=float(physics[1]),
            steering_curve_kmh=[[float(x),float(y)] for x,y in physics[2]])
        step=int(self.agent.step)
        request=dict(version=EXECUTION_VERSION,step=step,selected_step=step,
            geometry=candidate.path.points.tolist(),ego_speed_mps=float(self.manager._current_ego_speed),
            target_speed_mps=float(candidate.command_speed),hold_s=HOLD_S,physics=own,
            limits=dict(DEFAULT_LIMITS),lookahead_seconds=LOOKAHEAD_SECONDS)
        return dict(kind='prepared_L2_GEOMETRIC_ACCEL_V2',request=request,result=compute_control(request))

    def prefix_certificate(self,field,candidate,actor,control):
        proof=execution_prefix_certificate(self.manager,candidate,actor,self._effective_extent,
            control,int(self.agent.step),field)
        available=self.frame['roi_bounds']
        try:
            required=prefix_support_bounds(proof['model'],self._effective_extent)
            contained=bool(np.all(np.asarray(required[0])>=np.asarray(available[0])-1e-9)
                and np.all(np.asarray(required[1])<=np.asarray(available[1])+1e-9))
            proof['roi_support']=dict(ok=contained,method='full_tracking_body_and_prefix_error_AABB_contained_in_assembled_field_ROI',
                required_bounds=required,field_bounds=available,full_tracking_extent=list(self._effective_extent),
                all_existing_fused_forecasts_preserved=True)
        except (ValueError,TypeError,KeyError) as error:
            contained=False
            proof['roi_support']=dict(ok=False,reason='execution_prefix_model_unavailable',detail=str(error),
                field_bounds=available,full_tracking_extent=list(self._effective_extent))
        proof['ok']=bool(proof.get('contract')==EXECUTION_PREFIX_CONTRACT
            and proof['road'].get('ok') is True and proof['contact'].get('ok') is True and contained)
        return proof

    def select_moving(self,field,actor,ranked,rows,data):
        """Prefer a road-preview pass, retaining first core-safe fallback.

        The preview is a bounded soft ranking tier. It does not alter any
        current certification, handoff, backup action or candidate geometry.
        Every prepared command stays in its own candidate's packed proof.
        """
        selection=dict(contract=CONTROL_PREVIEW_CONTRACT,maximum_attempts=CONTROL_PREVIEW_MAXIMUM_ATTEMPTS,
            attempted_indices=[],first_core_safe_index=None,selected_index=None,reason=None,
            selected_preview_ok=False,core_evaluated_count=0,core_safe_count=0,preview_attempts=0)
        data['control_preview_selection']=selection
        first=None;chosen=None
        for _,index,candidate,shift in sorted(ranked,key=lambda item:(item[0],item[1])):
            selection['core_evaluated_count']+=1
            proof,gate,rejection=self.certify(field,candidate,actor)
            rows[index]['gate']=gate
            if proof is None:
                if gate=='route_corridor':
                    # The independent replay needs both original geometric inputs.
                    rows[index].update(rejection)
                else:
                    rows[index]['rejection']=rejection
                continue
            rows[index].update(proof,gate='certified')
            selection['core_safe_count']+=1
            if first is None:
                first=(index,candidate,shift);selection['first_core_safe_index']=index
            try:
                preview=control_preview_certificate(self.manager,actor,proof['execution_prefix'])
                if (not isinstance(preview,dict) or preview.get('contract')!=CONTROL_PREVIEW_CONTRACT
                        or type(preview.get('available')) is not bool or type(preview.get('ok')) is not bool):
                    raise ValueError('Malformed control-preview availability/result')
            except (ValueError,RuntimeError,AttributeError,TypeError,KeyError,ImportError) as error:
                preview=dict(contract=CONTROL_PREVIEW_CONTRACT,available=False,ok=False,
                    reason='control_preview_unavailable',detail=str(error))
            rows[index]['control_preview']=preview
            selection['attempted_indices'].append(index);selection['preview_attempts']+=1
            if preview.get('available') is not True:
                chosen=first;selection['reason']='unavailable_first_core_fallback';break
            if preview.get('ok') is True:
                chosen=(index,candidate,shift);selection['reason']='first_preview_pass';break
            if selection['preview_attempts']>=CONTROL_PREVIEW_MAXIMUM_ATTEMPTS:
                chosen=first;selection['reason']='budget_exhausted_first_core_fallback';break
        if chosen is None:
            chosen=first
            selection['reason']=('pool_exhausted_first_core_fallback' if first is not None else 'no_core_safe_candidate')
        if chosen is not None:
            selection['selected_index']=chosen[0]
            preview=rows[chosen[0]]['control_preview']
            selection['selected_preview_ok']=bool(preview.get('available') is True and preview.get('ok') is True)
        return chosen

    def plan(self,*args):
        # This policy uses the explicitly staged progressive arbitration hook.
        return None

    def offsets(self,reference,actor):
        manager=self.manager
        _,pose,lane,_=manager._current_waypoint_and_transform(actor)
        if lane is None:
            return [0.]
        tangent=reference[1]-reference[0];tangent/=max(np.linalg.norm(tangent),1e-6)
        normal=np.array([tangent[1],-tangent[0]])
        lanes=[lane]
        for side in ('left','right'):
            current=lane
            for _ in range(2):
                allowed,_=manager._lane_boundary_allows(current,side)
                neighbour=current.get_left_lane() if side=='left' else current.get_right_lane()
                valid,_,_=manager._adjacent_lane_valid(current,neighbour,side)
                if not allowed or not valid:break
                lanes.append(neighbour);current=neighbour
        values={0.,float(self.last_shift)}
        for item in lanes:
            loc=item.transform.location
            point=manager._world_to_local(np.array([[loc.x,loc.y]]),pose)[0]
            center=float(np.dot(point-reference[0],normal))
            room=max(0.,.5*item.lane_width-manager._ego_extent()[1]-.05)
            values.update((center,center-room*.8,center+room*.8))
        lower,upper=min(values),max(values)
        values.update(np.arange(lower,upper+.001,.6).tolist())
        return sorted({round(v,3) for v in values})

    def pedestrian_approach_pool(self, field, actor, reference, pool, data):
        """Yield in the current lane while a pedestrian is crossing its approach."""
        manager = self.manager
        _, pose, lane, _ = manager._current_waypoint_and_transform(actor)
        if lane is None or lane.is_junction:
            self._pedestrian_lane_until = -np.inf
            return pool
        local_tangent = reference[1]-reference[0]
        local_tangent = local_tangent / np.linalg.norm(local_tangent)
        lane_forward = lane.transform.get_forward_vector()
        forward = pose.get_forward_vector()
        if local_tangent[1] < .97 or forward.x*lane_forward.x+forward.y*lane_forward.y < .97:
            self._pedestrian_lane_until = -np.inf
            return pool
        loc = lane.transform.location
        center = manager._world_to_local(np.array([[loc.x, loc.y]]), pose)[0]
        right = np.array([local_tangent[1], -local_tangent[0]])
        lane_width = float(lane.lane_width)
        fit = .5*lane_width-self._effective_extent[1]-.05
        if fit <= 0. or abs(np.dot(center, right)) > fit:
            self._pedestrian_lane_until = -np.inf
            return pool
        offset = float(np.dot(center-reference[0], right))
        horizon = max(15., 2.*float(manager._current_ego_speed)+self._effective_extent[0]+2.)
        pedestrian, stopped_vehicle = approach_observations(field.tracks, center, local_tangent,
                                                            lane_width, horizon)
        now = manager._current_timestamp
        if stopped_vehicle:
            self._pedestrian_lane_until = -np.inf
            return pool
        if pedestrian:
            self._pedestrian_lane_until = now + .8
        if now > self._pedestrian_lane_until:
            return pool
        tolerance = min(.25, fit)
        retained = [item for item in pool if abs(item[0]-offset) <= tolerance+.001]
        data['pedestrian_approach'] = dict(lane=list(manager._lane_key(lane)),
            current_pedestrian=pedestrian, hold_until_s=self._pedestrian_lane_until,
            lookahead_m=horizon, center_offset_m=offset, offset_tolerance_m=tolerance,
            original_count=len(pool), searched_count=len(retained))
        return retained

    def certify(self,field,candidate,actor):
        manager=self.manager;module=self.module
        contact=continuous_contact(field,candidate,manager.planner_dt,self._effective_extent)
        if not contact['ok']:
            return None,'contact',contact
        road,bounds,nominal,details=road_certificate(
            manager,module,candidate,actor,self._effective_extent,self._connector_association)
        if not road['ok'] or not nominal['ok'] or not all(r['ok'] for r in bounds):
            # This candidate is already rejected by a mandatory road gate.
            # Do not run costly full-body grids or claim that they ran. Actual
            # selected, handoff and braking certificates never use this skip.
            surface=dict(contract=DRIVING_SURFACE_CONTRACT,ok=False,
                reason='not_executed_old_road_rejected',mode='rejected',
                physical=None,tracking_effective=None)
            return None,'road',dict(road=road,nominal_road=nominal,execution_bounds_road=bounds,
                native_road=details['native_road'],native_nominal_road=details['native_nominal_road'],
                native_execution_bounds_road=details['native_execution_bounds_road'],driving_surface=surface)
        surface=driving_surface_certificate(manager,candidate,actor,self._effective_extent)
        details['driving_surface']=surface
        # The physical body must remain Driving throughout sampled execution.
        # Only the explicitly certified initial tracking-margin clip may use
        # recovery; ordinary movement and NAV handoff share this same gate.
        if surface.get('ok') is not True:
            return None,'driving_surface',surface
        prefix=self.prefix_certificate(field,candidate,actor,self.prepared_control(candidate))
        details['execution_prefix']=prefix
        if prefix.get('ok') is not True:
            return None,'execution_prefix',prefix
        fixed=self.fixed_route_corridor().certify(manager,actor,surface,prefix)
        details['route_corridor']=fixed
        if fixed.get('ok') is not True:
            return None,'route_corridor',packed(candidate,contact,road,bounds,nominal,details)
        self.braking_certificate(field,actor)
        manager._evaluate_candidate(candidate,manager._physical_predictions,actor)
        manager._candidate_cost(candidate)
        result=packed(candidate,contact,road,bounds,nominal,details)
        result.update(brake=self._brake_cache,backup_advisory=True)
        return result,'accepted',None

    def _terminal_navigation_observation(self):
        """Require a current, bound and genuinely exhausted public NAV input."""
        provider=getattr(self.agent,'_tr_recovery_route_path',None)
        navigation=getattr(provider,'__self__',None)
        if (not callable(provider) or navigation is None
                or not all(hasattr(navigation,name) for name in ('points','pos','R','step'))):
            raise ValueError('Terminal recovery requires current bound public navigation')
        if (type(navigation.step) is not int or type(self.agent.step) is not int
                or navigation.step!=self.agent.step or navigation.pos is None or navigation.R is None):
            raise ValueError('Terminal recovery requires same-frame public navigation')
        points=np.asarray(navigation.points,dtype=float)
        position=np.asarray(navigation.pos,dtype=float);rotation=np.asarray(navigation.R,dtype=float)
        if (points.ndim!=2 or points.shape[1]!=2 or len(points)<2 or position.shape!=(2,)
                or rotation.shape!=(2,2) or not all(np.isfinite(p).all() for p in (points,position,rotation))):
            raise ValueError('Invalid terminal public navigation observation')
        if (not np.allclose(rotation.T.dot(rotation),np.eye(2),atol=1e-6,rtol=0.)
                or abs(float(np.linalg.det(rotation))-1.)>1e-6):
            raise ValueError('Invalid terminal public navigation rotation')
        planner=getattr(self.agent,'_route_planner',None)
        mean=np.asarray(getattr(planner,'mean',None),dtype=float)
        scale=np.asarray(getattr(planner,'scale',None),dtype=float)
        if (mean.shape!=(2,) or scale.shape!=(2,) or not np.isfinite(mean).all()
                or not np.isfinite(scale).all() or np.min(scale)<=0.):
            raise ValueError('Missing installed public navigation GPS conversion')
        route_bytes=Path(os.environ['TRUSTRISK_NAV_ROUTE']).read_bytes()
        receipt=json.loads(route_bytes.decode())
        if (receipt.get('accepted') is not True or receipt.get('gps_scope')!='native_interpolation_public_route'
                or receipt.get('route')!=self._published_world_route):
            raise ValueError('Terminal navigation published route identity mismatch')
        gps=np.asarray([[p['lat'],p['lon']] for p in receipt['gps_route']],dtype=float)
        expected=(gps-mean)*scale
        if expected.ndim!=2 or expected.shape[1]!=2 or len(expected)<2 or not np.isfinite(expected).all():
            raise ValueError('Invalid fixed published GPS navigation route')
        keep=[0]
        for i in range(1,len(expected)):
            if np.linalg.norm(expected[i]-expected[keep[-1]])>1e-4:keep.append(i)
        expected=expected[keep]
        if not np.array_equal(points,expected):
            raise ValueError('Bound public navigation differs from the installed published GPS route')
        delta=np.diff(points,axis=0);lengths=np.linalg.norm(delta,axis=1)
        if np.any(lengths<=1e-6):raise ValueError('Invalid public navigation spatial support')
        arc=np.r_[0.,np.cumsum(lengths)]
        u=np.clip(np.sum((position-points[:-1])*delta,axis=1)/lengths**2,0.,1.)
        projected=points[:-1]+u[:,None]*delta
        index=int(np.argmin(np.linalg.norm(projected-position,axis=1)))
        remaining=float(arc[-1]-(arc[index]+u[index]*lengths[index]))
        if remaining>=.1:raise ValueError('Current bound public navigation is not exhausted')
        return dict(contract='same_frame_exhausted_public_navigation_v1',provider_bound=True,
            requested_step=int(self.agent.step),observed_step=int(navigation.step),
            points_navigation_xy=points.tolist(),points_sha256=array_sha256(points),
            position_navigation_xy=position.tolist(),rotation_navigation_local_to_navigation_xy=rotation.tolist(),
            gps_conversion_mean=mean.tolist(),gps_conversion_scale=scale.tolist(),
            published_route_file_sha256=hashlib.sha256(route_bytes).hexdigest(),
            remaining_m=remaining,maximum_exhausted_support_m=.1,
            source='bound Navigation object + installed route_planner conversion',
            scope='runtime_current_NAV_state; not_independent_raw_GNSS_remeasurement')

    def _planning_reference(self,actor,data):
        """Retain normal navigation; recover only an exhausted terminal input.

        Recovery uses the fixed published route and public map, never the
        previous selected curve or a fabricated endpoint tangent. Its helper
        enforces terminal proximity, direction and unique legal successors;
        all resulting geometry still enters the usual field and certificates.
        """
        if not hasattr(self,'_published_world_route'):
            self._published_world_route=json.loads(Path(os.environ['TRUSTRISK_NAV_ROUTE']).read_text())['route']
        reference=extended_reference(self.agent,self.agent.step,distance=28.)
        if reference is None or len(reference)<2:
            data['terminal_reference_navigation']=self._terminal_navigation_observation()
            from .public_map_reference import recover_terminal_reference
            from .road_surface import validate as _current_public_road_support
            lateral_rejoin=bool(data.get('riskfield_active',False))
            origin_road_support=(None if lateral_rejoin else
                _current_public_road_support(self,np.zeros((1,2)),actor,None))
            data['terminal_origin_road_support']=origin_road_support
            reference,recovery=recover_terminal_reference(self._published_world_route,
                actor.get_transform(),self._map,self.manager._world_to_local,
                origin_road_support=origin_road_support,lateral_rejoin=lateral_rejoin)
            data['published_reference']=[]
            data['terminal_reference_recovery']=recovery
            data['terminal_map_support']=recovery.get('map_extension')
            if reference is None or len(reference)<2 or recovery.get('recovered') is not True:
                raise ValueError('Missing supported public reference: '+str(recovery.get('reason','terminal recovery unavailable')))
            return reference
        data['published_reference']=reference.tolist()
        reference,terminal=extend_terminal_reference(reference,self._published_world_route,
            actor.get_transform(),self._map,self.manager._world_to_local,
            remaining_m=(__import__('route_progress').navigation_match(self.agent) or {}).get('remaining_m'))
        data['terminal_map_support']=terminal
        return reference

    def joint_plan(self,level,state,mode,reason,selected,baseline):
        started=time.perf_counter()
        manager=self.manager;actor=manager._current_ego_actor
        self.original_level=int(level);self.was_active=bool(self.active)
        tracking_error=None
        if actor is not None:
            try:self.observe_execution(actor)
            except (AttributeError,ValueError,RuntimeError) as exc:
                tracking_error=str(exc)
        manager._progressive_must_stop=False
        manager._progressive_emergency_candidate=None
        manager._progressive_brake_steer=None
        if level!=2 and not self.active:
            return None
        manager._progressive_must_stop=True
        self._brake_cache=None
        data=dict(trigger_level=2,contract=CONTRACT,planner='progressive_joint_v3',
            physical_body_driving_surface_required=PHYSICAL_BODY_DRIVING_SURFACE_REQUIRED,
            driving_surface_contract=DRIVING_SURFACE_CONTRACT,
            actual_command_prefix_required=ACTUAL_COMMAND_PREFIX_REQUIRED,
            execution_prefix_contract=EXECUTION_PREFIX_CONTRACT,
            control_preview_ranking_required=CONTROL_PREVIEW_RANKING_REQUIRED,
            control_preview_contract=CONTROL_PREVIEW_CONTRACT,
            route_corridor_required=ROUTE_CORRIDOR_REQUIRED,route_corridor_contract=ROUTE_CORRIDOR_CONTRACT,
            original_level=int(level),active_owned=self.was_active,field_built=False,
            gate='invalid_forecast',candidates=[],tracks=[],dt=manager.prediction_dt,horizon=2.,
            native=selected.name,native_reason=reason,native_xy=selected.waypoints.tolist(),
            native_geometry=selected.path.points.tolist(),
            native_execution_bounds=[p.tolist() for p in selected.execution_bounds],
            ego_extent=list(getattr(self,'_effective_extent',None) or manager._ego_extent()),
            physical_ego_extent=list(manager._ego_extent()),tracking=getattr(self,'_tracking_certificate',None),
            origin='progressive_joint',plan_ms=0.,shift=0.)
        self.frame=data
        try:
            if actor is not None and tracking_error is None:
                manager._progressive_brake_steer=float(actor.get_control().steer)
                manager._progressive_emergency_candidate=executed_braking_rollout(manager,self.module,actor)
            data['route_corridor_context']=self.fixed_route_corridor().context
            if tracking_error is not None:raise ValueError('Own execution observation unavailable: '+tracking_error)
            if actor is None or not self.streams.dual_fresh or self.batch!=(int(self.agent.step),2):
                raise ValueError('Current cooperative observations required')
            if actor.is_at_traffic_light() and str(actor.get_traffic_light_state()).lower()!='green':
                data['gate']='field_emergency'
                return None
            if self._map is None:self._map=actor.get_world().get_map()
            manager._road_validation_context=(self._map,actor.get_transform())
            reference=self._planning_reference(actor,data)
            manager._progressive_road_reference=reference
            shifts=self.offsets(reference,actor)
            cap=float(manager._decision_max_speed)
            try:
                road_cap=float(actor.get_speed_limit())/3.6
                if np.isfinite(road_cap) and road_cap>0.:cap=min(cap,road_cap)
            except (RuntimeError,AttributeError,ValueError):pass
            data['speed_limit_mps']=cap
            # L2 is a complete joint search. A conservative native shadow
            # commitment cannot restrict it to one old geometric path.
            pool=list(generate(manager,self.module,reference,shifts,cap))
            nominal=None;alignment=None
            if self.active and level<=1 and selected.path.name=='keep':
                samples=reference[np.linspace(0,min(len(reference)-1,32),10).astype(int)]
                _,_,lane,_=manager._current_waypoint_and_transform(actor)
                alignment=route_alignment(samples,manager._ego_extent(),lane.lane_width) if lane else {'ok':False}
                data['nominal_alignment']=alignment
                if alignment['ok']:
                    nominal=nominal_execution_candidate(manager,self.module,selected,actor)
            data['native_lock_diagnostic']=bool(manager._lane_change_execution_active() or manager._post_bypass_active)
            # Explicitly cover every generated curved geometry, not just an
            # initial-normal offset of the navigation reference. Joining paths
            # may retain extra objects; it cannot remove a candidate's ROI.
            supports={candidate.path.points.tobytes():candidate.path.points for _,candidate in pool}
            if nominal is not None:supports[nominal.path.points.tobytes()]=nominal.path.points
            prefix_roi=execution_prefix_roi(manager,actor,self._effective_extent,int(self.agent.step))
            data['prefix_roi_seed']=prefix_roi
            roi=np.vstack([np.zeros((1,2)),reference,selected.path.points,
                np.asarray(prefix_roi['points'],dtype=float)]+list(supports.values()))
            age=max(0.,manager._current_timestamp-self.streams.stamps['rsu'])
            field=assemble(manager,self.streams,roi,manager.prediction_dt,10,age,
                           self.agent.infer.trust_risk_runtime[0].tracker)
            from .low_obstacle_field import add_observations
            data['low_lidar'] = add_observations(field, self.agent, self.lidar_packets, actor, self.streams)
            data.update(field_built=True,tracks=field.tracks,reference=reference.tolist(),roi_bounds=[roi.min(axis=0).tolist(),roi.max(axis=0).tolist()],roi_geometry_count=len(supports),
                        offset_choices=shifts,gate='no_contact_free_candidate')
            data['emergency_candidate']=self.braking_certificate(field,actor)
            from .occlusion_release_guard import ConfirmedCrossingGuard, measured_coverage
            if not hasattr(self, '_occlusion_guard'):
                self._occlusion_guard = ConfirmedCrossingGuard()
            stop = self._occlusion_guard.evaluate(level, selected.command_speed, reason,
                field.tracks, manager._current_ego_speed, manager._ego_extent(), manager._current_timestamp,
                self.streams.origin, self.streams.yaw, coverage=lambda p: measured_coverage(
                    p, self.agent, self.lidar_packets, actor, data['low_lidar']['ground_fit']))
            if self._occlusion_guard.last_release:
                data['crossing_guard_release'] = self._occlusion_guard.last_release
            if stop:
                data.update(gate='field_emergency', native_emergency_veto=stop)
                return None
            # Native nominal ownership may return only after actual public-route
            # alignment and a separately certified moving/braking pair.
            if nominal is not None:
                proof,gate,rejection=self.certify(field,nominal,actor)
                data['nominal_execution_gate']=gate
                if proof is not None:
                    data.update(gate='handoff',handoff=dict(candidate=proof,alignment=alignment,
                        step=int(self.agent.step),
                        execution_source=NOMINAL_EXECUTION_SOURCE,
                        nominal_execution=nominal.nominal_execution_proof,
                        actual_selected_execution_bounds=[p.tolist() for p in selected.execution_bounds]))
                    manager._progressive_must_stop=False;self.active=False
                    manager._progressive_path_owner='nominal_navigation'
                    return None
                data['nominal_execution_rejection']=rejection
            from .ranking_field_batch import RankingQuery
            ranking_query = RankingQuery(field)
            corridor=CompleteCorridorPreference(field,self._effective_extent)
            pool = self.pedestrian_approach_pool(field, actor, reference, pool, data)
            centering_reference = recovery_reference(data)
            open_reference = None
            if centering_reference is None:
                approach = recovery_reference(data, include_open_approach=True)
                if approach is not None and unoccupied_center(
                        corridor.score(candidate) for shift, candidate in pool if shift == 0.):
                    open_reference = approach
            data['open_approach_centering'] = open_reference is not None
            from .route_recovery import spatial_cost
            from .complete_curve_search import supplement, CONTRACT as SEARCH_CONTRACT
            from . import lattice as search_lattice
            from .execution_intent import split, CONTRACT as INTENT_CONTRACT
            rows=[];deferred_waiting=[]
            data['execution_intent_search']=dict(contract=INTENT_CONTRACT,waiting_candidates=0,selection=None)
            from .global_motion_search import combine, CONTRACT as GLOBAL_SEARCH_CONTRACT
            original_pool=pool
            pool=combine(search_lattice,manager,self.module,reference,data['offset_choices'],
                min(8.,data['speed_limit_mps']),original_pool,data)
            data['search_coverage']=dict(contract=GLOBAL_SEARCH_CONTRACT,stages=[],expanded=True)
            for search_stage in (0,):
                if search_stage:
                    pool=list(supplement(search_lattice,manager,self.module,reference,
                        data['offset_choices'],min(8.,data['speed_limit_mps']),original_pool))
                    # Preserve the same observation-based pedestrian lane restriction.
                    restriction=data.get('pedestrian_approach')
                    if restriction is not None:
                        pool=[item for item in pool if abs(item[0]-restriction['center_offset_m'])
                              <=restriction['offset_tolerance_m']+.001]
                    data['search_coverage']['expanded']=True
                ranked=[]
                for shift,candidate in pool:
                    xy=candidate.waypoints
                    delta=reference[-1]-reference[0];delta/=max(np.linalg.norm(delta),1e-6)
                    progress=float(np.dot(xy[-1],delta))
                    mean,peak=field.score(candidate,manager.planner_dt,self._effective_extent,ranking_query)
                    continuation=corridor.score(candidate)
                    centering = centering_cost(centering_reference, xy)
                    if open_reference is not None:
                        centering = centering_cost(open_reference, xy)
                        continuation = dict(continuation, open_approach_centering_cost=centering)
                    continuation = dict(continuation, spatial_preference_cost=continuation['cost'],
                                        terminal_centering_cost=centering if open_reference is None else 0., cost=continuation['cost']+centering)
                    recovery = spatial_cost(reference, candidate.path.points)
                    continuation = dict(continuation, spatial_route_recovery=recovery)
                    # Spatial continuation is not diluted by the current target speed.
                    cost=(recovery['cost']-1.5*progress+.12*mean+.05*peak+.12*shift**2
                          +.03*(shift-self.last_shift)**2+continuation['cost'])
                    row=dict(path=candidate.name,xy=xy.tolist(),speed=float(candidate.command_speed),
                             shift=float(shift),mean=mean,peak=peak,progress_m=progress,
                             corridor=continuation,cost=float(cost),gate='ranked')
                    rows.append(row);ranked.append((cost,len(rows)-1,candidate,shift))
                data['candidates']=rows
                motion_ranked,waiting_ranked=split(self,ranked,rows)
                deferred_waiting.extend(waiting_ranked)
                data['execution_intent_search']['waiting_candidates']=len(deferred_waiting)
                chosen=self.select_moving(field,actor,motion_ranked,rows,data)
                data['search_coverage']['stages'].append(dict(stage=search_stage,
                    generated=len(pool),selection=dict(data['control_preview_selection'])))
                if chosen is not None:
                    break
            if chosen is None and deferred_waiting:
                chosen=self.select_moving(field,actor,deferred_waiting,rows,data)
                data['execution_intent_search']['selection']='certified_wait' if chosen is not None else 'no_certified_action'
            else:
                data['execution_intent_search']['selection']='certified_motion' if chosen is not None else 'no_certified_action'
            if chosen is not None:
                index,candidate,shift=chosen
                rows[index]['gate']='accepted'
                data['selected_candidate_index']=index
                data['remote_geometry_fallback']=not rows[index]['full_geometry_road']['ok']
                candidate._progressive_certificate=dict(ok=True,contract=CONTRACT,timestamp=manager._current_timestamp)
                data['native_lock_transferred']=self.take_ownership()
                self.last_shift=float(shift);self.last_speed=candidate.command_speed
                manager._progressive_must_stop=False
                data.update(gate='selected',shift=float(shift),target_lane_owned=True)
                return candidate,'recommended_trajectory','progressive_contact_free_joint:'+reason
            data['gate']='field_emergency'
            return None
        except (ValueError,RuntimeError,OSError) as exc:
            data.update(error=str(exc),gate='field_emergency')
            return None
        finally:
            data['plan_ms']=1000.*(time.perf_counter()-started)

    def finish(self,result):
        super().finish(result)
        if self.pending['gate']=='selected':
            # Rounded profile names and float32 waypoints can coincide for
            # distinct speed requests. The exact chosen row owns control;
            # the inherited name/allclose heuristic cannot approve its peers.
            index=self.pending.get('selected_candidate_index')
            rows=self.pending['candidates']
            if (type(index) is not int or not 0<=index<len(rows)
                    or rows[index]['path']!=result.selected.name
                    or not np.allclose(rows[index]['xy'],result.selected.waypoints)):
                raise RuntimeError('Missing exact progressive selected candidate identity')
            for i,row in enumerate(rows):
                if row.get('gate')=='accepted' and i!=index:row['gate']='certified'
            rows[index]['gate']='accepted'
        self.pending.update(contract=CONTRACT,original_level=int(result.level) if self.original_level is None else self.original_level,
                            active_owned=self.was_active,ego_extent=list(self._effective_extent or self.manager._ego_extent()),
                            physical_ego_extent=list(self.manager._ego_extent()),tracking=self._tracking_certificate)
        actor=self.manager._current_ego_actor
        if actor is not None and self.pending['gate'] in ('selected','field_emergency','handoff'):
            selected=result.selected
            execution=(self.pending['handoff']['candidate'] if self.pending['gate']=='handoff' else
                       dict(xy=selected.waypoints.tolist(),execution_bounds=[p.tolist() for p in selected.execution_bounds],
                            geometry=selected.path.points.tolist()))
            self._previous_execution=dict(now=self.manager._current_timestamp,pose=self.pose(actor),
                xy=execution['xy'],execution_bounds=execution['execution_bounds'],
                geometry=execution['geometry'],physical_extent=list(self.manager._ego_extent()),
                dt=self.manager.planner_dt,step=int(self.agent.step),frame=int(self.world_frame),
                source='executed_progressive_'+self.pending['gate'],contract=CONTRACT)
        self.original_level=None;self.was_active=self.active

from .fast_round import install as _install_round_method
_install_round_method(RiskSession)
