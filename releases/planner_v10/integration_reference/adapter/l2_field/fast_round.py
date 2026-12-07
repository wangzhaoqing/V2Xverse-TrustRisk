"""Bounded common risk-field search with the actual geometric controller.

One collision sweep and one road pass per considered action replace the
experimental multi-bank verifiers. All scenes use the same action family.
"""
import math
import time
import json
import os
from pathlib import Path

import numpy as np

from .nominal_contact import check as continuous_contact, CONTRACT
from .field import assemble
from . import lattice
from .curve_fallback import geometry as smooth_geometry
from .road_surface import validate as validate_surface


def road_admission(session, path, actor, reference, yaws=None):
    """Public road is an optimization preference for the risk-active planner.

    A current map-mask mismatch cannot veto every corrective future control.
    Observed full-body contact remains checked independently after this call.
    L0 keeps its existing road admission unchanged.
    """
    if session.frame.get('riskfield_active', False):
        return dict(ok=True, contract='public_map_distance_optimizer_v1',
            reason='road_deviation_and_reentry_scored_in_optimizer',
            no_initial_map_state_veto=True,
            full_body_contact='nominal_observed_obb_50ms')
    return validate_surface(session,path,actor,reference,yaws)

from .online import Session
from .command_conditioning import retime
from .prediction_support import new_vehicle_motion_unknown
from .junction_visibility import nearby as visibility_nearby, limit as visibility_limit
from .prepared_commands import prepare as prepare_command, materialize as materialize_command
from .motion_family import geometry_model, candidate as motion_candidate
from .pose_curves import geometry as pose_geometry
from .pool_ranking import scores as pool_risk_scores
from .signal_geometry import observe as observe_signal


class NavigationCost:
    """Zero risk adapter for the shared MPPI interface, with no observations.

    No occupancy construction, low-LiDAR insertion or risk query is performed
    in L0. Native TrustRisk still evaluates the selected motion afterwards.
    """
    def __init__(self, dt):
        self.dt = float(dt)
        self.tracks = []
    def query(self, x, y, t, *args):
        return np.zeros(np.broadcast(x,y,t).shape)
    def score(self, *args, **kwargs):
        return 0., 0.


def route_progress(reference,endpoints):
    """Signed advancement on the public route, relative to the own origin.

    An invented origin-to-route connector is not route station. In a turn it
    otherwise creates a flat zero-progress region in front of the vehicle.
    """
    source = np.asarray(reference)
    source = source[np.r_[True,np.linalg.norm(np.diff(source,axis=0),axis=1)>1e-7]]
    delta = np.diff(source,axis=0)
    length = np.linalg.norm(delta,axis=1)
    relative = np.vstack(([0.,0.],endpoints))[:,None,:]-source[None,:-1,:]
    raw_fraction = np.sum(relative*delta,axis=2)/length**2
    fraction = np.clip(raw_fraction,0.,1.)
    fraction[:,0] = np.minimum(raw_fraction[:,0],1.)
    error = relative-fraction[:,:,None]*delta
    nearest = np.argmin(np.sum(error**2,axis=2),axis=1)
    station = np.r_[0.,np.cumsum(length)]
    values = station[nearest]+fraction[np.arange(len(nearest)),nearest]*length[nearest]
    return values[1:]-values[0]


def action_cost(session,candidate,shift,advance,mean,peak):
    """Dimensionless common two-second progress, risk and control objective."""
    if hasattr(candidate, '_planner_total_cost'):
        return candidate._planner_total_cost, .02*candidate._round_prepared['result']['throttle']
    command=candidate._round_prepared['result']
    previous=session._previous_held_control
    cap=max(.1,float(session.frame.get('planning_speed_cap_mps',
        min(8.,float(session.manager._decision_max_speed)))))
    stages = route_progress(session.frame.get('reference',session.manager._progressive_road_reference),candidate.waypoints)
    mean_progress=float(np.trapz(np.r_[0.,stages],dx=session.manager.planner_dt)/(session.manager.planner_dt*len(stages)))
    progress=-(float(advance)+2.*mean_progress)/(2.*max(1.,cap))
    velocities=np.linalg.norm(np.diff(np.vstack(([0.,0.],candidate.waypoints)),axis=0),axis=1)/session.manager.planner_dt
    cruise_tracking=float(np.mean(((velocities-cap)/max(1.,cap))**2))
    exposure=.6*float(mean)+1.2*float(peak)
    reference=np.asarray(session.frame.get('reference',session.manager._progressive_road_reference))
    segments=np.diff(reference,axis=0)
    length2=np.sum(segments**2,axis=1)
    delta=candidate.waypoints[:,None,:]-reference[None,:-1,:]
    fraction=np.clip(np.sum(delta*segments,axis=-1)/np.maximum(length2,1e-10),0.,1.)
    error=delta-fraction[:,:,None]*segments
    distances=np.sum(error**2,axis=-1)
    nearest=np.argmin(distances,axis=-1)
    squared_error=distances[np.arange(len(nearest)),nearest]
    lateral=.5*(float(squared_error.mean())+float(squared_error[-1]))/(3.5**2)
    motion=np.diff(np.vstack(([0.,0.],candidate.waypoints)),axis=0)
    angles=np.arctan2(motion[:,0],motion[:,1])
    angles=np.where(np.linalg.norm(motion,axis=1)>1e-5,angles,0.)
    target_angles=np.arctan2(segments[nearest,0],segments[nearest,1])
    heading=1.-np.cos(angles-target_angles)
    alignment=.25*(float(heading.mean())+float(heading[-1]))
    from .command_conditioning import command_schedule
    programme=np.asarray(command_schedule(candidate._round_prepared,previous))
    changes=np.diff(np.vstack(([previous['throttle'],previous['brake']],programme)),axis=0)
    effort=.02*float(programme[:,0].mean())
    continuity=(.05*(float(command['steer'])-previous['steer'])**2
        +.03*float((changes[:,0]**2).mean())+.1*float((changes[:,1]**2).mean()))
    return progress+cruise_tracking+exposure+lateral+alignment+effort+continuity+float(getattr(candidate,'_optimizer_road_cost',0.))+float(getattr(candidate,'_static_preview_cost',0.)),effort


def control_prefix(session, candidate, actor):
    """Predict the first held action from its exact, unmodified geometry."""
    prepared = getattr(candidate, '_round_prepared', None) or session.prepared_control(candidate)
    result = prepared['result']
    command = result.get('command', result)
    if not all(key in command for key in ('steer', 'throttle', 'brake')):
        command = dict(steer=result['steer'], throttle=result['throttle'], brake=result['brake'])
    physics = session.manager._progressive_execution_physics
    wheelbase, maximum, curve = physics
    transform = actor.get_transform()
    forward = transform.get_forward_vector()
    right = transform.get_right_vector()
    velocity = actor.get_velocity()
    speed = max(0., velocity.x*forward.x+velocity.y*forward.y)
    lateral = velocity.x*right.x+velocity.y*right.y
    current = actor.get_control()
    theta = 0.
    xy = np.zeros(2)
    points = []
    headings = []
    curvature=float(lattice._current_curvature(session.manager))
    for n in range(1, 5):
        held = current if n == 1 else command
        steer=float(current.steer) if n == 1 else float(command['steer'])
        throttle=float(current.throttle) if n == 1 else float(command['throttle'])
        brake=float(current.brake) if n == 1 else float(command['brake'])
        scale=float(np.interp(speed*3.6,[p[0] for p in curve],[p[1] for p in curve])) if curve else 1.
        desired=math.tan(steer*maximum*scale)/wheelbase
        curvature += .25*(desired-curvature)
        after=max(0.,speed+.05*(4.*throttle-8.*brake))
        mean=.5*(speed+after); turn=.05*mean*curvature
        xy += .05*(mean*np.array([math.sin(theta+.5*turn),math.cos(theta+.5*turn)])+
            lateral*np.array([math.cos(theta),-math.sin(theta)]))
        theta+=turn;speed=after
        points.append(xy.copy());headings.append(theta)
    candidate._round_prefix_body_yaws = np.asarray(headings)
    return np.asarray(points), prepared


def legal_center_limits(session, reference, actor):
    """Sample legal vehicle origins; body support is checked independently.

    A lane is not an obstacle with a car-width inflation. Full-body pavement
    and object contact still constrain every path after this sampling step.
    """
    manager = session.manager
    _,pose,lane,_ = manager._current_waypoint_and_transform(actor)
    if lane is None:
        return []
    tangent = reference[1]-reference[0]
    tangent /= max(np.linalg.norm(tangent),1e-6)
    normal = np.asarray([tangent[1],-tangent[0]])
    lanes = [lane]
    for side in ('left','right'):
        current = lane
        for _ in range(2):
            allowed,_ = manager._lane_boundary_allows(current,side)
            neighbour = current.get_left_lane() if side=='left' else current.get_right_lane()
            valid,_,_ = manager._adjacent_lane_valid(current,neighbour,side)
            if not allowed or not valid:
                break
            lanes.append(neighbour)
            current = neighbour
    limits = []
    for item in lanes:
        loc = item.transform.location
        point = manager._world_to_local(np.asarray([[loc.x,loc.y]]),pose)[0]
        center = float(np.dot(point-reference[0],normal))
        room = max(0.,.5*item.lane_width-.05)
        limits.extend((center-room,center+room))
    return [min(limits),max(limits)]


def action_pool(session, reference, shifts, cap, visibility_actor=None, field=None):
    manager = session.manager
    # Legal lateral targets come from the same public road geometry everywhere.
    shifts = sorted(set(float(v) for v in shifts))
    if len(shifts) > 9:
        indices = np.linspace(0, len(shifts)-1, 7).round().astype(int)
        shifts = sorted(set([0., session.last_shift] + [shifts[i] for i in indices]))
    recovering = bool(getattr(session,'_round_search_failed',False)
        or getattr(session,'_round_recovery_enabled',False))
    if recovering and not getattr(session,'_round_planned_following_wait',False):
        actor = manager._current_ego_actor
        shifts = sorted(set(shifts+legal_center_limits(session,reference,actor)))
    curvature = lattice._current_curvature(manager)
    limit = lattice.L2_MOVING_LATERAL_LIMIT_MPS2
    actor = manager._current_ego_actor
    velocity = actor.get_velocity()
    held = actor.get_control()
    stable_wait = (np.linalg.norm([velocity.x,velocity.y,velocity.z])<=.01
        and float(held.throttle)==0. and float(held.brake)>=.99)
    direct_wait = False
    # A brake/wait action does not require a future navigation bend.
    # Keep the measured steering in an ordinary analytic circle; only
    # the actual stopped/braking tube enters road and contact checks.
    support=max(1.,2.*max(0.,manager._current_ego_speed)+2.)
    stations=np.r_[.01,.02,np.linspace(.2,support,max(2,int(math.ceil(support/.2))))]
    shape=(np.column_stack(((1.-np.cos(curvature*stations))/curvature,
        np.sin(curvature*stations)/curvature)) if abs(curvature)>1e-8
        else np.column_stack((np.zeros(len(stations)),stations)))
    model=geometry_model(manager,shape,limit)
    candidate=motion_candidate(session.module,model,0.) if model is not None else None
    if candidate is not None:
        candidate._round_prepared,_=prepare_command(session,candidate,None)
        candidate=retime(session,candidate)
    if candidate is not None:
        candidate.path.name='common_measured_steering_brake'
        candidate.path.requested_offset_m=0.
        candidate.path.transition_m=0.
        candidate._round_visibility=None
        direct_wait=True
        yield 0.,candidate
    stable_wait = stable_wait and direct_wait
    support = np.vstack(([0.,0.],np.asarray(reference)))
    remaining = float(np.linalg.norm(np.diff(support,axis=0),axis=1).sum())
    if remaining<=.25:
        return
    joins = sorted(set(min(join,remaining) for join in ((2.,4.,8.,12.,16.) if recovering else (4.,8.,12.,16.))))
    def timed(geometry,shift,name,join,alternate=False):
        if geometry is None:
            return
        geometry_cap,visibility = cap,None
        if visibility_actor is not None:
            geometry_cap,visibility = visibility_limit(session,visibility_actor,geometry,cap,field)
        model = geometry_model(manager,geometry,limit)
        if model is None:
            return
        support_cap = min(geometry_cap,float(model['arc'][-1])/2.)
        values = ((geometry_cap,2.,1.,.6,support_cap,.5*support_cap) if alternate else
            (geometry_cap,.75*geometry_cap,.5*geometry_cap,2.,1.,.6,support_cap,.75*support_cap,.5*support_cap))
        if recovering:
            values = tuple(values)+(.3,.15)
        targets = sorted(set(min(geometry_cap,v) for v in values if v>0.),reverse=True)
        planned_wait = bool(getattr(session,'_round_planned_following_wait',False))
        # Waiting is an explicit action throughout joint planning, including
        # when already stopped. It needs the same current road/contact proof;
        # low-speed "motion" is not a substitute for a safe stationary wait.
        if not stable_wait:targets.append(0.)
        actual_targets,command_template = set(),None
        for target in targets:
            candidate = motion_candidate(session.module,model,target)
            actual_target = float(candidate.command_speed)
            if actual_target in actual_targets:
                continue
            actual_targets.add(actual_target)
            candidate._round_prepared,command_template = prepare_command(session,candidate,command_template)
            candidate = retime(session,candidate)
            if candidate is None or (not candidate.moving and actual_target>=.1):
                continue
            candidate.path.name = name
            candidate.path.requested_offset_m = shift
            candidate.path.transition_m = join
            candidate._round_visibility = visibility
            yield shift,candidate
    emitted = False
    for shift in shifts:
        for join in joins:
            geometry = smooth_geometry(reference,shift,join,curvature)
            name = 'common_C2_{:+.2f}_join_{:.0f}'.format(shift,join)
            for value in timed(geometry,shift,name,join):
                emitted = True
                yield value
    if (emitted and not getattr(session,'_round_search_failed',False)
            and not getattr(session,'_round_pose_enabled',False)):
        return
    curvatures = [curvature]
    velocity = manager._current_ego_actor.get_velocity()
    if np.linalg.norm([velocity.x,velocity.y,velocity.z])<=.1 and abs(curvature)>1e-8:
        # At rest the steering can be repositioned before meaningful travel.
        # The actual held steer is still used in control_prefix; no measured
        # actuator state is replaced by an assumed zero command.
        curvatures.append(0.)
    curvatures = list(dict.fromkeys(curvatures))
    for shift in shifts:
        for initial in curvatures:
            for scale in (1.,1.5):
                geometry = pose_geometry(reference,shift,initial,scale)
                name = 'common_pose_C2_{:+.2f}_k_{:+.3f}_scale_{:.1f}'.format(shift,initial,scale)
                for value in timed(geometry,shift,name,remaining,True):
                    yield value


def joint_plan(self, level, state, mode, reason, selected, baseline):
    start = time.perf_counter()
    manager, actor = self.manager, self.manager._current_ego_actor
    if level<2 and not self.active:
        self._round_pose_enabled = False
        self._round_search_failed = False
        self._round_recovery_enabled = False
    manager._progressive_must_stop = False
    manager._progressive_emergency_candidate = None
    manager._progressive_brake_steer = None
    self._round_planned_following_wait = False
    visibility_review = False
    birth_review = bool(level < 2 and not self.active and new_vehicle_motion_unknown(self))
    data = dict(planner='bounded_joint_field_v1', contract=CONTRACT, trigger_level=int(level),
        original_level=int(level), gate='search', field_built=False, tracks=[],
        candidates=[], dt=manager.prediction_dt, horizon=2., shift=0.,
        native=selected.name, native_reason=reason, plan_ms=0.)
    data['native_normal_safe'] = bool(level == 0 and selected.path.name == 'keep'
        and selected.metrics.preferred_safe and selected.metrics.collision_free)
    data['objective']='ALL_LEVEL_ROUTE_RETURN_V6'
    data['all_level_planning']=True
    risk_enabled = bool(level >= 2 or self.active)
    data['riskfield_active'] = risk_enabled
    manager._round_riskfield_active = risk_enabled
    self.frame = data
    self._effective_extent = tuple(manager._ego_extent())
    try:
        if actor is None:
            return None
        previous = actor.get_control()
        self._previous_held_control = dict(steer=float(previous.steer),
            throttle=float(previous.throttle),brake=float(previous.brake))
        own_pose,own_velocity = actor.get_transform(),actor.get_velocity()
        manager._round_own_motion=getattr(self.agent,'_round_own_pose_sample',None)
        data['initial_turning_state']=manager._round_own_motion
        data['ego_pose_world'] = [own_pose.location.x,own_pose.location.y,own_pose.location.z,own_pose.rotation.yaw]
        data['ego_rotation_deg'] = [own_pose.rotation.pitch,own_pose.rotation.yaw,own_pose.rotation.roll]
        data['ego_velocity_world'] = [own_velocity.x,own_velocity.y,own_velocity.z]
        data.update(previous_held_control=self._previous_held_control,
            ego_speed_mps=float(manager._current_ego_speed),ego_extent=list(self._effective_extent))
        self.fixed_route_corridor()
        if self._map is None:
            self._map = actor.get_world().get_map()
        manager._road_validation_context = (self._map, actor.get_transform())
        reference = self._planning_reference(actor, data)
        from route_progress import navigation_match
        manager._round_route_match = navigation_match(self.agent)
        data['route_association'] = manager._round_route_match
        manager._progressive_road_reference = reference
        shifts = self.offsets(reference, actor)
        if hasattr(self,'optimizer_offsets'):
            shifts = self.optimizer_offsets(reference,shifts,actor)
        data['proposal_method'] = getattr(self,'proposal_method','C2_DISCRETE_GRID')
        cap = min(8., float(manager._decision_max_speed))
        road_cap = float(actor.get_speed_limit())/3.6
        if road_cap > 0.:
            cap = min(cap, road_cap)
        route_match = manager._round_route_match or {}
        remaining = float(route_match.get('remaining_m', float('inf')))
        data['route_goal'] = dict(remaining_m=remaining,
            lateral_error_m=route_match.get('error_m'), source='public_navigation_and_own_pose')
        # End at the published destination instead of chasing a fabricated
        # continuation fifteen metres beyond it. Same rule for every route.
        goal_distance = remaining
        if risk_enabled:
            endpoint = self._published_world_route[-1]
            goal_distance = float(np.hypot(own_pose.location.x-endpoint['x'],
                                           own_pose.location.y-endpoint['y']))
            data['route_goal']['endpoint_distance_m'] = goal_distance
        if remaining < 15. and (risk_enabled or float(route_match.get('error_m',99.)) < 3.):
            cap = min(cap, np.sqrt(max(0., 2.*2.*(goal_distance-.6))))
            if goal_distance <= .8:cap=0.
        from .motion_context import speed_context
        route_speed_cap = cap
        cap, data['motion_context'] = speed_context(self, reference, cap)
        if data['motion_context']['vru_review']:
            risk_enabled = True
            data.update(riskfield_active=True, trigger_level=2, native_normal_safe=False)
            manager._round_riskfield_active = True
        if risk_enabled:
            # A centreline VRU/curvature cap must not erase every bypass mode.
            # Road/goal speed limits remain; each executed trajectory retains
            # its own kinematic speed limit and full-body contact admission.
            data['path_conditioned_speed'] = dict(legacy_global_cap=cap,
                search_cap=route_speed_cap, rule='risk_active_trajectory_specific')
            cap = route_speed_cap
        base_cap = cap
        # The ROI covers every legal lateral target, independently of speed.
        roi = np.vstack((np.zeros((1, 2)), reference,
            reference + [min(shifts)-3., 0.], reference + [max(shifts)+3., 0.]))
        age = max(0., manager._current_timestamp-self.streams.stamps.get('rsu', manager._current_timestamp))
        if risk_enabled:
            field = assemble(manager, self.streams, roi, manager.prediction_dt, 10, age,
                self.agent.infer.trust_risk_runtime[0].tracker)
            from .observed_only import simplify
            field.tracks,data['removed_extra_envelopes']=simplify(field.tracks)
            from .low_obstacle_field import add_observations
            data['low_lidar'] = add_observations(field, self.agent, self.lidar_packets, actor, self.streams)
        else:
            field = NavigationCost(manager.prediction_dt)
            data['low_lidar'] = dict(enabled=False, reason='L0_navigation_only')
        data.update(field_built=risk_enabled, tracks=field.tracks, reference=reference.tolist(),
            roi_bounds=[roi.min(axis=0).tolist(), roi.max(axis=0).tolist()], offset_choices=shifts)
        data['following_intent'] = dict(required=False,
            reason='joint_field_without_forced_yield_or_lateral_lock')
        birth_required = False
        if birth_review and risk_enabled:
            _, peak = field.score(baseline,manager.planner_dt,self._effective_extent)
            data['new_vehicle_motion_review_peak'] = peak
            # Unobserved motion warrants active L2 observation/search, but
            # only measured-motion occupancy is a categorical collision.
            birth_required = peak >= .5
        visibility_required = False
        if birth_required or visibility_required:
            data['native_normal_safe'] = False
            data['trigger_level'] = 2
        # A braking fallback must not replace the currently followed path by
        # the unrelated nominal route controller's large steering command.
        manager._progressive_brake_steer = float(previous.steer)
        data['braking_fallback_steer'] = float(previous.steer)
        current = field.query(np.asarray([0.]),np.asarray([0.]),np.asarray([0.]),0.,*self._effective_extent)
        data['current_occupancy'] = float(current[0])
        # The episode owner releases self.active only after observed clearance
        # and the three-second handoff interval. A transient raw L0 cannot
        # switch steering to NAV while the committed encounter remains L2.
        data['encounter_owned'] = bool(self.active)
        data['raw_normal_continues_field_planning'] = bool(level == 0 and self.active)
        signal = observe_signal(actor)
        data['public_signal'] = signal
        if signal['must_stop']:
            data['gate'] = 'signal_wait'
            manager._progressive_must_stop = True
            return None
        from .road_surface import prime
        prime(self,actor)
        data['extra_gates_removed']=True
        generation_start = time.perf_counter()
        data['planning_speed_cap_mps']=float(base_cap)
        pool = list(action_pool(self, reference, shifts, base_cap, actor if visibility_review else None, field))
        data['generation_ms'] = 1000.*(time.perf_counter()-generation_start)
        ranked = []
        ranking_start = time.perf_counter()
        progress = route_progress(reference,[candidate.waypoints[-1] for _,candidate in pool]) if pool else []
        risks = pool_risk_scores(field,[candidate for _,candidate in pool],manager.planner_dt,self._effective_extent)
        for pool_index,(shift, candidate) in enumerate(pool):
            mean, peak = map(float,risks[pool_index])
            travel = float(np.linalg.norm(np.diff(np.vstack(([0., 0.], candidate.waypoints)), axis=0), axis=1).sum())
            # Progress competes with risk and continuity, not a crawl-first order.
            advance = float(progress[pool_index])
            # Positive drivetrain effort must buy route progress or a
            # meaningful risk reduction. Brake holding at rest is not an
            # engine-energy demand; a tiny throttle is not free progress.
            cost,effort=action_cost(self,candidate,shift,advance,mean,peak)
            row = dict(path=candidate.name, speed=float(candidate.command_speed),
                shift=float(shift), progress_m=advance, path_travel_m=travel, mean=mean, peak=peak,
                cost=float(cost), engine_effort_cost=effort,
                optimizer_road_potential=float(getattr(candidate,'_optimizer_road_cost',0.)),gate='ranked')
            index = len(data['candidates'])
            data['candidates'].append(row)
            ranked.append((cost, index, shift, candidate))
        data['ranking_ms'] = 1000.*(time.perf_counter()-ranking_start)
        data['sampled_contact_ms'] = 0.
        data['sampled_contact_rejections'] = 0
        data['collision_selection']='one_nominal_50ms_full_body_contact_pass; duplicate sampled gate removed'
        data['contact_ms'] = 0.
        data['road_ms'] = 0.
        from .progress_preference import order
        ranked = order(ranked, data['candidates'], manager._current_ego_speed)
        for _, index, shift, candidate in ranked:
            row = data['candidates'][index]
            prefix, prepared = control_prefix(self, candidate, actor)
            command = prepared['result']
            command = command.get('command', command)
            if (command['throttle'] == 0. and command['brake'] >= .99 and manager._current_ego_speed < .2
                    and candidate.command_speed>=.1):
                row['gate'] = 'stationary_command'
                continue
            delta = np.diff(np.vstack(([0., 0.], prefix)), axis=0)
            heading = candidate._round_prefix_body_yaws
            # Bind the nominal first hold to the actual prepared command;
            # use the single nominal pass below instead of another gate.
            candidate.waypoints[0]=prefix[-1]
            candidate.execution_bounds=[candidate.waypoints,candidate.waypoints]
            candidate._round_actual_prefix=prefix
            # Check the traveled geometry once, including the actual first hold.
            fast = candidate.execution_bounds[-1]
            road_path = np.vstack((prefix, fast[1:]))
            check_start = time.perf_counter()
            road = road_admission(self,road_path,actor,reference,candidate._round_prefix_body_yaws)
            data['road_ms'] += 1000.*(time.perf_counter()-check_start)
            if not road['ok']:
                if 'first_road_rejection_control' not in data:
                    data['first_road_rejection_control'] = dict(path=candidate.name,
                        prefix_local=prefix.tolist(),prefix_body_yaws=candidate._round_prefix_body_yaws.tolist(),
                        command={k:float(command[k]) for k in ('steer','throttle','brake')})
                row.update(gate='road', rejection=road)
                continue
            # The route center and observed-body contact each run once.
            check_start = time.perf_counter()
            contact = (continuous_contact(field, candidate, manager.planner_dt, self._effective_extent)
                if risk_enabled else dict(ok=True, scope='L0_native_TrustRisk_arbitration_follows'))
            data['contact_ms'] += 1000.*(time.perf_counter()-check_start)
            if not contact['ok']:
                row['gate'] = 'contact'
                continue
            prepared = materialize_command(self,candidate,prepared)
            command = prepared['result']
            command = command.get('command',command)
            if hasattr(candidate, '_coherent_program'):
                self._coherent_accepted_warm = candidate._coherent_program
            row.update(gate='accepted', contact=contact, road=road, prepared_control=prepared,geometry=candidate.path.points.tolist(),
                xy=candidate.waypoints.tolist(),execution_bounds=[candidate.waypoints.tolist()]*2)
            candidate._progressive_certificate = dict(ok=True, contract=CONTRACT, timestamp=manager._current_timestamp)
            manager._progressive_must_stop = False
            if risk_enabled:self.take_ownership()
            self._round_search_failed = not candidate.moving
            if candidate.path.name.startswith('common_pose_C2_'):
                self._round_pose_enabled = True
            if candidate.command_speed>=.1:self.last_shift=float(shift)
            self.last_speed=candidate.command_speed
            data.update(gate='selected', shift=float(shift), selected_candidate_index=index,
                        selected_command=command, searched_candidates=len(pool),
                        selected_action=('motion' if candidate.command_speed>=.1 else
                            'controlled_brake' if candidate.moving else 'certified_wait'),
                        selected_path_visibility=candidate._round_visibility,
                        selected_prefix_local=prefix.tolist(),
                        selected_prefix_body_yaws=candidate._round_prefix_body_yaws.tolist())
            return candidate, 'recommended_trajectory', 'common_joint_field:' + reason
        # Native stop stays physically enforced; the shared severity logic
        # distinguishes safe L2 waiting from immediate L3 danger.
        for row, (_, candidate) in zip(data['candidates'],pool):
            row.update(geometry=candidate.path.points.tolist(),xy=candidate.waypoints.tolist())
        data['gate'] = 'field_wait'
        self._round_search_failed = True
        self._round_recovery_enabled = True
        manager._progressive_must_stop = True
        return None
    except (ValueError, RuntimeError, AttributeError, KeyError) as error:
        data.update(gate='field_error', error=str(error))
        manager._progressive_must_stop = True
        return None
    finally:
        cache = getattr(locals().get('field'),'_round_forecast_cache',{})
        data['forecast_cache'] = {k:v for k,v in cache.items() if isinstance(v,int)}
        data['plan_ms'] = 1000.*(time.perf_counter()-start)
        # Fail-fast research telemetry, not another driving constraint. An
        # ordinary hazard wait has candidates or current body occupancy;
        # repeated empty geometric search or code errors need a new method.
        rows = data.get('candidates',[])
        initial_road_failure = bool(rows and all(r.get('gate')=='road'
            and r.get('rejection',{}).get('sample')==0 for r in rows))
        broken = (data['gate']=='field_error' or (data['gate']=='field_wait'
            and data.get('generation_ms') is not None and not rows) or initial_road_failure
            or data.get('common_rejection')=='current_vehicle_road_support')
        self._round_broken_searches = getattr(self,'_round_broken_searches',0)+1 if broken else 0
        folder = os.environ.get('DIVERSITY_TRIAL')
        if self._round_broken_searches>=3 and folder:
            failure = dict(step=int(self.agent.step),now=float(manager._current_timestamp),
                gate=data['gate'],error=data.get('error'),consecutive=self._round_broken_searches,
                common_rejection=data.get('common_rejection'),initial_road_support=data.get('initial_road_support'),
                reason='Repeated empty geometric search or planner exception; stop and repair the common method')
            try:
                Path(folder,'planning_failure.json').write_text(json.dumps(failure,indent=2)+'\n')
            except OSError as error:
                data['failure_record_error'] = str(error)


def install(cls):
    from .own_motion import install as install_measured_turning
    install_measured_turning(lattice)
    from route_progress import install_field
    install_field(lattice, cls._planning_reference.__globals__)
    cls.joint_plan = joint_plan
    # Keep the ordinary same-frame telemetry, without the retired bank owner.
    cls.finish = Session.finish
    from .planner_backend import configure
    configure(cls)
