"""Extend the native legal lane pool with smoother paths and explicit speed caps."""
import json
import inspect
import copy
from pathlib import Path
from textwrap import dedent
from types import MethodType

import numpy as np

class LaneFootprintMap:
    """Resolve a null nearest-lane lookup only inside a permitted neighbour footprint."""
    def __init__(self, manager, road_map):
        self.manager = manager
        self.road_map = road_map

    def get_waypoint(self, location, project_to_road=False):
        point = self.road_map.get_waypoint(location,project_to_road=project_to_road)
        if point is not None or project_to_road:
            return point
        near = self.road_map.get_waypoint(location,project_to_road=True)
        if near is None or not self.manager._lane_type_is_driving(near):
            return None
        for side, neighbour in (('left',near.get_left_lane()),('right',near.get_right_lane())):
            allowed, _ = self.manager._lane_boundary_allows(near,side)
            valid, _, _ = self.manager._adjacent_lane_valid(near,neighbour,side)
            if not allowed or not valid:
                continue
            center = neighbour.transform.location
            right = neighbour.transform.get_right_vector()
            forward = neighbour.transform.get_forward_vector()
            dx,dy = location.x-center.x,location.y-center.y
            lateral = abs(dx*right.x+dy*right.y)
            longitudinal = abs(dx*forward.x+dy*forward.y)
            if lateral <= .5*neighbour.lane_width and longitudinal <= .05:
                return neighbour
        return None


def install(agent, manager, module):
    road_check = module.validate_road
    def check_road(owner, points, ego):
        if ego is None:
            return road_check(owner,points,ego)
        context = getattr(owner,'_road_validation_context',None)
        if context is None:
            context = (ego.get_world().get_map(),ego.get_transform())
        owner._road_validation_context = (LaneFootprintMap(owner,context[0]),context[1])
        try:
            return road_check(owner,points,ego)
        finally:
            owner._road_validation_context = context
    module.validate_road = check_road
    # The cached target anchor is at the ego station. Every requested path
    # station, including the first, needs its own forward topology step.
    source = dedent(inspect.getsource(manager._build_committed_target_continuation_path))
    marker = '        if index > 0:'
    if source.count(marker) != 1:
        raise ValueError('Unexpected committed-path sampling loop')
    namespace = dict(vars(module))
    exec(compile(source.replace(marker,'        if step > 0.:'),
                 '<adaptive_forward_continuation>','exec'),namespace)
    manager._build_committed_target_continuation_path = MethodType(
        namespace['_build_committed_target_continuation_path'],manager)
    native_continuation = manager._build_committed_target_continuation_path
    original = manager._generate_lane_trajectory_candidates
    commit = manager._commit_manoeuvre
    reject_lane = manager._blocker_lane_candidate_reject_reason
    default_distance = manager.lane_change_completion_distance
    trace = Path(__file__).resolve().parent.parent/'bypass_candidates.jsonl'
    manager._adaptive_pool = []
    manager._adaptive_distance = None
    manager._adaptive_speed_cap = None
    manager._adaptive_world_path = None
    manager._adaptive_target_key = None
    manager._adaptive_progress = 0.
    reached = manager._physical_lane_change_target_reached
    follow_path = manager._build_current_lane_follow_path
    profiles = manager._motion_profiles_for_path
    native_cost = manager._candidate_cost
    yield_actor = manager._post_bypass_yield_actor
    release_source = manager._release_stale_source_commitment
    begin_return = manager._begin_post_bypass_rejoin
    target_anchor = manager._committed_target_anchor_waypoint

    def committed_anchor(ego):
        if not (manager._lane_change_returning_to_source and manager._lane_change_execution_active()):
            return target_anchor(ego)
        previous_side = manager._post_bypass_side
        manager._post_bypass_side = manager._active_committed_target_side()
        try:
            return target_anchor(ego)
        finally:
            manager._post_bypass_side = previous_side

    def release_stale(baseline,speed):
        if manager._lane_change_returning_to_source and manager._lane_change_execution_active():
            # Being centred in the temporary lane is expected at the beginning
            # of a return. It cannot authorize an abort to nominal steering.
            manager._release_source_since=None
            return
        return release_source(baseline,speed)

    def post_yield(candidate):
        if candidate is None or not candidate.metrics.admissible_safe:
            return yield_actor(candidate)
        retained=[]
        for actor in candidate.metrics.actor_risks:
            separated_original = (
                actor.actor_id==manager._post_bypass_actor_id and actor.actor_type=='vehicle'
                and np.isfinite(actor.actor_speed) and actor.actor_speed<=manager.blocker_stationary_speed
                and not actor.current_path_relevant and not actor.hard_violation
                and not actor.moving_toward_corridor and actor.min_clearance>=manager.admissible_clearance)
            if not separated_original:
                retained.append(actor)
        probe=copy.copy(candidate)
        probe.metrics=copy.copy(candidate.metrics)
        probe.metrics.actor_risks=retained
        return yield_actor(probe)

    def candidate_cost(candidate):
        result = native_cost(candidate)
        if hasattr(candidate,'adaptive_distance'):
            # Among equally safe, legal options, establish the target lane earlier.
            penalty = .2*candidate.adaptive_distance
            candidate.cost += penalty
            candidate.cost_terms['transition_distance'] = penalty
        return candidate.cost

    def target_reached(ego):
        if not reached(ego):
            return False
        pose = ego.get_transform()
        lane = ego.get_world().get_map().get_waypoint(ego.get_location(),project_to_road=True)
        right = lane.transform.get_right_vector()
        forward = pose.get_forward_vector()
        own_right = pose.get_right_vector()
        offset = abs((pose.location.x-lane.transform.location.x)*right.x+
                     (pose.location.y-lane.transform.location.y)*right.y)
        length,width = manager._ego_extent()
        half_width = length*abs(forward.x*right.x+forward.y*right.y)+width*abs(
            own_right.x*right.x+own_right.y*right.y)
        return offset+half_width+.05 <= .5*lane.lane_width

    def smooth_follow(raw,ego,preserve_bypass_topology=False):
        path,reason = follow_path(raw,ego,preserve_bypass_topology)
        if path is None or manager._adaptive_distance is None:
            return path,reason
        pose = ego.get_transform()
        if preserve_bypass_topology:
            anchor,_ = manager._committed_target_anchor_waypoint(ego)
        else:
            anchor = ego.get_world().get_map().get_waypoint(ego.get_location(),project_to_road=True)
        if anchor is None:
            return None,'adaptive_follow_anchor_missing'
        point = anchor.transform.location
        local = manager._world_to_local(np.array([[point.x,point.y]]),pose)[0]
        arc = manager._arc_length(np.vstack(([0.,0.],path.points)))[1:]
        blend = manager._quintic_blend(np.clip(arc/4.,0.,1.))
        path.points = path.points-(1.-blend[:,None])*local
        return path,reason

    def motion_profiles(path):
        result = profiles(path)
        if manager._adaptive_distance is not None and path.name=='post_bypass_lane':
            for speed in (.8,1.2,1.8):
                profile = module.MotionProfile('adaptive_follow_{:.1f}'.format(speed),'cruise',1.,comfort_cost=.5)
                profile.speed_cap = speed
                result.append(profile)
        return result

    def continuation(raw,ego):
        path, reason = native_continuation(raw,ego)
        world_path = manager._adaptive_world_path
        if (path is None or world_path is None or
                manager._adaptive_target_key != manager.lane_change_target_lane_key):
            return path,reason
        pose = ego.get_transform()
        position = np.array([pose.location.x,pose.location.y])
        delta = np.diff(world_path,axis=0)
        lengths = np.linalg.norm(delta,axis=1)
        arc = np.r_[0.,np.cumsum(lengths)]
        u = np.clip(np.sum((position-world_path[:-1])*delta,axis=1)/np.maximum(lengths**2,1e-9),0.,1.)
        projections = world_path[:-1]+u[:,None]*delta
        index = int(np.argmin(np.linalg.norm(projections-position,axis=1)))
        progress = max(manager._adaptive_progress,arc[index]+u[index]*lengths[index])
        manager._adaptive_progress = progress
        if arc[-1]-progress < 3.:
            return path,reason
        fractions = np.linspace(.1,1.,len(raw))
        if manager._adaptive_distance == 9. and len(raw)==10:
            fractions = np.array([.04,.09,.15,.22,.30,.40,.53,.68,.84,1.])
        stations = progress+fractions*(arc[-1]-progress)
        world = np.column_stack([np.interp(stations,arc,col) for col in world_path.T])
        path.points = manager._world_to_local(world,pose)
        path.reason += ':committed_world_reference'
        return path,reason

    def reject(candidate,blocker):
        reason = reject_lane(candidate,blocker)
        if reason == 'ok' and hasattr(candidate,'adaptive_distance'):
            feasible, _, why = manager._bypass_lane_change_required_forward(candidate,blocker)
            if not feasible:
                return 'adaptive_forward_room:' + why
        return reason

    def generate(raw, ego, allowed_sides=('left', 'right')):
        active = manager._lane_change_execution_active()
        distance = manager._adaptive_distance if active else None
        manager.lane_change_completion_distance = distance or default_distance
        native = original(raw, ego, allowed_sides)
        added = []
        if active and manager._adaptive_speed_cap is not None:
            # Continue toward the committed lane with its selected transition and cap.
            limited = []
            for c in native:
                if c.path.target_lane_key == manager.lane_change_target_lane_key:
                    c.profile.speed_cap = manager._adaptive_speed_cap
                    c = manager._combine_path_profile(c.path, c.profile)
                limited.append(c)
            native = limited
        lengths = (distance,) if distance is not None else (9., 10., 12.)
        for length in lengths:
            manager.lane_change_completion_distance = length
            templates = native if active else original(raw, ego, allowed_sides)
            paths = {}
            for c in templates:
                paths.setdefault((c.path.side, c.path.target_lane_key), c.path)
            for path in paths.values():
                if not active and length == 9. and manager._route_reference is not None:
                    stations = np.array([.04,.09,.15,.22,.30,.40,.53,.68,.84,1.])
                    reference = manager._resample_by_progress(
                        np.vstack(([0.,0.],manager._route_reference)),stations)
                    path, _ = manager._build_lane_change_path(reference,ego,path.side)
                    if path is None:
                        continue
                # Keep the original lane identity and markings from CARLA topology.
                for speed in (.8, 1.2, 1.8):
                    if active and manager._adaptive_speed_cap is not None and speed > manager._adaptive_speed_cap:
                        continue
                    profile = module.MotionProfile('adaptive_{:.0f}m_{:.1f}mps'.format(length,speed),
                                                   'cruise', 1., comfort_cost=.5)
                    profile.speed_cap = speed
                    c = manager._combine_path_profile(path,profile)
                    c.adaptive_distance = length
                    c.adaptive_cap = speed
                    added.append(c)
        manager.lane_change_completion_distance = distance or default_distance
        manager._adaptive_pool = native + added
        return manager._adaptive_pool

    def committing(candidate, blocker_actor_id=None):
        starting = (candidate is not None and candidate.path.lane_change
                    and not manager._lane_change_execution_active())
        if starting:
            manager._adaptive_world_path = None
            manager._adaptive_target_key = None
            manager._adaptive_progress = 0.
            manager._adaptive_distance = None
            manager._adaptive_speed_cap = None
            manager.lane_change_completion_distance = default_distance
        if candidate is not None and hasattr(candidate, 'adaptive_distance'):
            if starting:
                local = np.vstack(([0.,0.],candidate.path.points))
                manager._adaptive_world_path = manager._local_to_world(
                    local,manager._current_ego_actor.get_transform())
                manager._adaptive_target_key = candidate.path.target_lane_key
                manager._adaptive_progress = 0.
            manager._adaptive_distance = candidate.adaptive_distance
            manager._adaptive_speed_cap = candidate.adaptive_cap
            manager.lane_change_completion_distance = candidate.adaptive_distance
        return commit(candidate,blocker_actor_id)

    def return_candidate(raw,predictions,ego):
        current_key,_ = manager._current_lane_identity(ego)
        original_keys = set(manager._post_bypass_source_forward_keys)
        if manager._post_bypass_source_lane_key is not None:
            original_keys.add(manager._post_bypass_source_lane_key)
        if current_key in original_keys:
            return None,'already_on_original_lane'
        side = 'right' if manager._post_bypass_side == 'left' else 'left'
        # Use the full connected navigation reference, rather than the short
        # low-speed follow path, to complete a gentle forward return.
        pool = [c for c in generate(raw,ego,(side,))
                if getattr(c,'adaptive_distance',None)==12.
                and c.adaptive_cap<=1.2 and c.path.target_lane_key in original_keys]
        manager._adaptive_pool = pool
        manager._evaluate_all(pool,predictions,ego_actor=ego)
        safe = [c for c in pool if c.moving and c.metrics.admissible_safe]
        if not safe:
            return None,'adaptive_return_no_safe_long_path'
        selected = max(safe,key=lambda c:(c.metrics.preferred_safe,c.command_speed))
        return selected,'adaptive_smooth_forward_rejoin'

    def begin_rejoin(candidate,ego):
        started = begin_return(candidate,ego)
        if started and hasattr(candidate,'adaptive_distance'):
            # Normal bypass completion clears this execution-side member.
            # Native continuation inverts it for a return to the source lane.
            manager._bypass_executing_side = manager._post_bypass_side
            manager._adaptive_world_path = manager._local_to_world(
                np.vstack(([0.,0.],candidate.path.points)),ego.get_transform())
            manager._adaptive_target_key = candidate.path.target_lane_key
            manager._adaptive_progress = 0.
            manager._adaptive_distance = candidate.adaptive_distance
            manager._adaptive_speed_cap = candidate.adaptive_cap
            manager.lane_change_completion_distance = candidate.adaptive_distance
        return started

    evaluate_all = manager._evaluate_all

    def evaluate(candidates,predictions,ego_actor=None):
        result = evaluate_all(candidates,predictions,ego_actor)
        pool = [c for c in candidates if c.path.lane_change or c.path.name=='post_bypass_lane']
        if pool:
            rows=[]
            for c in pool:
                metrics=c.metrics
                actor=metrics.critical_actor
                rows.append(dict(name=c.name,side=c.path.side,speed=float(c.command_speed),
                    transition=getattr(c,'adaptive_distance',default_distance),
                    geometry=c.path.points.tolist(),xy=c.waypoints.tolist(),
                    safe=bool(metrics.admissible_safe),road=c.road_check,
                    static_rejection=getattr(c,'static_path_rejection',None),
                    actor_id=actor.actor_id,gap=actor.min_clearance,ttc=actor.min_ttc,
                    risk=actor.max_risk,reason=actor.reason,
                    execution_bounds=[p.tolist() for p in c.execution_bounds]))
            with trace.open('a') as stream:
                stream.write(json.dumps(module.MultiLevelDecisionManager._json_safe(
                    dict(step=agent.step,active=manager._lane_change_execution_active(),candidates=rows)),
                    allow_nan=False)+'\n')
        return result

    manager._generate_lane_trajectory_candidates = generate
    manager._commit_manoeuvre = committing
    manager._evaluate_all = evaluate
    manager._blocker_lane_candidate_reject_reason = reject
    manager._build_committed_target_continuation_path = continuation
    manager._physical_lane_change_target_reached = target_reached
    manager._build_current_lane_follow_path = smooth_follow
    manager._motion_profiles_for_path = motion_profiles
    manager._candidate_cost = candidate_cost
    manager._post_bypass_yield_actor = post_yield
    manager._release_stale_source_commitment = release_stale
    manager._post_bypass_return_candidate = return_candidate
    manager._begin_post_bypass_rejoin = begin_rejoin
    manager._committed_target_anchor_waypoint = committed_anchor
