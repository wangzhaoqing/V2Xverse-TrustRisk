"""Forward map connectivity and sampled lane-boundary checks.

Consumes a map and ego localization only; never queries other actor truth.
Map metadata is evidence: missing permission never authorizes a lane crossing.
"""
import math
import numpy as np


def xy(wp):
    p = wp.transform.location
    return np.array([p.x, p.y], dtype=float)


def forward(wp):
    f = wp.transform.get_forward_vector()
    return np.array([f.x, f.y], dtype=float)


def sample_polyline(points, spacing=.4):
    p = np.asarray(points, dtype=float)
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    valid = np.r_[True, np.diff(arc) > 1e-6]
    if arc[-1] < 1e-5:
        return p[:1]
    distance = np.linspace(0., arc[-1], int(math.ceil(arc[-1]/spacing))+1)
    return np.stack([np.interp(distance, arc[valid], p[valid, i]) for i in (0, 1)], -1)


def connected_reference(manager, ego, target, distance=20.):
    """Only next() edges; a route target disambiguates branching connectors.

    This is a local route reference, not a replacement for the global route.
    Never choose an unobserved branch from list order or ego-relative left.
    """
    _, pose, start, _ = manager._current_waypoint_and_transform(ego)
    if start is None or not manager._lane_type_is_driving(start):
        return None, 'map_reference_missing'
    ego_forward = pose.get_forward_vector()
    if np.dot(forward(start), [ego_forward.x, ego_forward.y]) < .25:
        return None, 'ego_opposes_driving_lane'
    goal = None
    if target is not None:
        local = np.asarray(target,dtype=float).reshape(2).copy()
        if manager.planner_coord_order == 'right_negative_forward':
            local[1] *= -1.
        if not np.all(np.isfinite(local)) or local[1] < -.5:
            return None, 'navigation_target_behind'
        goal = manager._local_to_world(local[None, :], pose)[0]
    chain, cursor = [start], start
    seen = set()
    for _ in range(int(distance)+1):
        try:
            options = [w for w in cursor.next(1.) if manager._lane_type_is_driving(w)
                       and np.dot(forward(cursor), forward(w)) > .7]
        except Exception:
            break
        # Deduplicate exact topology samples, not lanes that share road ids.
        unique = {}
        for w in options:
            key = (manager._lane_key(w), round(float(w.s), 2))
            if key not in seen:
                unique[key] = w
        options = list(unique.values())
        if not options:
            break
        if len(options) > 1:
            if goal is None or np.linalg.norm(goal-xy(cursor)) < 2.:
                break
            def goal_cost(w):
                # Look through short identical connector prefixes.
                terminal = w
                for _ in range(6):
                    nxt = terminal.next(1.)
                    if len(nxt) != 1:
                        break
                    terminal = nxt[0]
                return float(np.linalg.norm(xy(terminal)-goal))
            ranked = sorted((goal_cost(w), i, w) for i,w in enumerate(options))
            if ranked[1][0]-ranked[0][0] < .25:
                break
            cursor = ranked[0][2]
        else:
            cursor = options[0]
        key = (manager._lane_key(cursor), round(float(cursor.s), 2))
        seen.add(key)
        chain.append(cursor)
    if len(chain) < 4:
        return None, 'no_unambiguous_forward_connector'
    local = manager._world_to_local(np.array([xy(w) for w in chain[1:]]), pose)
    if local[0,1] < -.25:
        return None, 'reference_initially_behind'
    return local, 'connected_navigation_reference'


def validate_road(manager, points, ego):
    """Check driving direction and body crossing at every sampled station.

    A currently straddling vehicle may reduce its existing boundary overlap;
    it may not increase it, or establish a new solid-boundary violation.
    Ordinary next-road/section transitions are not lateral lane changes.
    """
    if ego is None:
        return {'ok': True, 'reason': 'offline_without_map', 'samples': 0}
    try:
        context = getattr(manager, '_road_validation_context', None)
        if context is None:
            context = (ego.get_world().get_map(), ego.get_transform())
            manager._road_validation_context = context
        road_map, pose = context
        world = manager._local_to_world(np.vstack([np.zeros((1,2)), points]), pose)
        samples = sample_polyline(world)
        length, width = manager._ego_extent()
        last_heading = np.array([pose.get_forward_vector().x, pose.get_forward_vector().y])
        initial_excess = {}
        terminal_excess = {}
        previous = None
        for i, centre in enumerate(samples):
            terminal_excess = {}
            step = samples[min(i+1, len(samples)-1)]-centre
            if np.linalg.norm(step) > 1e-4:
                heading = step/np.linalg.norm(step)
            else:
                heading = last_heading
            location = manager._make_carla_location(centre[0], centre[1], pose.location.z)
            wp = road_map.get_waypoint(location, project_to_road=False)
            if wp is None or not manager._lane_type_is_driving(wp):
                return dict(ok=False, reason='outside_driving_lane', sample=i)
            direction = float(np.dot(heading, forward(wp)))
            # A normal connected 90-degree turn rotates with road direction;
            # it is not rejected merely for rotating relative to initial ego.
            if direction < .25:
                return dict(ok=False, reason='opposes_lane_direction', sample=i, dot=direction,
                            lane=manager._lane_key(wp))
            if previous is not None and manager._lane_key(previous) != manager._lane_key(wp):
                # Same-road lane changes must cross the *current* boundary.
                if previous.road_id == wp.road_id and previous.section_id == wp.section_id:
                    right = previous.transform.get_right_vector()
                    side = 'right' if np.dot(xy(wp)-xy(previous), [right.x,right.y]) > 0 else 'left'
                    allowed, info = manager._lane_boundary_allows(previous, side)
                    if not allowed:
                        return dict(ok=False, reason='forbidden_lane_transition', sample=i,
                                    boundary=info, side=side)
            right = np.array([-heading[1], heading[0]])
            # Front/middle/rear stations: footprint, not just centre points.
            for along in (-length, 0., length):
                station = centre + along*heading
                station_wp = road_map.get_waypoint(manager._make_carla_location(
                    station[0], station[1], pose.location.z), project_to_road=False)
                if station_wp is None or not manager._lane_type_is_driving(station_wp):
                    return dict(ok=False, reason='body_leaves_driving_surface', sample=i)
                road_right = station_wp.transform.get_right_vector()
                road_right = np.array([road_right.x,road_right.y])
                lateral = float(np.dot(station-xy(station_wp), road_right))
                projected_width = width*abs(float(np.dot(right,road_right)))
                for side, sign in (('left',-1.), ('right',1.)):
                    excess = sign*lateral + projected_width + .05 - float(station_wp.lane_width)*.5
                    if excess <= 0:
                        continue
                    allowed, info = manager._lane_boundary_allows(station_wp, side)
                    target = (station_wp.get_left_lane() if side=='left' else station_wp.get_right_lane())
                    valid, _, _ = manager._adjacent_lane_valid(station_wp, target, side)
                    if allowed and valid:
                        continue
                    key = (manager._lane_key(station_wp), side)
                    if i == 0:
                        initial_excess[key] = max(excess, initial_excess.get(key,0.))
                    elif excess > initial_excess.get(key,0.)+.01:
                        return dict(ok=False, reason='body_crosses_forbidden_boundary', sample=i,
                                    side=side, boundary=info, excess=excess)
                    terminal_excess[key] = max(excess, terminal_excess.get(key,0.))
            previous, last_heading = wp, heading
        if len(samples)>3:
            for key,amount in initial_excess.items():
                if terminal_excess.get(key,0.) >= amount-.01:
                    return dict(ok=False,reason='boundary_overlap_not_recovering',lane=key[0],side=key[1])
        return dict(ok=True, reason='sampled_driving_and_boundaries', samples=len(samples))
    except Exception as exc:
        return dict(ok=False, reason='map_validation_unavailable', detail=str(exc))
