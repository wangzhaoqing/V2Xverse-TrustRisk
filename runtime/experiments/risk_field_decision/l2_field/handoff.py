"""Release bypass steering only to the route that actually owns the controller."""
import copy
import math

import numpy as np


def route_alignment(reference, extent=(2.45, 1.065), lane_width=3.5):
    """Measured ego-to-public-route cross-track and tangent heading errors.

    References use the common ego frame [right, forward]. The first route
    station is ahead of ego, so use its tangent's projection, not its radius.
    """
    p = np.asarray(reference, dtype=float)
    if p.shape != (10, 2) or not np.isfinite(p).all():
        return dict(ok=False, reason='public_route_missing')
    tangent = p[1]-p[0]
    length = float(np.linalg.norm(tangent))
    if length < .1 or tangent[1] <= 0.:
        return dict(ok=False, reason='public_route_not_forward')
    tangent /= length
    normal = np.array([tangent[1], -tangent[0]])
    lateral = abs(float(np.dot(p[0], normal)))
    heading = abs(math.degrees(math.atan2(tangent[0], tangent[1])))
    # A fixed 0.25 m center error prolonged low-speed ownership despite a
    # settled, fully contained vehicle. Bound center error AND actual projected
    # body margin; the nominal future footprint remains a separate road veto.
    length, width = extent
    half_body = length*abs(tangent[0])+width*abs(tangent[1])
    margin = .5*float(lane_width)-lateral-half_body
    ready = bool(lateral <= .35 and heading <= 5. and margin >= .15)
    return dict(ok=ready,
                reason='public_route_settled' if ready
                       else 'public_route_not_settled',
                lateral_error_m=lateral, heading_error_deg=heading,
                body_margin_m=float(margin), lane_width_m=float(lane_width))


def install(agent, manager, module):
    """Retain checked lane return/follow until nominal execution is aligned.

    The native handoff previously accepted two of four projected samples on
    the temporary lane. NAV_PP then steered straight across the lane at its
    2.5 m lookahead. No scene actor state enters this guard: only the same
    measured public navigation reference used by NAV_PP and existing road
    footprint validation. Native collision and manoeuvre arbitration remain.
    """
    aligned = manager._planner_route_aligned
    guarded = manager._guarded_forward_handoff_ready
    profiles = manager._motion_profiles_for_path

    def execution_ready(raw, ego):
        reference = agent._tr_recovery_route_path(agent.step)
        _, _, lane, _ = manager._current_waypoint_and_transform(ego)
        proof = (route_alignment(reference, manager._ego_extent(), lane.lane_width)
                 if lane is not None else dict(ok=False, reason='handoff_lane_missing'))
        if proof['ok']:
            road = module.validate_road(manager, raw, ego)
            proof.update(ok=bool(road['ok']), nominal_road=road)
            if not proof['ok']:
                proof['reason'] = 'nominal_execution_leaves_road'
        manager._field_handoff_proof = proof
        return proof['ok'], proof['reason']

    def planner_aligned(raw, ego, planner_target=None):
        ok, reason = aligned(raw, ego, planner_target=planner_target)
        if not ok:
            return ok, reason
        ready, why = execution_ready(raw, ego)
        return bool(ready), reason+':'+why

    def guarded_handoff(baseline, **kwargs):
        ready, reason = execution_ready(baseline.path.points, manager._current_ego_actor)
        if not ready:
            manager._post_bypass_forward_handoff_frames = 0
            return False, reason
        return guarded(baseline, **kwargs)

    def bounded_profiles(path):
        result = profiles(path)
        if manager._post_bypass_active and path.name == 'post_bypass_lane':
            # The native cruise profile used to escape the chosen bypass cap
            # as soon as the temporary lane was reached, before a safe rejoin.
            cap = getattr(manager, '_adaptive_speed_cap', None)
            cap = min(1.8, float(cap)) if cap is not None else 1.8
            result = [copy.copy(p) for p in result]
            for p in result:
                p.speed_cap = min(cap, float(getattr(p, 'speed_cap', cap)))
        return result

    manager._planner_route_aligned = planner_aligned
    manager._guarded_forward_handoff_ready = guarded_handoff
    manager._motion_profiles_for_path = bounded_profiles
