"""Optional public-route longitudinal candidate for a verified roadside obstruction."""
import importlib
import json
import time
from pathlib import Path

import numpy as np
from risk_field import ClearGate, LocalField

MAX_SPEED = 2.0
ORDINARY = {'l0_safe_planner_owned', 'l2_safe_replan:non_blocker_keep_only',
            'REC_CAND_V5_confirmed_nominal_stall_recovery',
            'l2_safe_replan:REC_CAND_V5_admissible_pool_fallback:non_blocker_keep_only'}


def corridor(field, candidate, dt, extent):
    """Require corroborated vehicles outside a padded longitudinal strip.
    Treat every other forecast, including either side of a disagreement, as a
    potential conflict. The ego envelope already covers latency and braking.
    """
    stationary = [m for m in field.modes if m['corroborated_stationary']]
    if not any(0. < m['xy'][1] < 18. for m in stationary):
        return False
    other = LocalField([m for m in field.modes if not m['corroborated_stationary']])
    if other.evaluate(candidate, dt, extent)[1] >= .18:
        return False
    # Extend the longitudinal envelope over the local forecast support so a
    # stopped lead vehicle cannot qualify as a laterally separated object.
    travel = max(np.linalg.norm(p, axis=1).max() for p in candidate.execution_bounds)
    reach = max(np.linalg.norm(m['xy']) + len(candidate.waypoints)*dt*np.linalg.norm(m['velocity'])
                + m['radius'] for m in stationary) + travel
    margin = max(.45, max(m['sigma'] for m in stationary))
    return not LocalField(stationary).evaluate(candidate, dt, (extent[0]+reach, extent[1]+margin),
                                                contact_only=True)[1]


def propose(agent, manager, module, streams, ego_speed):
    if not streams.dual_fresh or not manager._physical_predictions:
        return None, 'input'
    if not any(u.label == 0 and u.hits >= 3 for u in streams.cloud.uploads):
        return None, 'no_vehicle'
    actor = manager._current_ego_actor
    if actor.is_at_traffic_light() and str(actor.get_traffic_light_state()).lower() != 'green':
        return None, 'signal'
    points = agent._tr_recovery_route_path(agent.step)
    if points is None:
        return None, 'route_end'
    points = np.asarray(points)
    if points.shape != (10, 2) or not np.isfinite(points).all():
        return None, 'route_invalid'
    path = module.PathCandidate('public_progress', points, reason='verified_longitudinal_corridor')
    path.nominal_speed = min(MAX_SPEED, max(.8, ego_speed + .8))
    c = manager._combine_path_profile(path, module.MotionProfile('bounded_progress','cruise',1.,comfort_cost=.5))
    if not c.moving or c.endpoint_overrun:
        return None, 'kinematics'
    field = streams.cloud.for_ego(manager._current_timestamp, streams.origin, streams.yaw,
                                  [points, c.waypoints, *c.execution_bounds], len(points)*manager.planner_dt,
                                  manager._dynamic_stop_distance(ego_speed))
    if not corridor(field, c, manager.planner_dt, manager._ego_extent()):
        return None, 'field'
    manager._evaluate_candidate(c, manager._physical_predictions, actor)
    if (not c.metrics.admissible_safe or not c.path.legal or not c.road_check.get('ok')
            or not all(module.validate_road(manager, b, actor)['ok'] for b in c.execution_bounds)):
        return None, 'native_safety'
    manager._candidate_cost(c)
    return c, 'clear'


def install(agent):
    if hasattr(agent, '_progress_gate'):
        return
    gate = agent._progress_gate = ClearGate()
    manager = agent.infer.trust_risk_decision[0]
    streams = agent._risk_streams
    module = importlib.import_module(type(manager).__module__)
    native = manager._make_result
    trace = Path(__file__).with_name('route_progress.jsonl')

    def decide(level, state, mode, reason, selected, baseline, candidates, safe_candidates, shadow_best, ego_speed):
        start = time.perf_counter()
        now = manager._current_timestamp
        original = selected
        original_reason = reason
        candidate, why = None, 'protected'
        if (level <= 2 and reason in ORDINARY and ego_speed < MAX_SPEED + .5
                and selected.command_speed < MAX_SPEED and streams.policy.phase == 'driving'
                and not manager._lane_change_execution_active() and not manager._post_bypass_active):
            candidate, why = propose(agent, manager, module, streams, ego_speed)
        ready = gate.update(now, candidate is not None)
        if ready and candidate.command_speed > selected.command_speed + .1 and (
                not selected.metrics.preferred_safe or candidate.metrics.preferred_safe):
            selected = candidate
            candidates = list(candidates) + [candidate]
            safe_candidates = list(safe_candidates) + [candidate]
            level, state, mode, reason = module.LEVEL_REPLAN, module.STATE_REPLAN, 'recommended_trajectory', 'public_route_progress'
        latency = (time.perf_counter()-start)*1000.
        result = native(level,state,mode,reason,selected,baseline,candidates,safe_candidates,shadow_best,ego_speed)
        with trace.open('a') as f:
            f.write(json.dumps(dict(step=agent.step, original=original.name, original_reason=original_reason,
                                    original_speed=original.command_speed, proposed=selected.name,
                                    final=result.selected.name, ready=ready, gate=why, confirmed=gate.count,
                                    ms=latency),allow_nan=False)+'\n')
        return result
    manager._make_result = decide
