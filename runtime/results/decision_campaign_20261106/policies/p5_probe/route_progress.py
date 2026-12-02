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
    install_anticipation(agent)
    if hasattr(agent, '_progress_gate'):
        # REC_CAND_V5 installs after us on the first tick. Wrap its evaluator
        # on the next tick so its original recovery pool remains intact.
        if getattr(agent, '_recovery_candidate_installed', False):
            install_shadow(agent)
        return
    gate = agent._progress_gate = ClearGate()
    agent._progress_active = False
    handoff = ClearGate()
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
        active = agent._progress_active
        released = handoff.update(now, active and streams.dual_fresh and level <= 2
            and reason in ORDINARY and selected.path.name=='keep' and selected.metrics.preferred_safe
            and selected.command_speed>=.5 and ego_speed>=.5)
        if released:
            active = agent._progress_active = False
        allowed = (not released and level <= 2 and reason in ORDINARY and ego_speed < MAX_SPEED + .5
                and (active or selected.command_speed < MAX_SPEED) and streams.policy.phase == 'driving'
                and not manager._lane_change_execution_active() and not manager._post_bypass_active)
        pending = getattr(agent,'_progress_pending',None)
        cached = pending is not None and pending['step']==agent.step and pending['evaluated']
        if allowed:
            if cached:
                candidate,why = pending['candidate'],pending['gate']
            else:
                candidate,why = propose(agent, manager, module, streams, ego_speed)
        ready = gate.count>=3 if cached else gate.update(now,candidate is not None)
        if (allowed and ready and candidate is not None
                and (active or candidate.command_speed > selected.command_speed + .1)
                and (active or not selected.metrics.preferred_safe or candidate.metrics.preferred_safe)):
            selected = candidate
            candidates = list(candidates) + [candidate]
            safe_candidates = list(safe_candidates) + [candidate]
            level, state, mode, reason = module.LEVEL_REPLAN, module.STATE_REPLAN, 'recommended_trajectory', 'public_route_progress'
        latency = (time.perf_counter()-start)*1000.
        confirmed = gate.count
        result = native(level,state,mode,reason,selected,baseline,candidates,safe_candidates,shadow_best,ego_speed)
        agent._progress_active = result.selected.path.name=='public_progress' and result.level<3
        if not agent._progress_active and (active or result.selected is not selected or (not allowed and not cached)):
            gate.update(now,False)
        with trace.open('a') as f:
            f.write(json.dumps(dict(step=agent.step, original=original.name, original_reason=original_reason,
                                    original_speed=original.command_speed, proposed=selected.name,
                                    final=result.selected.name, ready=ready, gate=why, confirmed=confirmed,
                                    active_before=active,active_after=agent._progress_active,
                                    handoff=released,ms=latency),allow_nan=False)+'\n')
        return result
    manager._make_result = decide


def anticipation_support(actor, modes, clear_time):
    """Repeated ego evidence and fused-track agreement; RSU absence is unknown.

    This authorizes evaluation of a future navigation obstruction, never a
    collision-free assertion or direct lane-change/control permission.
    """
    if (actor.actor_type!='vehicle' or not actor.current_path_relevant
            or not actor.route_reference_path_relevant
            or not .3<actor.current_forward<=24. or abs(actor.current_right)>1.
            or not np.isfinite(actor.actor_speed) or actor.actor_speed>.45
            or np.isnan(actor.time_to_clear) or actor.time_to_clear<=clear_time):
        return None
    center=np.array([actor.current_right,actor.current_forward])
    if any(m['label']!=0 and np.linalg.norm(m['xy'])<18. for m in modes):
        return None
    support=[m for m in modes if m['source']=='ego' and m['label']==0
        and m['hits']>=5 and m['confidence']>=.65 and m['age']<=.25
        and np.linalg.norm(m['velocity'])<=.35 and np.linalg.norm(m['xy']-center)<=1.2]
    nearby_rsu=[m for m in modes if m['source']=='rsu' and np.linalg.norm(m['xy']-center)<=2.]
    if not support or any(m['label']!=0 or np.linalg.norm(m['velocity'])>.45 for m in nearby_rsu):
        return None
    best=min(support,key=lambda m:np.linalg.norm(m['xy']-center))
    return dict(track=int(best['track']),source='ego',hits=int(best['hits']),confidence=float(best['confidence']),
                rsu_target_observed=bool(nearby_rsu),native_actor=int(actor.actor_id))


def anticipation_boundary(manager, candidate, ego):
    """At initiation, inspect the source marking over the complete transition."""
    import carla
    reference=manager._route_reference
    if reference is None or not len(reference):return False
    world=ego.get_world();m=world.get_map();transform=ego.get_transform()
    source=m.get_waypoint(transform.location,project_to_road=False,lane_type=carla.LaneType.Driving)
    if source is None or source.is_junction or not manager._ego_centered_in_lane(ego,source):return False
    arc=manager._arc_length(np.vstack([np.zeros((1,2)),reference]))[1:]
    span=float(getattr(candidate.path,'completion_distance',manager.lane_change_completion_distance))+1.
    chosen=[source]
    for point in manager._local_to_world(reference[arc<=span],transform):
        wp=m.get_waypoint(carla.Location(float(point[0]),float(point[1]),transform.location.z),
                         project_to_road=False,lane_type=carla.LaneType.Driving)
        if wp is None or wp.is_junction or wp.lane_id!=source.lane_id:return False
        chosen.append(wp)
    return len(chosen)>1 and all(manager._lane_boundary_allows(wp,candidate.path.side)[0] for wp in chosen)


def install_anticipation(agent):
    if getattr(agent,'_anticipation_installed',False):return
    agent._anticipation_installed=True
    manager=agent.infer.trust_risk_decision[0];streams=agent._risk_streams
    module=importlib.import_module(type(manager).__module__)
    native_assess=manager._persistent_blocker_assessment
    native_evaluate=manager._evaluate_candidate
    state=dict(key=None,since=None,last=None,owner=None,ready=False)
    trace=Path(__file__).with_name('anticipation.jsonl')
    def log(value):
        value['step']=agent.step
        with trace.open('a') as stream:stream.write(json.dumps(value,allow_nan=False)+'\n')
    def assess(baseline,ego_speed,desired_speed=None):
        original,diag=native_assess(baseline,ego_speed,desired_speed)
        state['ready']=False
        ego=manager._current_ego_actor;now=manager._current_timestamp
        active=manager._lane_change_execution_active() or manager._post_bypass_active
        allowed=(not active and original is None and diag.get('reason')=='none'
                 and streams.dual_fresh and streams.policy.phase=='driving'
                 and (ego_speed>.3 or state['key'] is not None) and manager._route_reference is not None
                 and not manager._ego_in_junction(ego)
                 and not (ego.is_at_traffic_light() and str(ego.get_traffic_light_state()).lower()!='green'))
        matches=[]
        if allowed:
            field=streams.cloud.for_ego(now,streams.origin,streams.yaw,[manager._route_reference],
                                       len(baseline.waypoints)*manager.planner_dt,manager._dynamic_stop_distance(ego_speed))
            for actor in baseline.metrics.actor_risks:
                support=anticipation_support(actor,field.modes,manager.blocker_clear_time_threshold)
                desired=max(float(manager.desired_speed if desired_speed is None else desired_speed),ego_speed)
                if support and desired-actor.actor_speed>=manager.blocker_slow_speed_deficit:
                    matches.append((actor,support,desired))
        if not matches:
            owned_native=state['owner'] is not None and original is not None and original.actor_id==state['owner']
            state.update(key=None,since=None,last=now,ready=owned_native and bool(diag.get('confirmed')))
            if not active and not owned_native:state['owner']=None
            return original,diag
        actor,support,desired=min(matches,key=lambda r:r[0].current_forward)
        key=(actor.actor_id,support['track'])
        if key!=state['key'] or state['last'] is None or not 0<=now-state['last']<=.31:
            state.update(key=key,since=now)
        duration=now-state['since'];state['last']=now
        ready=duration+1e-6>=manager.blocker_confirm_time
        state.update(ready=ready,owner=actor.actor_id)
        actor.blocker_candidate=True;actor.blocker_confirmed=ready
        actor.blocker_kind='anticipated_stationary_vehicle';actor.blocker_duration=duration
        result=dict(confirmed=ready,reason='early_stationary_route_obstruction',kind=actor.blocker_kind,
                    duration=duration,time_to_clear=actor.time_to_clear,predicted_delay=actor.time_to_clear,
                    delay_cost=0.,actor_speed=actor.actor_speed,desired_speed=desired,
                    occupancy_radius=actor.blocker_occupancy_radius,occupancy_reason=actor.blocker_occupancy_reason)
        manager._confirmed_blocker=actor if ready else None;manager._confirmed_blocker_diag=result
        log(dict(kind='EVIDENCE',fresh=True,support=support,confirmed=ready,duration=duration,
                 required_duration=manager.blocker_confirm_time,forward=actor.current_forward))
        return actor,result
    def evaluate(candidate,predictions,ego_actor=None):
        result=native_evaluate(candidate,predictions,ego_actor)
        owner=state['owner']
        committed=owner is not None and ((manager._lane_change_execution_active()
            and getattr(manager,'_bypass_executing_actor_id',None)==owner)
            or (manager._post_bypass_active and getattr(manager,'_post_bypass_actor_id',None)==owner))
        affected=candidate.path.lane_change or (committed and candidate.moving and candidate.profile.kind!='stop')
        if not affected or not (state['ready'] or committed):return result
        native_safe=bool(candidate.metrics.admissible_safe)
        boundary=bool(committed or anticipation_boundary(manager,candidate,ego_actor))
        road=all(module.validate_road(manager,b,ego_actor)['ok'] for b in candidate.execution_bounds)
        field=streams.cloud.for_ego(manager._current_timestamp,streams.origin,streams.yaw,
            [candidate.path.points,candidate.waypoints,*candidate.execution_bounds],
            len(candidate.waypoints)*manager.planner_dt,manager._dynamic_stop_distance(manager._current_ego_speed))
        peak=float(field.evaluate(candidate,manager.planner_dt,manager._ego_extent())[1])
        extra_safe=streams.dual_fresh and boundary and road and peak<.18
        if not extra_safe:
            candidate.metrics.admissible_safe=False;candidate.metrics.preferred_safe=False
        log(dict(kind='LANE_FIELD',candidate=candidate.name,native_admissible=native_safe,
                 boundary=boundary,road=road,fresh=bool(streams.dual_fresh),peak=peak,
                 final_admissible=bool(candidate.metrics.admissible_safe),committed=committed))
        return result
    manager._persistent_blocker_assessment=assess
    manager._evaluate_candidate=evaluate


def install_shadow(agent):
    """Supply an L3 shadow option; native release confirmation retains control.

    A near-zero learned trajectory can be deemed safe then repeatedly stall on
    release. Offer the checked public-route path to that same release protocol.
    No state, release counter, emergency command or final gate is overwritten.
    """
    if getattr(agent, '_progress_shadow_installed', False):
        return
    agent._progress_shadow_installed = True
    manager = agent.infer.trust_risk_decision[0]
    streams = agent._risk_streams
    module = importlib.import_module(type(manager).__module__)
    evaluate = manager._evaluate_all
    choose = manager._choose_shadow_moving_candidate
    ordinary_choose = manager._choose_safe_candidate
    gate = getattr(agent,'_progress_gate',None)
    if gate is None:
        gate = agent._progress_gate = ClearGate()
    pending = [None, None]
    trace = Path(__file__).with_name('shadow_progress.jsonl')

    def append(candidates, predictions, ego_actor=None):
        result = evaluate(candidates, predictions, ego_actor=ego_actor)
        if pending[0] == agent.step:
            return result
        pending[:] = [agent.step, None]
        c, why = None, 'protected'
        active = getattr(agent,'_progress_active',False)
        evaluated = ((manager.state in ('TAKEOVER','HOLD') and manager._current_ego_speed < .3) or active)
        if (evaluated and manager._current_ego_speed < MAX_SPEED+.5
                and candidates and all(x.path.name in ('keep','keep_recovery') for x in candidates)
                and not manager._lane_change_execution_active() and not manager._post_bypass_active):
            c, why = propose(agent,manager,module,streams,manager._current_ego_speed)
        ready = gate.update(manager._current_timestamp,c is not None) if evaluated else False
        agent._progress_pending = dict(step=agent.step,evaluated=evaluated,candidate=c,gate=why)
        if ready:
            candidates.append(c)
            pending[1] = c
        with trace.open('a') as stream:
            stream.write(json.dumps(dict(kind='POOL',step=agent.step,state=manager.state,
                gate=why,ready=ready,confirmed=gate.count,appended=bool(ready)))+'\n')
        return result

    def select(candidates):
        selected, reason = choose(candidates)
        original = selected
        c = pending[1] if pending[0] == agent.step else None
        # Respect the native side-VRU reserve filter: the candidate must be
        # present in the exact shadow pool supplied by the native caller.
        if (c is not None and any(c is x for x in candidates)
                and (selected is None or (selected.command_speed < .2 and not selected.path.lane_change))):
            selected, reason = c, 'checked_public_route_shadow'
        with trace.open('a') as stream:
            stream.write(json.dumps(dict(kind='SELECTION',step=agent.step,
                original=None if original is None else original.name,
                final=None if selected is None else selected.name,
                changed=selected is not original))+'\n')
        return selected, reason

    def continue_active(candidates, baseline, actor):
        selected,reason = ordinary_choose(candidates,baseline,actor)
        c = pending[1] if pending[0]==agent.step else None
        # A preferred pool can contain only a stopped trajectory, omitting
        # this admitted continuation. Repair that ordinary selector omission,
        # as V5 does for its recovery candidate. Do not reopen native L3/VRU/
        # blocker branches: those return before this selector is called.
        repair = (getattr(agent,'_progress_active',False) and selected is None
            and reason in ('none','non_blocker_no_keep_candidate') and c is not None
            and c.metrics.admissible_safe and not manager._lane_change_execution_active()
            and not manager._post_bypass_active and not any(c is x for x in candidates))
        if repair:
            selected,reason = ordinary_choose(list(candidates)+[c],baseline,actor)
            reason = 'public_route_pool_continuation:'+reason
        with trace.open('a') as stream:
            stream.write(json.dumps(dict(kind='CONTINUATION',step=agent.step,repaired=bool(repair),
                selected=None if selected is None else selected.name))+'\n')
        return selected,reason
    manager._evaluate_all = append
    manager._choose_shadow_moving_candidate = select
    manager._choose_safe_candidate = continue_active
