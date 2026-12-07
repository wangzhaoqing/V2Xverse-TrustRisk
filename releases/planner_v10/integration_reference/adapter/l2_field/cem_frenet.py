"""CEM trajectory-parameter search for the native field planner.

Optimizes lateral goal, C2 transition length and commanded speed. This is a
trajectory-parameter CEM implementation, not MPPI or control-space MPC. Every
returned action still uses the common actual controller and full road/contact
selection. Only public route/map, observed field and own state are inputs.
"""
import time

import numpy as np

SAMPLES = 64
ITERATIONS = 3
ELITES = 12
SEED = 2000


def offsets(session, reference, shifts, actor):
    from .fast_round import legal_center_limits
    return sorted(set(list(shifts)+legal_center_limits(session, reference, actor)))


def _road_preview(session, candidates, actor):
    """Cheap proposal preference only; final whole-body road check is shared."""
    surface = session._round_road_surface
    association = surface.route_cursor.match
    nearest = association['segment_index']
    low,high = max(0,nearest-10),min(len(surface.route),nearest+61)
    topology = surface.corridor.context['topology']
    ids = {i for i,a in enumerate(topology['anchors']) if low<=a['route_index']<high}
    allowed = {(a['road_id'],a['section_index'],a['lane_id']) for i,a in enumerate(topology['anchors']) if i in ids}
    allowed.update((e['road_id'],e['section_index'],e['to_lane_id']) for e in topology['lateral_edges']
        if e['allowed'] and e['anchor_index'] in ids)
    paths = np.asarray([c.execution_bounds[-1] for c in candidates])
    pose = actor.get_transform()
    flat = paths.reshape(-1,2)
    world = session.manager._local_to_world(flat,pose)
    height = np.repeat(float(pose.location.z),len(world))
    delta = np.diff(paths,axis=1,prepend=np.zeros((len(paths),1,2)))
    angle = np.arctan2(delta[:,:,0],delta[:,:,1])+np.radians(float(pose.rotation.yaw))
    heading = np.c_[np.cos(angle.reshape(-1)),np.sin(angle.reshape(-1))]
    covered = surface.coverage(world,height,allowed,heading).reshape(paths.shape[:2])
    return 2.*(~covered).mean(axis=1)


def search(session, reference, shifts, cap, visibility_actor=None, field=None):
    from . import fast_round as common
    from .curve_fallback import geometry
    from .motion_family import geometry_model,candidate as make_candidate
    from .prepared_commands import prepare
    from .command_conditioning import retime
    from .pool_ranking import scores
    from .sampled_contact import contacts
    if field is None:
        raise ValueError('CEM requires the same-frame observed risk field')
    actor = session.manager._current_ego_actor
    rng = getattr(session,'_cem_random',None)
    if rng is None:
        rng = np.random.RandomState(SEED)
        session._cem_random = rng
    remaining = float(np.linalg.norm(np.diff(np.vstack(([0.,0.],reference)),axis=0),axis=1).sum())
    upper_join = min(16.,remaining)
    if upper_join<2.:
        upper_join = remaining
    if upper_join<.25:
        return
    lower = np.array([min(shifts),min(2.,upper_join),0.])
    upper = np.array([max(shifts),upper_join,float(cap)])
    warm = getattr(session,'_cem_warm',None)
    mean = np.clip(warm if warm is not None else [session.last_shift,min(8.,upper_join),cap],lower,upper)
    std = np.maximum((upper-lower)/3.,[.15,.25,.2])
    floor = np.array([.15,.25,.2])
    curvature = common.lattice._current_curvature(session.manager)
    all_values,stats = [],[]
    # Same physical brake/hold fallback as the reference planner; do not use
    # its moving grid as an unlabelled fallback for this method.
    fallback_pool = getattr(common,'_cem_brake_pool',None) or getattr(common,'_reference_action_pool',None)
    fallback = next(fallback_pool(session,reference,shifts,cap),None) if fallback_pool is not None else None
    if fallback is not None and fallback[1].path.name=='common_measured_steering_brake':
        all_values.append(fallback)
    seen = set()
    begin = time.perf_counter()
    for iteration in range(ITERATIONS):
        parameters = np.clip(rng.normal(mean,std,size=(SAMPLES,3)),lower,upper)
        parameters[0] = mean
        parameters[1] = np.clip([session.last_shift,min(8.,upper_join),cap],lower,upper)
        parameters[2] = np.clip([0.,min(8.,upper_join),0.],lower,upper)
        values,actual = [],[]
        for shift,join,target in parameters:
            shape = geometry(reference,float(shift),float(join),curvature)
            if shape is None:
                continue
            model = geometry_model(session.manager,shape,common.lattice.L2_MOVING_LATERAL_LIMIT_MPS2)
            if model is None:
                continue
            target_cap,visibility = cap,None
            if visibility_actor is not None:
                target_cap,visibility = common.visibility_limit(session,visibility_actor,shape,cap,field)
            value = make_candidate(session.module,model,min(float(target),target_cap))
            value._round_prepared,_ = prepare(session,value,None)
            value = retime(session,value)
            if value is None or (not value.moving and value.command_speed>=.1):
                continue
            value.path.name = 'cem_C2_{:+.3f}_join_{:.3f}'.format(shift,join)
            value.path.requested_offset_m = float(shift)
            value.path.transition_m = float(join)
            value._round_visibility = visibility
            # Search cannot exploit a risk field that did not cover its path.
            roi = np.asarray(session.frame['roi_bounds'])
            executed = np.vstack([value.waypoints]+list(value.execution_bounds))
            if np.any(executed<roi[0]) or np.any(executed>roi[1]):
                continue
            values.append((float(shift),value))
            actual.append([float(shift),float(join),float(value.command_speed)])
        if not values:
            stats.append(dict(iteration=iteration,feasible_kinematic_proposals=0))
            continue
        candidates = [v for _,v in values]
        risk = scores(field,candidates,session.manager.planner_dt,session._effective_extent)
        advancement = common.route_progress(reference,[v.waypoints[-1] for v in candidates])
        costs = np.array([common.action_cost(session,v,shift,adv,*r)[0]
            for (shift,v),adv,r in zip(values,advancement,risk)])
        costs += _road_preview(session,candidates,actor)
        sampled = contacts(field,candidates,session.manager.planner_dt,session._effective_extent)
        costs += 1000.*sampled
        elites = np.argsort(costs,kind='stable')[:min(ELITES,len(costs))]
        selected = np.asarray(actual)[elites]
        mean = .3*mean+.7*selected.mean(axis=0)
        std = np.maximum(floor,.3*std+.7*selected.std(axis=0))
        stats.append(dict(iteration=iteration,feasible_kinematic_proposals=len(values),
            sampled_contacts=int(sampled.sum()),best_proposal_cost=float(costs[elites[0]]),
            mean=mean.tolist(),std=std.tolist()))
        for shift,value in values:
            key = (value.path.points.tobytes(),float(value.command_speed))
            if key not in seen:
                all_values.append((shift,value))
                seen.add(key)
    session._cem_warm = mean
    session.frame['trajectory_optimizer'] = dict(method='CEM_FRENET_NATIVE_V1',
        samples_per_iteration=SAMPLES,iterations=ITERATIONS,elite_count=ELITES,seed=SEED,
        optimized_variables=['lateral_goal_m','C2_transition_m','command_speed_mps'],
        iterations_log=stats,returned_candidates=len(all_values),
        proposal_ms=1000.*(time.perf_counter()-begin),
        final_road_and_continuous_contact='unchanged common selector',
        scope='trajectory-parameter CEM with geometric tracking; not MPPI or control MPC')
    for value in all_values:
        yield value


def configure(cls):
    from . import fast_round
    if fast_round.action_pool is not search:
        fast_round._cem_brake_pool = fast_round.action_pool
    fast_round.action_pool = search
    cls.optimizer_offsets = offsets
    cls.proposal_method = 'CEM_FRENET_NATIVE_V1'
