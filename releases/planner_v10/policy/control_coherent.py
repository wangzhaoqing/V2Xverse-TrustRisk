"""Risk-active MPPI whose sampled, predicted and executed controls coincide.

Only own motion, public route/road and observed forecasts enter this module.
It is a project control-consistent MPPI adaptation, not a paper reproduction.
"""
import time
import numpy as np
import torch
from .multimodal_field import FieldProblem
from .mppi_native import DT, HORIZON, SEED
from .mppi_route_guides import programmes
from .road_window import LongRoadPreference
from .path_guide import Guide


class ControlProblem(FieldProblem):
    ROAD_CLASS = LongRoadPreference
    def __init__(self, session, *args, **kwargs):
        super().__init__(session, *args, **kwargs)
        actor = session.manager._current_ego_actor
        pose, velocity = actor.get_transform(), actor.get_velocity()
        forward, right = pose.get_forward_vector(), pose.get_right_vector()
        self.initial[3] = max(0., velocity.x*forward.x+velocity.y*forward.y)
        self.side_speed = velocity.x*right.x+velocity.y*right.y
        # Map continuation supplies prediction support, never a new destination.
        # The existing28m spatial horizon is capped at the published route end.
        self.destination = None
        match = getattr(session.manager, '_round_route_match', None) or {}
        route = getattr(session, '_published_world_route', None)
        if route and float(match.get('remaining_m', float('inf'))) <= 28.:
            endpoint = np.asarray([[q['x'], q['y']] for q in route[-2:]])
            local = np.asarray(session.manager._world_to_local(endpoint, pose), dtype=float)
            self.destination = local[-1]
            tangent = local[-1]-local[-2]
            self.destination_heading = float(np.arctan2(tangent[0], tangent[1]))
        self.guide = Guide(self)

    def substep(self, state, action, first=False):
        steer = state[..., 5] if first else action[..., 0]
        longitudinal = state[..., 6] if first else action[..., 1]
        desired = torch.tan(steer*self.maximum*self.steering_scale(state[..., 3]))/self.wheelbase
        curvature = state[..., 4]+.25*(desired-state[..., 4])
        acceleration = 4.*torch.clamp(longitudinal, min=0.)-8.*torch.clamp(-longitudinal, min=0.)
        speed = torch.clamp(state[..., 3]+.05*acceleration, min=0.)
        mean_speed = .5*(state[..., 3]+speed)
        heading = state[..., 2]+.05*mean_speed*curvature
        middle = .5*(state[..., 2]+heading)
        result = torch.stack((state[..., 0]+.05*mean_speed*torch.sin(middle),
            state[..., 1]+.05*mean_speed*torch.cos(middle), heading, speed, curvature,
            action[..., 0], action[..., 1], state[..., 7]+.05), -1)
        # Match the existing actual-command prefix's own measured lateral
        # motion for its first hold. Decay thereafter; no actor truth used.
        side = self.side_speed*torch.exp(-torch.clamp(state[..., 7]-.2, min=0.)/.4)
        result = result.clone()
        result[..., 0] += .05*side*torch.cos(state[..., 2])
        result[..., 1] -= .05*side*torch.sin(state[..., 2])
        return result

    def terminal_cost(self, states, actions):
        # The long, body-feasible guide supplies navigation progress. Dynamic
        # risk remains evaluated at the original forecast timestamps.
        xy=states[...,:,:2];reference=self.guide.reference
        if len(reference)==1:
            error=xy-reference[0]
            d2=error.square().sum(-1)
            station=reference[0].norm()-d2.sqrt()
            desired_heading=self.destination_heading
        else:
            delta=reference[1:]-reference[:-1];length=delta.norm(dim=-1).clamp(min=1e-6)
            relative=xy[...,None,:]-reference[:-1]
            fraction=torch.clamp((relative*delta).sum(-1)/length.square(),0.,1.)
            errors=relative-fraction[...,None]*delta
            d2,index=errors.square().sum(-1).min(-1)
            arc=torch.cat((self.tensor([0.]),torch.cumsum(length,0)))
            station=arc[index]+torch.gather(fraction,-1,index[...,None]).squeeze(-1)*length[index]
            desired_heading=torch.atan2(delta[index,0],delta[index,1])
        mean=(station.sum(-1)-.5*station[...,-1])*.1
        progress=-(station[...,-1]+2.*mean)/(2.*max(1.,self.cap))
        risk=self.field.query(states[...,:10,:3],states[...,:10,7])
        collision=(risk>=1.-1e-6).to(states.dtype)
        exposure=.6*risk.mean(-1)+1.2*risk.max(-1)[0]+60.*collision.max(-1)[0]+20.*collision.mean(-1)
        cruise=((states[...,:10,3]-self.cap)/max(1.,self.cap)).square().mean(-1)
        heading=1.-torch.cos(states[..., :,2]-desired_heading)
        following=.5*(d2.mean(-1)+d2[...,-1])/(3.5**2)+.25*(heading.mean(-1)+heading[...,-1])
        controls=states[...,:10,5:7];prior=self.initial[5:7].expand(controls.shape[:-2]+(1,2))
        changes=controls-torch.cat((prior,controls[...,:-1,:]),-2)
        smooth=.35*changes[...,0].square().mean(-1)+.25*changes[...,1].square().mean(-1)
        lat=states[...,:10,3].square()*states[...,:10,4]
        smooth+=.04*lat.square().mean(-1)+torch.clamp(lat.abs()-4.,min=0.).mean(-1)
        # All3s retain public directed-road support. No collision model is
        # extended beyond its observed2s forecasts.
        road=self.road.cost(states[...,:,:3])
        outside=torch.clamp(self.roi[0]-xy,min=0.)+torch.clamp(xy-self.roi[1],min=0.)
        # A guide is an intermediate objective. The finite navigation endpoint
        # also attracts the end of the executed-control rollout, so progress
        # along an offset guide cannot substitute for reaching the destination.
        destination_cost = 0.
        if self.destination is not None:
            destination_cost=(xy[...,-1,:]-self.tensor(self.destination)).square().sum(-1)/(3.5**2)
        return progress+cruise+exposure+following+smooth+road+destination_cost+20.*outside.sum(-1).mean(-1)


def rollout(problem, controls, dense=False):
    state = problem.initial.repeat(len(controls), 1)
    stages, ticks, channels, targets = [], [], [], []
    for t in range(controls.shape[1]):
        targets.append(torch.clamp(state[:, 3]+DT*8.*controls[:, t, 1], 0., problem.cap))
        command = problem.feedback_action(state, controls[:, t])
        channels.append(command)
        for n in range(4):
            state = problem.substep(state, command, first=n == 0)
            if dense: ticks.append(state)
        stages.append(state)
    if dense:
        return (torch.stack(stages, 1), torch.stack(ticks, 1),
                torch.stack(channels, 1), torch.stack(targets, 1))
    return torch.stack(stages, 1)


def solve(problem, session):
    devices = [torch.cuda.current_device()] if problem.device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices), torch.no_grad():
        torch.manual_seed(SEED+int(session.agent.step))
        guides = problem.guide.programmes()
        if not len(guides):guides = programmes(problem, problem.reference.cpu().numpy(), problem.lateral_bounds)
        states = rollout(problem, guides)
        scores = problem.terminal_cost(states[None], guides[None])[0]
        # Modes are relative to the current own-body position. Once a bypass
        # starts, absolute route displacement must not erase a return mode.
        tip = states[:, 9, :2]
        seeds, labels = [], []
        warm = getattr(session, '_coherent_accepted_warm', None)
        if warm is not None:
            shifted = torch.roll(warm.to(problem.device), -1, 0).clone()
            shifted[-1] = shifted[-2]
            seeds.append(shifted); labels.append('accepted_previous')
        for label, mask in [('left', tip[:, 0] < -.5), ('ahead', tip[:, 0].abs() <= .5),
                            ('right', tip[:, 0] > .5)]:
            indices = torch.nonzero(mask, as_tuple=False).flatten()
            if len(indices):
                seeds.append(guides[indices[scores[indices].argmin()]]); labels.append(label)
        seeds.append(problem.tensor([[float(problem.previous_channels[0]), -.375]]*HORIZON))
        labels.append('brake')
        means = torch.stack(seeds)
        retained = [means.clone()]
        samples, knots, count = 64, 6, len(means)
        low, high = problem.tensor([-1., -.375]), problem.tensor([1., .75])
        sigma = problem.tensor([.12, .22])
        for _ in range(2):
            noise = torch.randn(count*samples, 2, knots, device=problem.device)
            noise = torch.nn.functional.interpolate(noise, size=HORIZON, mode='linear', align_corners=True)
            noise = noise.transpose(1, 2).reshape(count, samples, HORIZON, 2)*sigma
            proposals = torch.maximum(torch.minimum(means[:, None]+noise, high), low)
            proposals[:, 0] = means
            flat = proposals.reshape(-1, HORIZON, 2)
            values = problem.terminal_cost(rollout(problem, flat)[None], flat[None])[0].reshape(count, samples)
            weights = torch.softmax(-(values-values.min(-1, keepdim=True)[0])/.15, -1)
            means = (weights[..., None, None]*proposals).sum(1)
            best = values.argsort(-1)[:, :3]
            retained.extend([proposals[torch.arange(count, device=problem.device)[:, None], best].reshape(-1, HORIZON, 2), means.clone()])
        options = torch.cat(retained+[guides[scores.argsort()[:12]]], 0)
        return options, labels


def search(session, reference, shifts, cap, visibility_actor=None, field=None):
    from . import fast_round as common
    begin = time.perf_counter()
    problem = ControlProblem(session, reference, field, cap, shifts, proposal_road=True)
    programs, labels = solve(problem, session)
    with torch.no_grad():
        stages, dense, commands, targets = rollout(problem, programs, dense=True)
        costs = problem.terminal_cost(stages[None], programs[None])[0].cpu().numpy()
        states, ticks = stages.cpu().numpy(), dense.cpu().numpy()
        channels, speeds, controls = commands.cpu().numpy(), targets.cpu().numpy(), programs.cpu().numpy()
    values, rejected = [], dict(kinematics=0, roi=0)
    for i, (trajectory, fine, command, target) in enumerate(zip(states, ticks, channels, speeds)):
        # Limits are the same physical limits; use the predicted body state,
        # not a tiny-chord curvature recomputed from sampled positions.
        lat = float(np.max(fine[:40, 3]**2*np.abs(fine[:40, 4])))
        if lat > common.lattice.L2_MOVING_LATERAL_LIMIT_MPS2+1e-5:
            rejected['kinematics'] += 1; continue
        roi = np.asarray(session.frame['roi_bounds'])
        if np.any(fine[:40, :2] < roi[0]) or np.any(fine[:40, :2] > roi[1]):
            rejected['roi'] += 1; continue
        path = session.module.PathCandidate('se2_mppi_'+str(i), fine[:, :2], reason='same_optimized_executed_control')
        path.nominal_speed = float(target[0])
        profile = session.module.MotionProfile('control', 'cruise', 1., comfort_cost=.3)
        profile.speed_cap = float(target[0])
        candidate = session.module.TrajectoryCandidate(path, profile, trajectory[:10, :2].copy(), 1.)
        candidate.command_speed = float(target[0])
        candidate.physical_profile = True
        candidate.horizon_s = 2.
        candidate.execution_bounds = [candidate.waypoints, candidate.waypoints]
        candidate._round_visibility = None
        candidate._coherent_program = programs[i].detach().clone()
        candidate._planner_total_cost = float(costs[i])
        candidate._round_nominal_poses = fine[:40, :3].copy()
        candidate._round_nominal_poses[:, 2] = fine[:40, 2]
        candidate.kinematic_proof = dict(ok=True, maximum_lateral_acceleration_mps2=lat,
            timing='same_control_rollout_50ms', horizon_s=2.)
        steer, longitudinal = map(float, command[0])
        result = dict(steer=steer, throttle=max(0., longitudinal), brake=max(0., -longitudinal))
        candidate._round_prepared = dict(kind='direct_optimized_control', geometry_reused=False,
            request=dict(step=int(session.agent.step), hold_s=DT, target_speed_mps=float(target[0])),
            result=result, future_target_speeds_mps=target[:10].tolist(),
            optimized_control_sequence=controls[i].tolist())
        offset = float(trajectory[9, 0])
        path.requested_offset_m, path.transition_m = offset, 0.
        values.append((offset, candidate))
    session.frame['static_obstacle_preview'] = problem.static_preview.receipt()
    session.frame['spatial_guide'] = problem.guide.receipt
    session.frame['trajectory_optimizer'] = dict(method='SE2_GUIDED_MPPI_RESEARCH_R3',
        modes=labels, samples_per_mode=64, iterations=2, support_knots=6,
        control_steps=HORIZON, navigation_horizon_seconds=HORIZON*DT, risk_horizon_seconds=2.,
        returned_candidates=len(values), rejected=rejected,
        proposal_ms=1000.*(time.perf_counter()-begin),
        optimized_control_programmes=controls.tolist(),
        execution='first optimized steering and exact longitudinal feedback; same50ms nominal rollout',
        selection='same optimization objective; warm start committed only after final acceptance',
        input_scope='own_state_public_navigation_observed_field_only')
    yield from values


def materialize(session, candidate, prepared):
    # This is a direct-control controller. Even a zero-length wait has valid
    # controls; asking a different geometric controller for telemetry would
    # incorrectly reject it and recompute steering that is never executed.
    from .execution_control import DEFAULT_LIMITS, normalize_control, SELECTED_POSTPROCESS_CONTEXT
    physics = session.manager._progressive_execution_physics
    request = dict(version='SE2_GUIDED_MPPI_RESEARCH', step=int(session.agent.step),
        selected_step=int(session.agent.step), geometry=candidate.path.points.tolist(),
        ego_speed_mps=float(session.manager._current_ego_speed),
        target_speed_mps=float(candidate.command_speed), hold_s=DT,
        limits=dict(DEFAULT_LIMITS), physics=dict(wheelbase_m=float(physics[0]),
            maximum_steer_angle_rad=float(physics[1]),
            steering_curve_kmh=[[float(x), float(y)] for x,y in physics[2]]),
        optimized_control_sequence=prepared['optimized_control_sequence'])
    normalized = normalize_control(prepared['result'], SELECTED_POSTPROCESS_CONTEXT)
    result = {k: normalized[k] for k in ('steer', 'throttle', 'brake')}
    if any(result[k] != prepared['result'][k] for k in result):
        raise ValueError('Direct rollout command was not normalized before prediction')
    result['proof'] = dict(postprocess=normalized['proof'],
        controller='same_optimized_control_rollout',
        geometry_is_prediction_not_controller_input=True)
    answer = dict(prepared, request=request, result=result)
    candidate._round_prepared = answer
    return answer
