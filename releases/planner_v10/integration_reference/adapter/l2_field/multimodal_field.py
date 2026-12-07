"""Risk-active multimodal, temporally correlated MPPI proposal optimization.

Project adaptation inspired by multimodal MPPI and kernel-interpolated MPPI;
not an exact reproduction of their vehicle models or benchmark results.
No fixture, actor ground truth, scene identity or success flags are inputs.
"""
import torch
from .mppi_native import Problem, DT, HORIZON, SEED
from .mppi_route_guides import programmes, costs


class FieldProblem(Problem):
    def terminal_cost(self, states, actions):
        score = super().terminal_cost(states, actions)
        # The existing risk has a flat value of 1 inside physical occupancy.
        # Give those samples a much larger cost before the unchanged hard
        # contact check, instead of letting progress buy a collision proposal.
        risk = self.field.query(states[..., :10, :3], states[..., :10, 7])
        overlap = (risk >= 1. - 1e-6).to(states.dtype)
        contact_cost = 60. * overlap.amax(-1) + 20. * overlap.mean(-1)
        # All 3 seconds of the existing rollout contribute to the route tail.
        # Obstacle forecasts remain the original 2 seconds: no invented tail.
        xy = states[..., 10:, :2]
        delta = xy[..., None, :] - self.reference[:-1]
        frac = torch.clamp((delta*self.delta).sum(-1)/self.length.square(), 0., 1.)
        error = delta-frac[..., None]*self.delta
        d2, index = error.square().sum(-1).min(-1)
        tangent = self.delta[index]
        heading = 1.-torch.cos(states[..., 10:, 2]-torch.atan2(tangent[..., 0], tangent[..., 1]))
        tail = .3*d2.mean(-1)/(3.5**2) + .15*heading.mean(-1)
        return score + contact_cost + tail


def rollout(problem, controls):
    state = problem.initial.repeat(len(controls), 1)
    states = []
    for t in range(HORIZON):
        state = problem.dynamics(state, controls[:, t])
        states.append(state)
    return torch.stack(states, 1)


def solve(problem, session):
    device = problem.device
    devices = [torch.cuda.current_device()] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices), torch.no_grad():
        torch.manual_seed(SEED+int(session.agent.step))
        guides = programmes(problem, problem.reference.cpu().numpy(), problem.lateral_bounds)
        guide_states = rollout(problem, guides)
        guide_scores = problem.terminal_cost(guide_states[None], guides[None])[0]
        # Preserve alternatives by their actual lateral route displacement,
        # not by test type. Never average across left/right/wait modes.
        tip = guide_states[:, 9, :2]
        delta = tip[:, None, :]-problem.reference[:-1]
        frac = torch.clamp((delta*problem.delta).sum(-1)/problem.length.square(),0.,1.)
        errors = delta-frac[...,None]*problem.delta
        nearest = errors.square().sum(-1).argmin(-1)
        batch = torch.arange(len(guides),device=device)
        tangent = problem.delta[nearest]/problem.length[nearest,None]
        err = errors[batch,nearest]
        offset = err[:,0]*tangent[:,1]-err[:,1]*tangent[:,0]
        seeds, labels = [], []
        warm = getattr(session, '_field_multimodal_warm', None)
        if warm is not None:
            warm = torch.roll(warm, -1, 0).clone()
            warm[-1] = problem.tensor([0., .5])
            seeds.append(warm); labels.append('previous')
        for label, mask in [('left',offset < -.5), ('route',offset.abs() <= .5), ('right',offset > .5)]:
            indices = torch.nonzero(mask, as_tuple=False).flatten()
            if len(indices):
                idx = indices[guide_scores[indices].argmin()]
                seeds.append(guides[idx]); labels.append(label)
        if not seeds:
            seeds.append(problem.tensor([[0., .5]]*HORIZON)); labels.append('route')
        braking = problem.tensor([[float(problem.previous_channels[0]), -.375]]*HORIZON)
        seeds.append(braking); labels.append('wait')
        means = torch.stack(seeds)
        retained = [means.clone()]
        samples, knots, temperature = 128, 6, .15
        mode_count = len(means)
        bounds_low = problem.tensor([-1., -.375])
        bounds_high = problem.tensor([1., .75])
        sigma = problem.tensor([.16, .28])
        for _ in range(2):
            noise = torch.randn(mode_count*samples, 2, knots, device=device, dtype=problem.dtype)
            noise = torch.nn.functional.interpolate(noise, size=HORIZON, mode='linear', align_corners=True)
            noise = noise.transpose(1,2).reshape(mode_count,samples,HORIZON,2)*sigma
            proposals = torch.maximum(torch.minimum(means[:,None]+noise,bounds_high),bounds_low)
            proposals[:,0] = means
            flat = proposals.reshape(-1,HORIZON,2)
            states = rollout(problem, flat)
            values = problem.terminal_cost(states[None], flat[None])[0].reshape(mode_count,samples)
            weights = torch.softmax(-(values-values.min(-1,keepdim=True)[0])/temperature,-1)
            means = (weights[...,None,None]*proposals).sum(1)
            best = values.argsort(-1)[:,:3]
            retained.append(proposals[torch.arange(mode_count,device=device)[:,None], best].reshape(-1,HORIZON,2))
            retained.append(means.clone())
        options = torch.cat(retained+[guides[guide_scores.argsort()[:8]]],0)
        values = costs(problem, options)
        session._field_multimodal_warm = options[values.argmin()].detach()
        return options, dict(method='MPPI_FIELD_MULTIMODAL_V9', path_prefix='field_multimodal',
            modes=labels, samples_per_mode=samples, iterations=2, support_knots=knots,
            control_steps=HORIZON, risk_horizon_seconds=2., navigation_horizon_seconds=HORIZON*DT,
            generated_programmes=int(len(options)), mode_local_weights=True,
            preserved_hard_admission=True, input_scope='same_observed_field_public_route_own_state',
            scope='project multimodal correlated-sampling adaptation; no exact paper reproduction claim')
