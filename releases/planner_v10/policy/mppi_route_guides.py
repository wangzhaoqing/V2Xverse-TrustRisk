"""Public-route control proposals for a local MPPI search.

These are alternative initial solutions, never an extra admission check.
They keep a zero-speed warm start from erasing every forward homotopy.
"""
import numpy as np
import torch


def return_paths(curve, reference, join):
    """Keep the outward join, then smoothly reconnect to published route points."""
    reference = np.asarray(reference, dtype=float)
    segments = np.diff(reference, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    arc = np.r_[0., np.cumsum(lengths)]
    delta = curve[:, None, :]-reference[None, :-1, :]
    fraction = np.clip(np.sum(delta*segments,axis=-1)/np.maximum(lengths**2,1e-9),0.,1.)
    projection = reference[None,:-1,:]+fraction[...,None]*segments
    indices = np.argmin(np.sum((curve[:,None,:]-projection)**2,axis=-1),axis=-1)
    stations = arc[indices]+fraction[np.arange(len(curve)),indices]*lengths[indices]
    centers = projection[np.arange(len(curve)),indices]
    for delay, length in ((0.,8.), (4.,16.)):
        start = join+delay
        if arc[-1] < start+length:
            continue
        u = np.clip((stations-start)/length,0.,1.)
        blend = 10*u**3-15*u**4+6*u**5
        yield curve+(centers-curve)*blend[:,None]


def programmes(problem, reference, shifts):
    from .curve_fallback import geometry
    choices = sorted(set([0.] + [float(x) for x in shifts]))
    if len(choices) > 5:
        indices = np.linspace(0, len(choices)-1, 5).round().astype(int)
        choices = sorted(set([0.] + [choices[i] for i in indices]))
    paths = []
    speed_fractions = []
    # Retain the published centerline itself. Smoothing every guide can cut
    # the inside of a tight bend and lose the ordinary route-following mode.
    original=np.asarray(reference,dtype=float)
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(original,axis=0),axis=1))]
    stations=np.arange(0.,max(.25,arc[-1]),.25)
    sampled=np.c_[np.interp(stations,arc,original[:,0]),np.interp(stations,arc,original[:,1])]
    for fraction in (.25,.5,1.):
        paths.append(sampled)
        speed_fractions.append(fraction)
    # The same route-derived lateral alternatives and joins apply everywhere.
    for shift in choices:
        for join in (4., 8., 12.):
            curve = geometry(reference, shift, join, problem.initial_curvature)
            if curve is None:
                continue
            curve = np.vstack(([0., 0.], curve))
            arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
            valid = np.r_[True, np.diff(arc) > 1e-5]
            curve, arc = curve[valid], arc[valid]
            if len(arc) < 2:
                continue
            stations = np.arange(0., max(arc[-1], .25), .25)
            sampled = np.c_[np.interp(stations, arc, curve[:, 0]),
                            np.interp(stations, arc, curve[:, 1])]
            for fraction in (.25, .5, 1.):
                paths.append(sampled)
                speed_fractions.append(fraction)
            if abs(shift) > .05:
                for returning in return_paths(sampled, original, join):
                    # Resample by its own arc for the same lookahead controller.
                    distance = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(returning,axis=0),axis=1))]
                    keep = np.r_[True,np.diff(distance)>1e-5]
                    returning,distance = returning[keep],distance[keep]
                    station = np.arange(0.,distance[-1],.25)
                    returning = np.c_[np.interp(station,distance,returning[:,0]),
                                      np.interp(station,distance,returning[:,1])]
                    paths.append(returning)
                    speed_fractions.append(1.)
    if not paths:
        return problem.tensor(np.empty((0, 15, 2)))
    count = max(len(p) for p in paths)
    # Pad only the lookup table; the reference itself is not extended.
    lookup = problem.tensor(np.asarray([np.vstack((p, np.tile(p[-1],
        (count-len(p), 1)))) for p in paths]))
    last = torch.as_tensor([len(p)-1 for p in paths], device=problem.device)
    batch = torch.arange(len(paths), device=problem.device)
    state = problem.initial.repeat(len(paths), 1)
    target_speed = problem.cap*problem.tensor(speed_fractions)
    cursor = torch.zeros(len(paths), device=problem.device, dtype=torch.long)
    result = []
    with torch.no_grad():
        for _ in range(15):
            distance = ((lookup-state[:, None, :2])**2).sum(-1)
            station_index = torch.arange(count, device=problem.device)[None]
            distance = torch.where(station_index < cursor[:, None],
                torch.full_like(distance, float('inf')), distance)
            cursor = torch.minimum(distance.argmin(-1), last)
            lookahead = torch.clamp(.6*state[:, 3], min=1.5)
            aim_index = torch.minimum(cursor+(lookahead/.25).long(), last)
            aim = lookup[batch, aim_index]-state[:, :2]
            right = aim[:, 0]*torch.cos(state[:, 2])-aim[:, 1]*torch.sin(state[:, 2])
            curvature = 2.*right/torch.clamp((aim*aim).sum(-1), min=.25)
            scale = problem.steering_scale(state[:, 3])
            steer = torch.clamp(torch.atan(problem.wheelbase*curvature)/
                (problem.maximum*scale), -1., 1.)
            speed = torch.minimum(target_speed,
                torch.sqrt(4./torch.clamp(torch.abs(curvature), min=1e-5)))
            longitudinal = torch.clamp((speed-state[:, 3])/(.2*8.), -.375, .75)
            action = torch.stack((steer, longitudinal), -1)
            result.append(action)
            state = problem.dynamics(state, action)
    return torch.stack(result, 1)


def costs(problem, controls):
    state = problem.initial.repeat(len(controls), 1)
    states = []
    with torch.no_grad():
        for t in range(controls.shape[1]):
            state = problem.dynamics(state, controls[:, t])
            states.append(state)
        states = torch.stack(states, 1)
        return problem.terminal_cost(states[None], controls[None])[0]
