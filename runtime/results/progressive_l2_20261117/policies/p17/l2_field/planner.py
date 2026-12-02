"""Generate space-time trajectories along a current, measured public-navigation reference."""
import numpy as np


def offset_path(reference, offset, transition=6.):
    points = np.vstack(([0., 0.], reference))
    tangent = np.gradient(points, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-6)
    normal = np.column_stack((tangent[:, 1], -tangent[:, 0]))
    arc = np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))
    u = np.clip(arc / transition, 0., 1.)
    return points[1:] + normal[1:] * (offset*u**3*(10.-15.*u+6.*u**2))[:, None]


def candidates(manager, module, route, cap):
    for shift in (0., -.45, .45, -.85, .85):
        shape = offset_path(route, shift)
        path = module.PathCandidate('field_{:+.2f}'.format(shift), shape, reason='l2_navigation_lattice')
        path.nominal_speed = cap
        for scale in (1., .65):
            profile = module.MotionProfile('v{:.2f}'.format(scale), 'cruise', scale)
            yield shift, manager._combine_path_profile(path, profile)


def merit(field, candidate, dt, extent, route, shift, previous):
    mean, peak = field.score(candidate, dt, extent)
    points = np.vstack(([0., 0.], route))
    segments = np.diff(points, axis=0)
    delta = candidate.waypoints[:, None, :] - points[:-1]
    u = np.clip((delta*segments).sum(-1)/np.maximum(1e-6, (segments**2).sum(-1)), 0., 1.)
    errors = np.linalg.norm(delta-u[:, :, None]*segments, axis=-1)
    travel = np.linalg.norm(np.diff(np.vstack(([0., 0.], candidate.waypoints)), axis=0), axis=1).sum()
    cost = 4.*mean + 2.*peak + .18*errors.min(axis=1).mean() - .14*travel + .04*abs(shift-previous)
    return dict(cost=float(cost), mean=mean, peak=peak, progress_m=float(travel))


def search(field, manager, module, route, selected, previous):
    dt, extent = manager.planner_dt, manager._ego_extent()
    incumbent = merit(field, selected, dt, extent, route, 0., previous)
    records, ranked = [], []
    for shift, candidate in candidates(manager, module, route, min(3., selected.command_speed)):
        scores = merit(field, candidate, dt, extent, route, shift, previous)
        row = dict(path=candidate.name, shift=shift, xy=candidate.waypoints.tolist(), **scores)
        records.append(row)
        if candidate.endpoint_overrun or not candidate.moving:
            row['gate'] = 'kinematics'
        elif scores['peak'] >= 1. or scores['peak'] > incumbent['peak']+.015:
            row['gate'] = 'occupancy'
        elif scores['cost'] > incumbent['cost'] + .015:
            row['gate'] = 'incumbent_cost'
        else:
            row['gate'] = 'ranked'
            ranked.append((scores['cost'], len(records)-1, candidate))
    for _, index, candidate in sorted(ranked, key=lambda item: item[:2]):
        row = records[index]
        manager._evaluate_candidate(candidate, manager._physical_predictions, manager._current_ego_actor)
        if (not candidate.metrics.admissible_safe or not candidate.road_check.get('ok')
                or (selected.metrics.preferred_safe and not candidate.metrics.preferred_safe)
                or not module.validate_road(manager, candidate.execution_bounds[0], manager._current_ego_actor)['ok']):
            row['gate'] = 'native_safety'
            continue
        manager._candidate_cost(candidate)
        row['gate'] = 'accepted'
        return candidate, row['shift'], incumbent, records
    return None, 0., incumbent, records
