"""Soft route-centering cost for the last segment of an active recovery."""

import numpy as np


def recovery_reference(frame, include_open_approach=False):
    """Use published route support to scope where the preference may apply."""
    alignment = frame.get('nominal_alignment')
    if not frame['active_owned'] or frame['original_level'] > 1 or not alignment:
        return None
    if include_open_approach and not np.isfinite(alignment.get('heading_error_deg', float('inf'))):
        return None
    if alignment.get('heading_error_deg', float('inf')) > 15.:
        return None
    published = np.asarray(frame['published_reference'], dtype=float)
    if len(published) < 2:
        return None
    remaining = np.linalg.norm(published[0]) + np.linalg.norm(np.diff(published, axis=0), axis=1).sum()
    if not np.isfinite(remaining) or (remaining > 18. and not include_open_approach):
        return None
    reference = np.asarray(frame['reference'], dtype=float)
    if len(reference) < 2:
        return None
    tangent = reference[1] - reference[0]
    length = np.linalg.norm(tangent)
    if not np.isfinite(length) or length <= 1e-6:
        return None
    # Use the supported first tangent just upstream of the first NAV waypoint
    # so the nearest-distance calculation also works around the ego origin.
    line = np.vstack((reference[0] - 3. * tangent / length, reference))
    segments = np.diff(line, axis=0)
    squared_length = np.einsum('ij,ij->i', segments, segments)
    supported = squared_length > 1e-8
    return line[:-1][supported], segments[supported], squared_length[supported]


def center_distances(points, reference):
    starts, segments, squared_length = reference
    relative = points[:, None, :] - starts
    fractions = np.clip(np.einsum('ijk,jk->ij', relative, segments) / squared_length, 0., 1.)
    residual = relative - fractions[:, :, None] * segments
    distance_squared = np.einsum('ijk,ijk->ij', residual, residual)
    return np.sqrt(distance_squared.min(axis=1))


def centering_cost(reference, waypoints):
    """Measure predicted drift at common stations up to six metres ahead."""
    if reference is None:
        return 0.
    path = np.vstack(([0., 0.], np.asarray(waypoints, dtype=float)))
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    support = np.minimum(np.arange(1., 7.), distance[-1])
    points = np.column_stack([np.interp(support, distance, axis) for axis in path.T])
    center = center_distances(np.vstack(([0., 0.], points)), reference)
    drift = max(0., float(center[1:].max() - center[0]))
    return 5. * float(np.mean(center[1:] ** 2)) + 8. * drift ** 2


def unoccupied_center(corridors):
    """Require positive enclosing-body separation on every unshifted geometry."""
    observed = False
    for result in corridors:
        observed = True
        gap = result.get('min_enclosing_sat_gap_m')
        if (result.get('load') != 0. or gap is None or not np.isfinite(gap)
                or gap <= 0.):
            return False
    return observed
