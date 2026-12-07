"""Supplement an inconclusive box enclosure with direct swept projections."""
import math

import numpy as np
from .prediction_support import size_bound


CONTRACT = 'continuous_projection_of_execution_tube_v1'
# Every axis below is a valid separating direction. A finite set can miss a
# separation, in which case the original subdivision and rejection still run.
DIRECTIONS = np.linspace(0., math.pi, 32, endpoint=False)
AXES = np.column_stack((np.sin(DIRECTIONS), np.cos(DIRECTIONS)))


def ego_projections(contact, model, start, end):
    key = (start, end)
    cache = model.setdefault('_direct_projection_intervals', {})
    if key in cache:
        return cache[key]
    times = model['knots']
    arc = model['arc']
    geometry = model['geometry']
    # Callers split at all time knots. Progress is linear for each supplied
    # branch on [start,end]; every admitted station lies in [low,high].
    stations = [np.interp(t, times, p) for p in model['progress'] for t in key]
    low, high = min(stations), max(stations)
    included = (low-1e-10 <= arc) & (arc <= high+1e-10)
    # Linear projection extrema along each polyline segment are at its ends.
    # Include actual supplied branch chords as well as the projected arc.
    positions = [geometry[included], contact._at(geometry, arc, low), contact._at(geometry, arc, high)]
    positions.extend(contact._at(path, times, t) for path in model['nodes'] for t in key)
    projections = np.vstack(positions).dot(AXES.T)
    angles = [np.interp(t, times, yaw) for yaw in model['angles'] for t in key]
    if len(geometry) > 1:
        segments = (arc[:-1] <= high+1e-10) & (arc[1:] >= low-1e-10)
        angles.extend(model['geometric_angles'][segments])
    lowest, highest = min(angles), max(angles)
    length, width = model['extent']
    support = np.array([contact._support_max(length, width, lowest-a, highest-a)
                        for a in DIRECTIONS])
    bound = projections.min(axis=0)-support, projections.max(axis=0)+support
    cache[key] = bound
    return bound


def separation_bound(contact, model, target, start, end):
    ego_low, ego_high = ego_projections(contact, model, start, end)
    # The original validator splits intervals at all prediction knots. Target
    # centres interpolate linearly within each interval, with fixed box yaw.
    centers = np.vstack([contact._at(target['xy'], target['knots'], t) for t in (start,end)])
    projections = centers.dot(AXES.T)
    length, width = size_bound(target,start,end)
    angle = target['yaw']-DIRECTIONS
    support = length*np.abs(np.cos(angle)) + width*np.abs(np.sin(angle))
    target_low = projections.min(axis=0)-support
    target_high = projections.max(axis=0)+support
    distances = np.maximum(target_low-ego_high, ego_low-target_high)
    # Round outward. Every positive result above the original epsilon bounds
    # true Euclidean separation for ALL represented times/positions/headings.
    scale = 1.+np.max(np.abs(np.stack((ego_low,ego_high,target_low,target_high))))
    return float(distances.max()-1e-10*scale)


def install(contact):
    previous = contact._interval_gap
    old_certificate = contact.continuous_contact

    def interval_gap(model, target, start, end):
        coarse = previous(model, target, start, end)
        if not np.isfinite(coarse) or coarse > contact.CONTACT_EPS:
            return coarse
        return max(coarse,separation_bound(contact,model,target,start,end))

    def continuous_contact(field, candidate, dt, ego_extent):
        proof = old_certificate(field,candidate,dt,ego_extent)
        proof['supplemental_continuous_bound'] = CONTRACT
        return proof

    contact._interval_gap = interval_gap
    contact.continuous_contact = continuous_contact
