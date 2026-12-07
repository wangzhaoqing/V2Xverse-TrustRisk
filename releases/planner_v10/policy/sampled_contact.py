"""Batch the existing positive footprint-contact rejection before road work.

Clear knots do not authorize an action. They still need the unchanged
continuous sweep. An overlapping nominal/slow/fast footprint at an existing
forecast knot already makes that sweep reject, so do that work once in NumPy.
"""
import numpy as np

from team_code.trustrisk.physical_geometry import path_yaws
from .prediction_support import size_knots
from .forecast_layers import hard_tracks


def batch_yaws(nodes):
    delta = np.diff(nodes,axis=2)
    valid = np.linalg.norm(delta,axis=-1)>1e-5
    angle = np.arctan2(delta[...,0],delta[...,1])
    previous = np.zeros(nodes.shape[:2])
    for step in range(angle.shape[2]):
        previous = np.where(valid[:,:,step],angle[:,:,step],previous)
        angle[:,:,step] = previous
    return np.concatenate((np.zeros(nodes.shape[:2]+(1,)),np.unwrap(angle,axis=2)),axis=2)


def contacts(field, candidates, dt, extent):
    result = np.zeros(len(candidates), dtype=bool)
    if not len(candidates) or not field.tracks:
        return result
    nodes = np.asarray([[np.vstack(([0., 0.], path))
        for path in [candidate.waypoints]+list(candidate.execution_bounds)]
        for candidate in candidates])
    angles = batch_yaws(nodes)
    times = np.arange(nodes.shape[2])*float(dt)
    sh, ch = np.sin(angles), np.cos(angles)
    length, width = extent
    for track in hard_tracks(field):
        xy = np.asarray(track['xy'])
        knots = np.arange(len(xy))*field.dt
        centers = np.column_stack([np.interp(times, knots, xy[:, i]) for i in range(2)])
        sizes = size_knots(track)
        if sizes is None:
            half_length, half_width = track['extent']
        else:
            half_length, half_width = [np.interp(times, knots, sizes[:, i]) for i in range(2)]
        yaw = track['yaw']
        delta = nodes-centers
        dx, dy = delta[..., 0], delta[..., 1]
        cosine, sine = np.abs(np.cos(angles-yaw)), np.abs(np.sin(angles-yaw))
        gap = np.maximum.reduce(np.broadcast_arrays(
            np.abs(dx*np.sin(yaw)+dy*np.cos(yaw))-half_length-length*cosine-width*sine,
            np.abs(dx*np.cos(yaw)-dy*np.sin(yaw))-half_width-width*cosine-length*sine,
            np.abs(dx*sh+dy*ch)-length-half_length*cosine-half_width*sine,
            np.abs(dx*ch-dy*sh)-width-half_width*cosine-half_length*sine))
        # Strict interior overlap avoids changing behavior at floating point
        # boundaries. The original scalar sweep handles all other cases.
        result |= np.any(gap < -1e-8, axis=(1, 2))
        if result.all():
            break
    return result
