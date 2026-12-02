"""Exact spatial support of the declared two-second execution tube.

Road validation must include every geometric point between execution stations,
not only the three sparse clocked polylines. This module supplies that dense
prefix; it does not approve roads, change candidate/native metrics, or remove
separate nominal/bound footprint checks. Remote support remains available for
diagnostics and soft corridor preference.
"""
import hashlib
import json

import numpy as np


CONTRACT = 'progressive_execution_road_horizon_v1'
HORIZON_S = 2.
DT = .2
PROJECTION_TOLERANCE_M = .002


def _points(value,label):
    result=np.asarray(value,dtype=float)
    if result.ndim!=2 or result.shape[1]!=2 or not len(result) or not np.isfinite(result).all():
        raise ValueError(label+' must be finite nonempty Nx2 points')
    return result


def array_sha256(value):
    """Canonical shape JSON, NUL, then C-order little-endian float64 bytes."""
    array=np.asarray(value,dtype='<f8',order='C')
    shape=json.dumps(list(array.shape),separators=(',',':')).encode('ascii')
    return hashlib.sha256(shape+b'\0'+array.tobytes(order='C')).hexdigest()


def _project(nodes,geometry,arc):
    if len(geometry)==1:
        residual=float(np.max(np.linalg.norm(nodes-geometry[0],axis=1)))
        if residual>PROJECTION_TOLERANCE_M:
            raise ValueError('Execution leaves stationary geometric support')
        return np.zeros(len(nodes)),residual
    delta=np.diff(geometry,axis=0);lengths=np.diff(arc)
    relative=nodes[:,None,:]-geometry[:-1]
    fraction=np.clip(np.sum(relative*delta,axis=-1)/lengths**2,0.,1.)
    errors=np.linalg.norm(relative-fraction[:,:,None]*delta,axis=-1)
    nearest=np.argmin(errors,axis=1)
    residual=float(np.max(errors[np.arange(len(nodes)),nearest]))
    if residual>PROJECTION_TOLERANCE_M:
        raise ValueError('Execution is not supported by its spatial geometry')
    progress=arc[nearest]+fraction[np.arange(len(nodes)),nearest]*lengths[nearest]
    if np.any(np.diff(progress)<-PROJECTION_TOLERANCE_M):
        raise ValueError('Execution reverses or has ambiguous geometric projection')
    return progress,residual


def execution_road_prefix(candidate,dt=DT):
    """Return (dense_prefix_with_origin, JSON proof) for the whole 2-s arc.

    Projection/deduplication follows the same model as contact._model. All
    nominal/slow/fast clock knots must be supported. A linear interpolation
    of their stations cannot exceed the greatest knot station; retaining all
    geometric vertices up to that station therefore includes the entire
    geometric arc at every intervening prediction time. Sub-2mm projection
    residuals are explicitly recorded; actual clocked positions still require
    their own road checks and are not silently replaced with projections.
    """
    dt=float(dt)
    if not np.isfinite(dt) or abs(dt-DT)>1e-9:
        raise ValueError('Road horizon requires the original .2 s clock')
    geometry_input=_points(candidate.path.points,'Candidate geometry')
    nominal=_points(candidate.waypoints,'Nominal execution')
    if nominal.shape!=(10,2) or abs(len(nominal)*dt-HORIZON_S)>1e-9:
        raise ValueError('Complete ten-knot two-second nominal execution required')
    bounds=candidate.execution_bounds
    if not isinstance(bounds,(list,tuple)) or len(bounds)!=2:
        raise ValueError('Both slow and fast execution bounds required')
    paths=[nominal]+[_points(p,'Execution bound') for p in bounds]
    if any(p.shape!=(10,2) for p in paths):
        raise ValueError('Execution bound horizon mismatch')
    geometry=np.vstack(([0.,0.],geometry_input))
    keep=np.r_[True,np.linalg.norm(np.diff(geometry,axis=0),axis=1)>1e-8]
    geometry=geometry[keep]
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(geometry,axis=0),axis=1))]
    progress={};residuals={}
    for name,path in zip(('nominal','slow','fast'),paths):
        stations,residual=_project(np.vstack(([0.,0.],path)),geometry,arc)
        progress[name]=stations.tolist();residuals[name]=residual
    maximum=max(max(p) for p in progress.values())
    endpoint=np.array([np.interp(maximum,arc,geometry[:,axis]) for axis in (0,1)])
    prefix=np.vstack((geometry[arc<maximum],endpoint))
    hashes=dict(geometry=array_sha256(geometry_input),nominal=array_sha256(nominal),
                slow=array_sha256(paths[1]),fast=array_sha256(paths[2]))
    proof=dict(contract=CONTRACT,scope='complete_geometric_arc_within_declared_execution_horizon',
        horizon_s=HORIZON_S,dt=dt,horizon_steps=10,
        input_sha256=hashes,array_hash_format='shape_json_NUL_C_little_endian_float64',
        profile_progress_m=progress,maximum_progress_m=float(maximum),
        complete_geometry_support_m=float(arc[-1]),
        remote_support_m=float(arc[-1]-maximum),
        projection_tolerance_m=PROJECTION_TOLERANCE_M,projection_residual_m=residuals,
        road_points=prefix.tolist(),road_points_sha256=array_sha256(prefix),
        includes_origin=True,includes_all_intermediate_geometry_vertices=True,
        exact_interpolated_endpoint=True,requires_separate_clocked_path_road_checks=True,
        remote_geometry_is_not_execution_hard_veto=True,
        native_candidate_arrays_unchanged=True)
    return prefix,proof
