"""Continuous contact certificates for a finite, explicit prediction model.

Between prediction knots object centres are linear and object heading is held
as supplied by OccupancyField. Ego centres follow the supplied geometric
polyline between the slow/nominal/fast progress bounds. Each tested interval
encloses *all* that arc, all interpolated headings, and the target translation
in one oriented rectangle. SAT separation of the enclosing rectangles proves
separation throughout the interval; an unresolved interval is subdivided and
eventually rejected, never accepted merely because sample points were clear.

This proves the declared forecast/execution tube, not unmodelled actor intent
or actuator behaviour. Gaussian sigma is a soft risk quantity and does not
enlarge the contact footprint. Road and dynamic feasibility are separate.
"""
import math

import numpy as np

from team_code.trustrisk.physical_geometry import path_yaws
from .scalar_sat import box_gap
from .forecast_cache import field_cache, target_cache, interpolation_cache
from .forecast_layers import hard_tracks
from .prediction_support import size_knots, size_at, size_bound


CONTRACT = 'field_continuous_collision_v1'
CONTACT_EPS = .001  # numerical separation, metres; not a comfort margin
MIN_INTERVAL = .0025
MAX_INTERVALS = 4096
HORIZON = 2.


def _support_max(length, width, lower, upper):
    """Exact maximum of L|cos(a)|+W|sin(a)| on a closed angle interval."""
    lower, upper = min(lower, upper), max(lower, upper)
    value = max(length*abs(math.cos(a))+width*abs(math.sin(a)) for a in (lower, upper))
    alpha = math.atan2(width, length)
    for base in (alpha, -alpha):
        critical = base+math.ceil((lower-base)/math.pi)*math.pi
        if critical <= upper+1e-12:
            value = max(value, math.hypot(length, width))
    return value


def _array(value, label):
    points = np.asarray(value, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
        raise ValueError(label+' must be finite Nx2 points')
    return points


@interpolation_cache
def _at(nodes, knots, t):
    return np.asarray([np.interp(t, knots, column) for column in nodes.T])


def _project(nodes, geometry, arc):
    if len(geometry) == 1:
        if np.max(np.linalg.norm(nodes-geometry[0], axis=1)) > .002:
            raise ValueError('execution leaves stationary geometry')
        return np.zeros(len(nodes))
    delta = np.diff(geometry, axis=0)
    lengths = np.diff(arc)
    relative = nodes[:, None, :]-geometry[:-1]
    fractions = np.clip(np.sum(relative*delta, axis=-1)/lengths**2, 0., 1.)
    errors = np.linalg.norm(relative-fractions[:, :, None]*delta, axis=-1)
    nearest = np.argmin(errors, axis=1)
    if np.max(errors[np.arange(len(nodes)), nearest]) > .002:
        raise ValueError('execution is not supported by geometric path')
    progress=arc[nearest]+fractions[np.arange(len(nodes)), nearest]*lengths[nearest]
    if np.any(np.diff(progress)<-.002):
        raise ValueError('execution progress reverses or has ambiguous geometry projection')
    return progress


def _model(candidate, dt, extent):
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError('invalid trajectory clock')
    extent = np.asarray(extent, dtype=float)
    if extent.shape != (2,) or not np.isfinite(extent).all() or np.min(extent) <= 0:
        raise ValueError('invalid ego footprint')
    nominal = _array(candidate.waypoints, 'nominal trajectory')
    if len(nominal) < 2 or abs(len(nominal)*dt-HORIZON) > 1e-6:
        raise ValueError('contact contract requires a complete two-second trajectory')
    bounds = candidate.execution_bounds
    if len(bounds) != 2:
        raise ValueError('both slow and fast execution bounds are required')
    paths = [nominal]+[_array(path, 'execution bound') for path in bounds]
    if any(path.shape != nominal.shape for path in paths):
        raise ValueError('execution bound horizon mismatch')
    geometry = np.vstack(([0., 0.], _array(candidate.path.points, 'geometric path')))
    keep = np.r_[True, np.linalg.norm(np.diff(geometry, axis=0), axis=1) > 1e-8]
    geometry = geometry[keep]
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(geometry, axis=0), axis=1))]
    knots = np.arange(len(nominal)+1)*dt
    nodes = [np.vstack(([0., 0.], path)) for path in paths]
    progress = [_project(path, geometry, arc) for path in nodes]
    angles = [np.r_[0., path_yaws(path[1:])] for path in nodes]
    geometric_angles = path_yaws(geometry[1:]) if len(geometry)>1 else np.asarray([0.])
    return dict(extent=extent, knots=knots, nodes=nodes, progress=progress,
                angles=angles, geometry=geometry, arc=arc, geometric_angles=geometric_angles)


@target_cache
def _track(track, field_dt):
    xy = _array(track['xy'], 'prediction')
    sigma = np.asarray(track['sigma'], dtype=float)
    size = np.asarray(track['extent'], dtype=float)
    if (len(xy)<2 or (len(xy)-1)*field_dt<HORIZON-1e-6
            or sigma.shape!=(len(xy),) or not np.isfinite(sigma).all() or np.min(sigma)<=0
            or size.shape!=(2,) or not np.isfinite(size).all() or np.min(size)<=0
            or not np.isfinite(track['yaw']) or not np.isfinite(track['confidence'])
            or not 0<=track['confidence']<=1):
        raise ValueError('invalid or incomplete predicted footprint')
    if track.get('source') not in ('fused','ego','rsu','low_lidar'):
        raise ValueError('unrecognised prediction source')
    identifier=track.get('id')
    if isinstance(identifier,(int,np.integer)):
        identifier=int(identifier)
    elif identifier is not None:
        identifier=str(identifier)
    return dict(xy=xy, knots=np.arange(len(xy))*field_dt, size=size, sizes=size_knots(track),
                yaw=float(track['yaw']), source=str(track['source']), id=identifier)


def _interval_gap(model, target, start, end):
    """Enclose complete bounded arc and rotation, relative to object midpoint."""
    middle=.5*(start+end)
    heading=float(np.interp(middle, model['knots'], model['angles'][0]))
    forward=np.array([math.sin(heading), math.cos(heading)])
    right=np.array([math.cos(heading), -math.sin(heading)])
    stations=[float(np.interp(t, model['knots'], progress))
              for progress in model['progress'] for t in (start,end)]
    low, high=min(stations),max(stations)
    arc=model['arc'];geometry=model['geometry']
    included=(arc>=low-1e-10)&(arc<=high+1e-10)
    # Include supplied positions as well as projected geometry. This accounts
    # for float32 rollout/projection error without pretending it is exactly zero.
    measured=[_at(nodes,model['knots'],t) for nodes in model['nodes'] for t in (start,end)]
    positions=np.vstack((geometry[included],_at(geometry,arc,low),_at(geometry,arc,high),*measured))
    angles=[float(np.interp(t,model['knots'],yaw))
            for yaw in model['angles'] for t in (start,end)]
    if len(geometry)>1:
        segments=(arc[:-1]<=high+1e-10)&(arc[1:]>=low-1e-10)
        angles.extend(model['geometric_angles'][segments].tolist())
    lo,hi=min(angles)-heading,max(angles)-heading
    length,width=model['extent']
    half_length=_support_max(length,width,lo,hi)
    half_width=_support_max(width,length,lo,hi)
    first=_at(target['xy'],target['knots'],start)
    last=_at(target['xy'],target['knots'],end)
    relative=positions-.5*(first+last)
    f=relative.dot(forward);r=relative.dot(right)
    center=.5*(f.min()+f.max())*forward+.5*(r.min()+r.max())*right
    # Object centre is linear inside each base interval. Its entire motion is
    # contained in a disc with this radius around its midpoint.
    motion=.5*float(np.linalg.norm(last-first))
    enclosing=(half_length+.5*float(np.ptp(f))+motion,
               half_width+.5*float(np.ptp(r))+motion)
    return float(box_gap(-center,heading,target['yaw'],enclosing,size_bound(target,start,end)))


def _sample_contact(model,target,times):
    """Positive contacts reject early; clear samples never constitute proof."""
    for t in times:
        object_xy=_at(target['xy'],target['knots'],t)
        for index,(nodes,yaw) in enumerate(zip(model['nodes'],model['angles'])):
            ego_xy=_at(nodes,model['knots'],t)
            angle=float(np.interp(t,model['knots'],yaw))
            if float(box_gap(object_xy-ego_xy,angle,target['yaw'],model['extent'],size_at(target,t)))<=CONTACT_EPS:
                return dict(time_s=float(t),execution=('nominal','slow','fast')[index])
    return None


@field_cache
def continuous_contact(field, candidate, dt, ego_extent):
    """Return a JSON-safe, fail-closed continuous collision certificate.

    Every fused and independent single-view hypothesis is checked. Supplied
    fast/slow paths must lie on candidate.path.points. The proof includes all
    geometric arc states between their progress bounds, not just the three
    sampled trajectories or the Gaussian risk heat map.
    """
    proof=dict(contract=CONTRACT,ok=False,reason='unvalidated',horizon_s=HORIZON,
        method='adaptive_relative_swept_obb_sat',contact_epsilon_m=CONTACT_EPS,
        minimum_interval_s=MIN_INTERVAL,sigma_used_for_hard_contact=False,
        execution_model='complete_geometric_arc_between_nominal_fast_slow_progress',
        hypotheses=[],intervals_checked=0,subdivisions=0,min_clearance_lower_bound_m=None)
    try:
        model=_model(candidate,float(dt),ego_extent)
        field_dt=float(field.dt)
        if not np.isfinite(field_dt) or field_dt<=0 or not isinstance(field.tracks,(list,tuple)):
            raise ValueError('invalid field clock or hypotheses')
        targets=[_track(track,field_dt) for track in hard_tracks(field)]
        proof["unobserved_velocity_prior_role"]="risk_cost_only; current_body_and_nominal_motion_retained"
        proof["unobserved_velocity_prior_count"]=len(field.tracks)-len(targets)
        proof['trajectory_dt']=float(dt);proof['field_dt']=field_dt
        # Splitting at all position knots is essential to the linear-centre
        # bound. Recursive intervals remain wholly within these base pieces.
        ticks=np.unique(np.r_[model['knots'],np.arange(int(math.ceil(HORIZON/field_dt))+1)*field_dt,HORIZON])
        ticks=ticks[(ticks>=0.)&(ticks<=HORIZON+1e-9)]
        ticks=np.clip(ticks,0.,HORIZON)
        lower_bounds=[]
        for target in targets:
            item=dict(source=target['source'],id=target['id'],ok=False,
                      intervals_checked=0,min_clearance_lower_bound_m=None)
            proof['hypotheses'].append(item)
            observed=_sample_contact(model,target,ticks)
            if observed is not None:
                item['contact']=observed;proof['reason']='predicted_footprint_contact'
                return proof
            stack=[(float(a),float(b)) for a,b in zip(ticks,ticks[1:]) if b-a>1e-10]
            minimum=None
            while stack:
                start,end=stack.pop()
                proof['intervals_checked']+=1;item['intervals_checked']+=1
                if proof['intervals_checked']>MAX_INTERVALS:
                    proof['reason']='contact_proof_budget_exhausted';return proof
                gap=_interval_gap(model,target,start,end)
                if not np.isfinite(gap):raise ValueError('nonfinite contact separation')
                if gap>CONTACT_EPS:
                    minimum=gap if minimum is None else min(minimum,gap)
                    continue
                middle=.5*(start+end)
                observed=_sample_contact(model,target,(middle,))
                if observed is not None:
                    item['contact']=observed;proof['reason']='predicted_footprint_contact';return proof
                if end-start<=MIN_INTERVAL:
                    proof['reason']='swept_separation_unproven'
                    item['unresolved_interval_s']=[start,end];return proof
                proof['subdivisions']+=1
                stack.extend(((start,middle),(middle,end)))
            item.update(ok=True,min_clearance_lower_bound_m=minimum)
            if minimum is not None:lower_bounds.append(minimum)
        proof.update(ok=True,reason='continuous_execution_tube_separated',
                     min_clearance_lower_bound_m=min(lower_bounds) if lower_bounds else None)
        return proof
    except Exception as error:
        proof.update(ok=False,reason='invalid_contact_input',detail=type(error).__name__+': '+str(error))
        return proof

import sys
from .contact_cache import install as _install_geometry_cache
_install_geometry_cache(sys.modules[__name__])
from .projection_contact import install as _install_direct_bound
_install_direct_bound(sys.modules[__name__])
