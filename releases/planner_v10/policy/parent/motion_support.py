"""Explicit bounded occupancy when a detected object's velocity is unobserved.

This engineering model assumes centre speed <= the existing tracker clip
(35 m/s). It is not a physical-world guarantee and does not infer zero velocity
from a one-hit track. No actor truth, route ID or scenario state is consumed.
"""
import copy
import numpy as np

CONTRACT = 'unobserved_velocity_occupancy_v1'
SPEED_BOUND_MPS = 35.0


def size_knots(track):
    base = np.asarray(track['extent'], dtype=float)
    values = track.get('extent_knots')
    if values is None:
        return None
    values = np.asarray(values, dtype=float)
    if (base.shape != (2,) or values.shape != (len(track['xy']), 2)
            or not np.isfinite(values).all() or np.any(values < base)):
        raise ValueError('Time-indexed occupancy must enclose the measured footprint')
    return values


def size_at(target, time):
    values = target.get('sizes')
    if values is None:
        return target['size']
    return np.array([np.interp(time, target['knots'], values[:, i]) for i in range(2)])


def size_bound(target, start, end):
    values = target.get('sizes')
    if values is None:
        return target['size']
    internal = (target['knots'] > start) & (target['knots'] < end)
    return np.vstack((size_at(target, start), values[internal], size_at(target, end))).max(axis=0)


def augment(track, dt):
    """Keep measured centre; enclose all bounded-speed displacement directions.

    Missing history metadata is an integration error for dynamic track sources.
    Known velocity cases retain the original object byte-for-byte. This module
    only addresses no temporal support; biased/mismatched CV remains separate.
    """
    if track.get('source') == 'low_lidar':
        return track
    hits = track.get('hits')
    if not isinstance(hits, int) or isinstance(hits, bool) or hits < 1:
        raise ValueError('Observed hit count is required for velocity support')
    if hits >= 2:
        return track
    xy = np.asarray(track['xy'], dtype=float)
    age = float(track['age'])
    if (xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all()
            or not np.isfinite(age) or age < 0 or not np.isfinite(dt) or dt <= 0):
        raise ValueError('Invalid unobserved velocity input')
    # A single observation has no measured velocity. The original zero-CV
    # extrapolation is not evidence of stationarity. The disk reachable set
    # is enclosed by a box aligned with the measured body, independently of yaw.
    out = copy.deepcopy(track)
    out['xy'] = np.repeat(xy[:1], len(xy), axis=0).tolist()
    radius = SPEED_BOUND_MPS * (age + np.arange(len(xy)) * dt)
    out['extent_knots'] = (np.asarray(track['extent']) + radius[:, None]).tolist()
    out['motion_support'] = dict(contract=CONTRACT, state='velocity_unobserved',
        observed_hits=hits, speed_bound_mps=SPEED_BOUND_MPS,
        bound_source='existing_tracker_35mps_clip_model_assumption_not_physical_guarantee',
        all_displacement_directions=True, measurement_age_s=age)
    size_knots(out)
    return out


def debias_cv(track, dt, momentum):
    """Remove the *known zero initialization* attenuation, not sensor error.

    Valid only for the two existing CV trackers with v0=0 and fixed EMA
    momentum. Does not assert constant velocity or eliminate acceleration,
    association, delay, pose and position-measurement errors.
    """
    hits=track.get('hits')
    if not isinstance(hits,int) or isinstance(hits,bool) or hits<1:
        raise ValueError('EMA observation support required')
    if track.get('predictor') not in ('perception_cv','single_source_cv'):
        raise ValueError('Cannot debias an unverified prediction model')
    if not np.isfinite(momentum) or not 0.<=momentum<1. or not np.isfinite(dt) or dt<=0.:
        raise ValueError('Invalid EMA configuration')
    if hits==1:return track
    xy=np.asarray(track['xy'],dtype=float);age=float(track['age'])
    if xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<2 or not np.isfinite(xy).all() or not np.isfinite(age) or age<0.:
        raise ValueError('Invalid CV geometry')
    velocity=(xy[-1]-xy[0])/((len(xy)-1)*dt)
    expected=xy[0]+np.arange(len(xy))[:,None]*dt*velocity
    if not np.allclose(xy,expected,atol=1e-4,rtol=1e-5):
        raise ValueError('Prediction is not constant velocity')
    factor=1.-momentum**(hits-1)
    corrected=velocity/factor
    out=copy.deepcopy(track)
    out['xy']=(xy[0]+age*(corrected-velocity)+np.arange(len(xy))[:,None]*dt*corrected).tolist()
    out['velocity_initialization_correction']=dict(contract='zero_initialized_ema_cv_debias_v1',
        observed_hits=hits,momentum=momentum,normalization=factor,
        original_velocity=velocity.tolist(),corrected_velocity=corrected.tolist(),
        uncertainty_removed='zero_initialization_only')
    return out


def prepare(track, dt):
    if track.get('source') == 'low_lidar':return track
    corrected=debias_cv(track,dt,float(track['velocity_momentum']))
    return augment(corrected,dt)


def preflight(session, selected):
    """Request L2 review; never authorize motion or overrule native L3."""
    from .field import assemble
    manager=session.manager
    if manager._current_ego_actor is None:
        return dict(required=False,reason='no_own_actor')
    if not session.streams.dual_fresh or session.batch!=(int(session.agent.step),2):
        # Existing native freshness/emergency logic remains responsible here.
        return dict(required=False,reason='no_current_dual_observation')
    age=max(0.,manager._current_timestamp-session.streams.stamps['rsu'])
    field=assemble(manager,session.streams,selected.path.points,manager.prediction_dt,10,age,
                   session.agent.infer.trust_risk_runtime[0].tracker)
    changed=[t for t in field.tracks if t.get('motion_support') or t.get('velocity_initialization_correction')]
    if not changed:return dict(required=False,reason='no_changed_motion_support')
    mean,peak=field.score(selected,manager.planner_dt,manager._ego_extent())
    return dict(required=bool(peak>=1.),reason='occupied_nominal_execution' if peak>=1. else 'nominal_execution_separated',
        peak=peak,mean=mean,step=int(session.agent.step),
        sources=[dict(source=t['source'],id=t['id'],hits=t['hits'],unknown_velocity=bool(t.get('motion_support'))) for t in changed])


def _contains_measured_center(box, center, point):
    yaw=float(box['yaw']);delta=np.asarray(point)-center
    longitudinal=np.dot(delta,[np.sin(yaw),np.cos(yaw)])
    lateral=np.dot(delta,[np.cos(yaw),-np.sin(yaw)])
    return abs(longitudinal)<=box['extent'][0] and abs(lateral)<=box['extent'][1]


def prepare_tracks(tracks, dt):
    """Reuse independent temporal support only for an unambiguous physical match.

    Keep every measured box and all matching velocity hypotheses. Class labels
    do not establish physical identity; agreement is checked at the new box's
    capture time, using only detector geometry and observed CV history.
    """
    corrected=[t if t.get('source')=='low_lidar' else debias_cv(t,dt,float(t['velocity_momentum'])) for t in tracks]
    result=[]
    for track in corrected:
        if track.get('source')=='low_lidar' or track['hits']>=2:
            result.append(track);continue
        center=np.asarray(track['xy'][0],dtype=float);age=float(track['age']);matches=[]
        for anchor in corrected:
            if (anchor.get('source') not in ('ego','rsu') or anchor['source']==track['source']
                    or anchor['hits']<3 or anchor['age']>dt+1e-6):continue
            points=np.asarray(anchor['xy'],dtype=float)
            velocity=(points[-1]-points[0])/((len(points)-1)*dt)
            at_capture=points[0]-age*velocity
            if (_contains_measured_center(track,center,at_capture)
                    and _contains_measured_center(anchor,at_capture,center)):
                matches.append((anchor,velocity,at_capture))
        # Distinct plausible objects are ambiguous: never select a convenient
        # velocity. Multiple coincident views retain every matched hypothesis.
        consistent=bool(matches) and all(
            _contains_measured_center(a,pa,pb) and _contains_measured_center(b,pb,pa)
            for a,va,pa in matches for b,vb,pb in matches)
        if not consistent:
            result.append(augment(track,dt));continue
        for anchor,velocity,at_capture in matches:
            out=copy.deepcopy(track)
            out['xy']=(center+(age+np.arange(len(track['xy']))*dt)[:,None]*velocity).tolist()
            out['motion_support']=dict(contract=CONTRACT,state='independent_observed_velocity',
                observed_hits=track['hits'],anchor_source=anchor['source'],anchor_id=anchor['id'],
                anchor_hits=anchor['hits'],anchor_age_s=anchor['age'],anchor_label=anchor['label'],
                measurement_age_s=age,capture_center_residual_m=float(np.linalg.norm(center-at_capture)),
                association='mutual_measured_footprint_center_containment_at_capture',
                matched_hypotheses=len(matches),velocity_mps=velocity.tolist())
            result.append(out)
    return result
