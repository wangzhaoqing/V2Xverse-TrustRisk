"""Measured body geometry and delivered nominal vehicle/pedestrian forecasts.

Extra extreme-speed, unobserved-start and acceleration envelopes removed.
"""
import numpy as np
from .corroborated_motion import share as share_observed_motion

CONTRACT = 'observed_nominal_forecasts_only_lean_v1'
# Compatibility for retired visibility diagnostics, not an active envelope.
SPEED_BOUND_MPS = 35.


def size_knots(track):
    values = track.get('extent_knots')
    if values is None:
        return None
    values = np.asarray(values,dtype=float)
    if (values.shape != (len(track['xy']),2) or not np.isfinite(values).all()
            or np.any(values < np.asarray(track['extent']))):
        raise ValueError('Invalid time-indexed body extent')
    return values


def size_at(target,time):
    values = target.get('sizes')
    if values is None:
        return target['size']
    return np.asarray([np.interp(time,target['knots'],values[:,i]) for i in range(2)])


def size_bound(target,start,end):
    values = target.get('sizes')
    if values is None:
        return target['size']
    inside = (target['knots']>start)&(target['knots']<end)
    return np.vstack((size_at(target,start),values[inside],size_at(target,end))).max(axis=0)



def prepare_track(track,dt):
    return track


def prepare_tracks(tracks,dt,manager=None):
    # No fabricated speed/intent/acceleration envelopes. Retain actual
    # shared observations and the predictor's delivered nominal forecasts.
    return share_observed_motion(tracks,dt,manager)


def roi_motion(pos,velocity,pad,heading,label,hits,momentum,age,horizon):
    return pos,pos+velocity*horizon,pad


def new_vehicle_motion_unknown(session):
    """Review unmeasured vehicle speed or observed pedestrian intent in L0."""
    tracker = session.agent.infer.trust_risk_runtime[0].tracker
    for prediction in session.manager._physical_predictions or []:
        track = tracker._tracks.get(prediction.track_id)
        if prediction.label==1 and track is not None:
            return True
        if prediction.label == 0 and track is not None and track.hits <= 1 and prediction.age < .25:
            return True
    now = session.manager._current_timestamp
    return any((u.label==1 or (u.label == 0 and u.hits <= 1 and 0. <= now-u.stamp+u.age < .25))
               for u in session.streams.cloud.uploads)
