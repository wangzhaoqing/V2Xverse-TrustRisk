"""Time-indexed oriented occupancy potential in the current ego [right, forward] frame."""
import numpy as np
from .prediction_support import prepare_tracks, size_knots
from .forecast_layers import maximum as risk_maximum


MEASURED_HALF_EXTENT_FLOOR_M = .04
MAX_MEASURED_HALF_EXTENT_M = 15.


class OccupancyField:
    """Each mode carries knots from t=0. Max preserves separate hypotheses without double voting."""

    def __init__(self, tracks, dt):
        self.tracks = tracks
        self.dt = float(dt)
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError('Invalid prediction clock')
        for track in tracks:
            xy = np.asarray(track['xy'])
            sigma = np.asarray(track['sigma'])
            sizes = track['extent']
            size_knots(track)
            if (xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2 or sigma.shape != (len(xy),)
                    or not np.isfinite(xy).all() or not np.isfinite(sigma).all() or min(sigma) <= 0
                    or len(sizes) != 2 or not np.isfinite(sizes).all() or min(sizes) <= 0
                    or not np.isfinite(track['yaw']) or not 0 <= track['confidence'] <= 1):
                raise ValueError('Invalid forecast geometry')

    def query(self, x, y, t, heading=0., length=0., width=0.):
        """Conservative separating-axis gap of oriented boxes, Gaussian falloff outside overlap."""
        value = np.zeros(np.broadcast(x, y, t).shape)
        for tr in self.tracks:
            xy = np.asarray(tr['xy'])
            knots = np.arange(len(xy)) * self.dt
            if np.min(t) < 0 or np.max(t) > knots[-1] + 1e-6:
                raise ValueError('Query outside prediction horizon')
            dx = x - np.interp(t, knots, xy[:, 0])
            dy = y - np.interp(t, knots, xy[:, 1])
            yaw = tr['yaw']
            l_obj, w_obj = tr['extent']
            if tr.get('extent_knots') is not None:
                sizes = size_knots(tr)
                l_obj, w_obj = [np.interp(t,knots,sizes[:,i]) for i in range(2)]
            cos_d, sin_d = np.abs(np.cos(heading-yaw)), np.abs(np.sin(heading-yaw))
            gap = np.maximum.reduce(np.broadcast_arrays(
                np.abs(dx*np.sin(yaw) + dy*np.cos(yaw)) - l_obj - length*cos_d - width*sin_d,
                np.abs(dx*np.cos(yaw) - dy*np.sin(yaw)) - w_obj - width*cos_d - length*sin_d,
                np.abs(dx*np.sin(heading) + dy*np.cos(heading)) - length - l_obj*cos_d - w_obj*sin_d,
                np.abs(dx*np.cos(heading) - dy*np.sin(heading)) - width - w_obj*cos_d - l_obj*sin_d))
            sigma = np.interp(t, knots, tr['sigma'])
            tail = (.5 + .5*tr['confidence']) * np.exp(-.5 * (np.maximum(0., gap)/sigma)**2)
            value = np.maximum(value, risk_maximum(tr)*np.where(gap <= 0., 1., tail))
        return value

    def score(self, candidate, dt, extent, query=None):
        """Enclose the nominal, fast and slow centers, including heading differences."""
        times = np.linspace(0., dt*len(candidate.waypoints),
                            int(np.ceil(dt*len(candidate.waypoints)/.1)) + 1)
        knots = np.arange(len(candidate.waypoints)+1) * dt
        paths = []
        angles = []
        for path in [candidate.waypoints] + list(candidate.execution_bounds):
            nodes = np.vstack(([0., 0.], path))
            p = np.column_stack([np.interp(times, knots, v) for v in nodes.T])
            paths.append(p)
            delta = np.diff(p, axis=0, prepend=p[:1])
            angle = np.arctan2(delta[:, 0], delta[:, 1])
            for j in np.flatnonzero(np.linalg.norm(delta, axis=1) < 1e-6):
                angle[j] = angle[j-1] if j else 0.
            angles.append(angle)
        center = .5*(paths[1]+paths[2])
        heading = angles[0]
        forward = np.stack((np.sin(heading), np.cos(heading)), axis=-1)
        right = np.stack((np.cos(heading), -np.sin(heading)), axis=-1)
        lengths, widths = [], []
        for path, angle in zip(paths, angles):
            cosine = np.abs(np.cos(angle-heading))
            sine = np.abs(np.sin(angle-heading))
            lengths.append(np.abs(((path-center)*forward).sum(axis=1)) + extent[0]*cosine + extent[1]*sine)
            widths.append(np.abs(((path-center)*right).sum(axis=1)) + extent[1]*cosine + extent[0]*sine)
        if query is None:
            query = self.query
        risk = query(center[:, 0], center[:, 1], times, heading,
                          np.max(lengths, axis=0), np.max(widths, axis=0))
        return float(np.trapz(risk, times)/times[-1]), float(np.max(risk))


def _oriented_measurement(polygon):
    """Enclose every measured corner about the measured shape centroid.

    PCA selects axes, not box validity or a reason to discard a thin target.
    Eigenvalue order need not equal projected-range order for skewed corners.
    Select the long axis by range, then keep that exact axis with its yaw and
    maximum absolute corner projection. This encloses asymmetric boxes.
    The existing prediction translates the shape to its current/future center;
    the old measured position is not an extra occupied historical tail. The
    axes/extent pair must stay together even if skew makes width exceed length.
    The numerical floor only enlarges finite measured geometry.
    """
    points = np.asarray(polygon, dtype=float)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError('Invalid tracked footprint')
    centroid=points.mean(axis=0)
    centered=points-centroid
    # Avoid overflowing the covariance for finite but absurd coordinates.
    # Any accepted <15 m half-extent OBB fits this loose coordinate bound.
    if (not np.isfinite(centered).all()
            or np.max(np.abs(centered))>2.*MAX_MEASURED_HALF_EXTENT_M):
        raise ValueError('Invalid measured box dimensions')
    try:eigenvalues,axes=np.linalg.eigh(centered.T.dot(centered))
    except np.linalg.LinAlgError as error:
        raise ValueError('Invalid measured box dimensions: '+str(error))
    # A line/point (including numerical rank deficiency) is not a positive
    # two-dimensional measured box. Positive narrow rectangles remain valid.
    if (not np.isfinite(eigenvalues).all() or eigenvalues[-1]<=0.
            or eigenvalues[0]<=np.finfo(float).eps*eigenvalues[-1]):
        raise ValueError('Invalid measured box dimensions: degenerate footprint')
    ranges=np.ptp(centered.dot(axes),axis=0)
    long_axis=int(np.argmax(ranges));short_axis=1-long_axis
    projections=centered.dot(axes)
    raw=np.max(np.abs(projections),axis=0)[[long_axis,short_axis]]
    if not np.isfinite(raw).all() or np.max(raw)>=MAX_MEASURED_HALF_EXTENT_M:
        raise ValueError('Invalid measured box dimensions')
    extent=np.maximum(raw,MEASURED_HALF_EXTENT_FLOOR_M)
    yaw=float(np.arctan2(axes[0,long_axis],axes[1,long_axis]))
    proof=dict(method='pca_measured_shape_corner_enclosure_v1',
        axis_selection='largest_projected_range_with_matching_yaw',
        anchor='measured_shape_centroid',anchor_xy=centroid.tolist(),
        polygon_centroid_xy=centroid.tolist(),
        pca_axis_projection_ranges_m=ranges.tolist(),length_axis_index=long_axis,
        raw_half_extent_m=raw.tolist(),raw_min_half_extent_m=float(np.min(raw)),
        numerical_half_extent_floor_m=MEASURED_HALF_EXTENT_FLOOR_M,
        floor_applied=bool(np.any(raw<MEASURED_HALF_EXTENT_FLOOR_M)),
        half_extent_m=extent.tolist(),yaw_rad=yaw,
        scope='measured_shape_centroid_enclosure_translated_with_existing_prediction; floor_only_enlarges; no_object_removed')
    return extent.tolist(),yaw,proof


def oriented_extent(polygon):
    """Return (half-length/half-width, yaw), retaining the existing API.

    The measured shape is enclosed around its centroid and then translated by
    the existing forecast; no previous measured position is added as a tail.
    """
    extent,yaw,_=_oriented_measurement(polygon)
    return extent,yaw


def assemble(manager, streams, reference, dt, steps, rsu_age, tracker):
    now = manager._current_timestamp
    local = streams.cloud.for_ego(now, streams.origin, streams.yaw, [reference],
                                  dt*steps, manager._dynamic_stop_distance(manager._current_ego_speed))
    tracks = []
    for pred in manager._physical_predictions:
        points = manager._prediction_positions(pred)
        if len(points) < steps or len(pred.sigma) < steps:
            raise ValueError('Incomplete cooperative forecast horizon')
        current, _ = manager._current_position(pred, points, manager._current_ego_actor)
        extent, yaw = manager._extent(pred)
        geometry = 'native_prior'
        measured = None
        tracked = tracker._tracks.get(pred.track_id)
        if tracked is not None and manager._current_ego_actor is not None:
            pose = manager._current_ego_actor.get_transform()
            polygon = manager._world_to_local(tracked.world_polygon, pose)
            extent, yaw, measured = _oriented_measurement(polygon)
            measured.update(placement='translated_with_existing_prediction',
                forecast_anchor_xy=np.asarray(current,dtype=float).tolist(),
                shape_translation_xy=(np.asarray(current,dtype=float)-np.asarray(measured['anchor_xy'])).tolist())
            geometry = 'tracked_detector_box'
        # The existing prediction clock starts at +dt. Do not advance delayed boxes a second time.
        sigma = np.r_[pred.sigma[0], pred.sigma[:steps]]
        sigma = np.hypot(sigma, rsu_age * float(pred.metadata.get('speed', 0.)))
        track=dict(source='fused', predictor=pred.source, id=int(pred.track_id),
                           label=int(pred.label), xy=np.vstack((current, points[:steps])).tolist(),
                           sigma=sigma.tolist(), confidence=float(pred.confidence), yaw=yaw,
                           extent=list(extent), geometry=geometry, age=float(pred.age),
                           hits=int(tracked.hits) if tracked is not None else 0,
                           velocity_momentum=float(tracker.velocity_momentum))
        if measured is not None:track['measured_geometry']=measured
        tracks.append(track)
    times = np.arange(steps+1)*dt
    for m in local.modes:
        xy = np.asarray(m['xy']) + times[:, None]*np.asarray(m['velocity'])
        extent = m['box'] or [m['radius'], m['radius']]
        tracks.append(dict(source=m['source'], id=int(m['track']), label=int(m['label']),
                           xy=xy.tolist(), sigma=(m['sigma']+times*m['growth']).tolist(),
                           extent=extent, yaw=m['heading'], confidence=m['confidence'],
                           age=m['age'], group=m['object'], predictor='single_source_cv',
                           corroborated_stationary=bool(m.get('corroborated_stationary',False)),
                           hits=int(m.get('hits',0)), velocity_momentum=float(m['velocity_momentum'])))
    return OccupancyField(prepare_tracks(tracks,dt,manager), dt)
