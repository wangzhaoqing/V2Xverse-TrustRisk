"""Perception-only proof that a held stationary vehicle lies outside the ego corridor."""
import numpy as np

from team_code.trustrisk.physical_geometry import box_gap, path_yaws


def stationary_group(field,actor_id):
    fused=[t for t in field.tracks if t['source']=='fused' and t['id']==actor_id
           and t['label']==0 and t['confidence']>=.7]
    if len(fused)!=1:
        return []
    groups={}
    for track in field.tracks:
        if track['source'] in ('ego','rsu') and '+' in str(track.get('group','')):
            groups.setdefault(track.get('group'),[]).append(track)
    matching=[]
    for group in groups.values():
        if len(group)!=2 or {t['source'] for t in group}!={'ego','rsu'}:
            continue
        # The ego view can weaken beside a parked body while RSU and fused
        # detection remain reliable. Require positive support from BOTH views
        # and mean source reliability, without shrinking either risk envelope.
        confidence=[t['confidence'] for t in group]
        if min(confidence)<.5 or np.mean(confidence)<.7:
            continue
        if (min(t.get('hits',0) for t in group)<3 or
                min(t.get('age',0.) for t in group)>=.05 or max(t.get('age',0.) for t in group)>.45
                or np.linalg.norm(np.subtract(group[0]['xy'][0],group[1]['xy'][0]))>=.6):
            continue
        members=group+fused
        if any(t['label']!=0 or
               np.max(np.linalg.norm(np.diff(np.asarray(t['xy']),axis=0)/field.dt,axis=1))>=.3
               for t in members):
            continue
        center=np.mean([t['xy'][0] for t in group],axis=0)
        if np.linalg.norm(center-fused[0]['xy'][0])<.75:
            matching.append(members)
    return matching[0] if len(matching)==1 else []


def outside_route(group,reference,extent,padding=None):
    """Require every predicted box corner to stay on the same outside side.

    The public connected lane reference, not a short learned stopped path,
    defines the corridor. A front vehicle cannot qualify by being far away.
    """
    if not group:
        return dict(ok=False,reason='stationary_corroboration')
    line=np.asarray(reference,dtype=float)
    segments=np.diff(line,axis=0)
    lengths=np.linalg.norm(segments,axis=1)
    if len(line)<4 or np.min(lengths)<1e-4:
        return dict(ok=False,reason='reference')
    tangents=segments/lengths[:,None]
    angles=np.unwrap(np.arctan2(tangents[:,0],tangents[:,1]))
    if np.ptp(angles)>.2:
        return dict(ok=False,reason='curved_corridor')
    line=np.vstack((line[0]-6.*tangents[0],line))
    segments=np.diff(line,axis=0);lengths=np.linalg.norm(segments,axis=1)
    tangents=segments/lengths[:,None]
    normals=np.column_stack((tangents[:,1],-tangents[:,0]))
    margin=max(.45,max(t['sigma'][0] for t in group)) if padding is None else float(padding)
    signed_gaps=[]
    for track in group:
        length,width=track['extent'];yaw=track['yaw']
        forward=np.array([np.sin(yaw),np.cos(yaw)])
        right=np.array([np.cos(yaw),-np.sin(yaw)])
        corners=np.asarray(track['xy'])[:,None,:]+np.asarray([
            a*length*forward+b*width*right for a,b in ((-1,-1),(-1,1),(1,1),(1,-1))])[None,:,:]
        corners=corners.reshape(-1,2)
        relative=corners[:,None,:]-line[:-1]
        u=np.sum(relative*segments,axis=-1)/lengths**2
        clipped=np.clip(u,0.,1.)
        errors=np.linalg.norm(relative-clipped[:,:,None]*segments,axis=-1)
        closest=np.argmin(errors,axis=1)
        station_u=u[np.arange(len(corners)),closest]
        if np.any((closest==0)&(station_u<0.)) or np.any((closest==len(segments)-1)&(station_u>1.)):
            return dict(ok=False,reason='outside_reference_support')
        signed=np.sum(relative[np.arange(len(corners)),closest]*normals[closest],axis=1)
        ego_width=extent[1]*np.abs(tangents[closest,1])+extent[0]*np.abs(tangents[closest,0])
        signed_gaps.append((signed,ego_width+margin))
    left=min(float(np.min(-s-w)) for s,w in signed_gaps)
    right=min(float(np.min(s-w)) for s,w in signed_gaps)
    clearance=max(left,right)
    return dict(ok=clearance>.05,reason='corroborated_vehicle_outside_corridor',
                lateral_margin_m=clearance,uncertainty_margin_m=margin,
                side='right' if right>left else 'left',
                group=group[0].get('group'),sources=sorted(t['source'] for t in group))


def outside_candidate_corridor(group,reference,extent,shift):
    """Classify roadside geometry, then prove its padded candidate corridor.

    A small in-lane nudge can clear an uncertain roadside boundary even when
    the centerline's padded corridor cannot. A vehicle intruding into the
    nominal physical body corridor never qualifies for this hold recovery.
    Full actual path, road, execution bounds and timed checks remain separate.
    """
    nominal=outside_route(group,reference,extent,padding=0.)
    if not nominal['ok'] or abs(shift)>.85001:
        return dict(nominal,ok=False,reason='nominal_body_corridor_occupied')
    line=np.asarray(reference,dtype=float)
    tangent=np.gradient(line,axis=0)
    tangent/=np.linalg.norm(tangent,axis=1)[:,None]
    normals=np.column_stack((tangent[:,1],-tangent[:,0]))
    proof=outside_route(group,line+float(shift)*normals,extent)
    proof.update(nominal_body_margin_m=nominal['lateral_margin_m'],reference_offset_m=float(shift))
    return proof


def spatial_check(field,candidate,manager,module):
    """Check the complete geometric path as well as the timed native checks."""
    points=module.sample_polyline(np.vstack(([0.,0.],candidate.path.points)),.35)
    headings=module.path_yaws(points)
    extent=manager._ego_extent()
    clearances=[]
    for pred in manager._physical_predictions:
        future=manager._prediction_positions(pred)
        if len(future)<2 or np.max(np.linalg.norm(np.diff(future,axis=0)/manager.prediction_dt,axis=1))>=.3:
            continue
        current,_=manager._current_position(pred,future,manager._current_ego_actor)
        size,yaw=manager._extent(pred)
        clearances.append(float(np.min(module.box_gap(current-points,headings,yaw,extent,size))))
    minimum=min(clearances) if clearances else -1.
    times=np.linspace(0.,len(candidate.waypoints)*manager.planner_dt,11)
    peak=float(np.max(field.query(points[None,:,0],points[None,:,1],times[:,None],
                                  headings[None,:],extent[0],extent[1])))
    return dict(ok=bool(minimum>=manager.admissible_clearance and peak<.95),
                full_static_clearance_m=minimum,full_potential_peak=peak)


class CompleteCorridorPreference:
    """Soft preference for a supported spatial curve that has somewhere to go.

    This is deliberately independent of arrival time: every observed source's
    *whole supplied forecast* is retained as a spatial swept footprint. It is
    a route preference, never a replacement for timed contact, road or vehicle
    execution checks. A moving actor may clear before ego arrives, so neither
    an overlap nor an unresolved enclosing box is a hard veto here.

    Curve centre and body heading are linear between the actual geometric
    knots (headings use native path_yaws). Each small station interval is
    enclosed by one oriented box, including its complete heading sweep. Object
    translation is enclosed on every original forecast segment, subdivided to
    the same spatial resolution. Thus between-knot contact is included; clear
    samples alone do not establish a clear corridor. As resolution tends to
    zero these enclosing shapes converge to the supplied poses. The reported
    enclosure radius bounds the spatial approximation, not prediction error.

    Construct once per current field/ego extent. Identical spatial curves used
    by multiple speed profiles share the cached score. No source is discarded
    or shrunk; stationarity, persistence and confidence only scale soft cost.
    """

    METHOD = 'complete_spatial_swept_obb_soft_preference_v1'

    def __init__(self, field, extent, spacing=.2, weight=8.):
        self.extent = np.asarray(extent, dtype=float)
        self.spacing = float(spacing)
        self.weight = float(weight)
        if (self.extent.shape != (2,) or not np.isfinite(self.extent).all()
                or np.min(self.extent) <= 0. or not np.isfinite(self.spacing)
                or self.spacing <= 0. or not np.isfinite(self.weight) or self.weight < 0.):
            raise ValueError('Finite positive corridor geometry and resolution required')
        dt = float(field.dt)
        if not np.isfinite(dt) or dt <= 0.:
            raise ValueError('Finite positive forecast clock required')
        self.tracks = []
        for track in field.tracks:
            points = np.asarray(track['xy'], dtype=float).copy()
            size = np.asarray(track['extent'], dtype=float).copy()
            confidence = float(track['confidence'])
            yaw = float(track['yaw'])
            source = str(track['source'])
            if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 2
                    or not np.isfinite(points).all() or size.shape != (2,)
                    or not np.isfinite(size).all() or np.min(size) <= 0.
                    or not np.isfinite(confidence+yaw) or not 0. <= confidence <= 1.
                    or source not in ('fused','ego','rsu','low_lidar')):
                raise ValueError('Invalid complete-corridor forecast footprint')
            delta = np.diff(points, axis=0)
            speed = float(np.max(np.linalg.norm(delta, axis=1))/dt)
            # Smoothly reduce untimed influence of moving forecasts. Every
            # source still contributes, including an unconfirmed parked box.
            near_stationary = 1./(1.+(speed/.3)**2)
            corroborated = bool(track.get('corroborated_stationary', False))
            motion_weight = 1. if corroborated else .25+.65*near_stationary
            hits = float(track.get('hits', 3. if source == 'fused' else 0.))
            if not np.isfinite(hits) or hits < 0.:
                raise ValueError('Invalid observation persistence')
            persistence_weight = .5+.5*(1.-np.exp(-hits/3.))
            reliability_weight = .25+.75*confidence
            mids, radii = [], []
            for first, last in zip(points[:-1], points[1:]):
                count = max(1, int(np.ceil(np.linalg.norm(last-first)/self.spacing)))
                stations = np.linspace(0., 1., count+1)
                nodes = first+stations[:, None]*(last-first)
                mids.extend(.5*(nodes[:-1]+nodes[1:]))
                radii.extend(.5*np.linalg.norm(np.diff(nodes, axis=0), axis=1))
            self.tracks.append(dict(source=source, id=track.get('id'), yaw=yaw,
                size=size, midpoints=np.asarray(mids), radii=np.asarray(radii),
                speed_mps=speed, confidence=confidence, hits=hits,
                corroborated_stationary=corroborated,
                near_stationary_weight=motion_weight,
                persistence_weight=float(persistence_weight),
                reliability_weight=reliability_weight,
                soft_weight=float(motion_weight*persistence_weight*reliability_weight),
                forecast_horizon_s=(len(points)-1)*dt))
        self._cache = {}
        self.cache_hits = 0
        self.evaluations = 0

    @staticmethod
    def _rotation_support(length, width, half_angle):
        angle = np.minimum(np.asarray(half_angle), np.arctan2(width, length))
        return length*np.cos(angle)+width*np.sin(angle)

    def score(self, candidate):
        return self.score_geometry(candidate.path.points)

    def score_geometry(self, value):
        raw = np.asarray(value, dtype=float)
        if (raw.ndim != 2 or raw.shape[1] != 2 or not len(raw)
                or not np.isfinite(raw).all()):
            raise ValueError('Finite supported spatial geometry required')
        key = (raw.shape, raw.tobytes())
        if key in self._cache:
            self.cache_hits += 1
            return self._cache[key]
        points = np.vstack(([0.,0.], raw))
        keep = np.r_[True, np.linalg.norm(np.diff(points,axis=0),axis=1)>1e-8]
        points = points[keep]
        if len(points) < 2:
            raise ValueError('A moving corridor needs nonzero spatial support')
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
        stations = np.unique(np.r_[arc,np.arange(0.,arc[-1],self.spacing)])
        dense = np.column_stack([np.interp(stations,arc,points[:,i]) for i in (0,1)])
        heading = np.interp(stations,arc,np.r_[0.,path_yaws(points[1:])])
        angle = .5*(heading[:-1]+heading[1:])
        half_angle = .5*np.abs(np.diff(heading))
        delta = dense[1:]-dense[:-1]
        centers = .5*(dense[:-1]+dense[1:])
        forward = np.column_stack((np.sin(angle),np.cos(angle)))
        right = np.column_stack((np.cos(angle),-np.sin(angle)))
        length,width = self.extent
        enclosing_length = self._rotation_support(length,width,half_angle)+.5*np.abs(np.sum(delta*forward,axis=1))
        enclosing_width = self._rotation_support(width,length,half_angle)+.5*np.abs(np.sum(delta*right,axis=1))
        ds = np.diff(stations)
        # A conservative Hausdorff enclosure bound for any supported pose in
        # its station cell. Object segment motion is added separately below.
        ego_error = np.linalg.norm(delta,axis=1)+2.*np.sqrt(2.)*np.hypot(length,width)*np.minimum(half_angle,1.)
        tracks = []
        load = 0.
        minimum = None
        for track in self.tracks:
            relative = track['midpoints'][:,None,:]-centers[None,:,:]
            radius = track['radii'][:,None]
            gaps = box_gap(relative,angle[None,:],track['yaw'],
                (enclosing_length[None,:],enclosing_width[None,:]),
                (track['size'][0]+radius,track['size'][1]+radius))
            lower = np.min(gaps,axis=0)
            contact_length = float(np.sum(ds[lower<=0.]))
            penetration_integral = float(np.sum(ds*np.minimum(np.maximum(-lower,0.),width)))
            occupied = (contact_length+penetration_integral/width)/max(2.*length,1.)
            unweighted = float(-np.expm1(-occupied))
            weighted = float(track['soft_weight']*unweighted)
            load = max(load,weighted)
            gap = float(np.min(lower))
            minimum = gap if minimum is None else min(minimum,gap)
            tracks.append(dict(source=track['source'],id=track['id'],
                complete_forecast_horizon_s=track['forecast_horizon_s'],
                complete_spatial_support_m=float(arc[-1]),
                min_enclosing_sat_gap_m=gap,overlap_support_length_m=contact_length,
                penetration_integral_m2=penetration_integral,
                observed_forecast_max_speed_mps=track['speed_mps'],
                corroborated_stationary=track['corroborated_stationary'],hits=track['hits'],
                motion_weight=track['near_stationary_weight'],
                persistence_weight=track['persistence_weight'],
                reliability_weight=track['reliability_weight'],
                unweighted_load=unweighted,weighted_load=weighted,
                enclosure_radius_upper_bound_m=float(np.max(ego_error)+(1.+np.sqrt(2.))*np.max(track['radii']))))
        result=dict(method=self.METHOD,role='soft_untimed_corridor_preference',
            cost=float(self.weight*load),load=float(load),weight=self.weight,
            support_m=float(arc[-1]),station_cells=len(ds),spacing_m=self.spacing,
            min_enclosing_sat_gap_m=minimum,hypotheses=tracks,
            source_combination='maximum_without_double_voting',
            timed_collision_certificate=False,hard_veto=False,
            gaussian_sigma_used=False,
            geometry_model='piecewise_linear_center_and_native_chord_heading',
            forecast_model='all_supplied_piecewise_linear_centers_fixed_box_heading')
        self._cache[key]=result
        self.evaluations += 1
        return result
