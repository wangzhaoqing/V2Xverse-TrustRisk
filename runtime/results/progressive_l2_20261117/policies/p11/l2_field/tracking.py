"""Measured, recent execution-tube residuals for progressive L2 planning.

Only a previously *executed* progressive proposal/handoff belongs here.
The caller supplies the same decision clock for previous.now and now. This
module uses own-vehicle poses; no other actor truth enters the model.
"""
from collections import deque
import copy
import math

import numpy as np


WINDOW_S = 2.
BOOTSTRAP_BOUND_M = .08
NUMERIC_ALLOWANCE_M = .01
MAX_OBSERVATION_DT = .25

# Fixed before any future L2 execution, never estimated from a future tick.
# P9 RTV's first strong-brake corner sample escaped the old 5 cm tube by
# 17.83 mm. The independent minimum whole-body expansion was 67.766 mm;
# adding the existing 10 mm allowance and rounding upward gives 80 mm.
# This calibrates a tracking-model error floor, not a Gaussian risk or
# comfort padding. P9 remains failed and every new policy needs fresh tests.
BOOTSTRAP_CALIBRATION = {
    "contract": "fixed_development_bootstrap_calibration_v1",
    "source_revision": "p9",
    "case": "RTV_Q08",
    "condition": "C0",
    "decision_step": 336,
    "decision_frame": 814338,
    "observed_frames": [
        814339,
        814340,
        814341,
        814342
    ],
    "recorded_bound_m": 0.05,
    "recorded_maximum_outside_m": 0.017830854525298787,
    "minimum_full_containment_bound_m": 0.06776568210122835,
    "fixed_bootstrap_bound_m": 0.08,
    "receipt": "results/progressive_l2_20261117/diagnostics/p9_rtv_bootstrap_08_counterfactual.json",
    "receipt_sha256": "eb1192275c0b32767b9fdb52592c132b4297264ed672d610c7846a08eafa60c1",
    "selection_rule": "round_up_to_centimetre(minimum_full_containment_bound_plus_existing_0p01m_allowance)",
    "scope": "one_seen_development_counterexample; fixed_before_first_future_L2; not_a_retrospective_P9_pass_or_a_dynamics_guarantee"
}


def _finite(value, label):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError('Invalid '+label)
    value=float(value)
    if not math.isfinite(value):
        raise ValueError('Nonfinite '+label)
    return value


def _pose(value):
    return {name:_finite(value[name],'pose '+name) for name in ('x','y','yaw')}


def _points(value, count=None):
    points=np.asarray(value,dtype=float)
    if (points.ndim!=2 or points.shape[1]!=2 or len(points)<2
            or not np.isfinite(points).all() or count is not None and len(points)!=count):
        raise ValueError('Invalid finite Nx2 trajectory')
    return points


def _extent(value):
    extent=np.asarray(value,dtype=float)
    if extent.shape!=(2,) or not np.isfinite(extent).all() or min(extent)<=0.:
        raise ValueError('Invalid physical half extents')
    return extent


def _axes(yaw):
    return np.array([math.sin(yaw),math.cos(yaw)]),np.array([math.cos(yaw),-math.sin(yaw)])


def _corners(center,yaw,extent):
    forward,right=_axes(yaw)
    return np.array([center+a*extent[0]*forward+b*extent[1]*right
                     for a,b in ((-1,-1),(-1,1),(1,1),(1,-1))])


def _hull(points):
    points=sorted(set(tuple(float(x) for x in p) for p in points))
    if len(points)<3:
        raise ValueError('Degenerate footprint hull')
    def cross(a,b,c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    low=[]
    for p in points:
        while len(low)>=2 and cross(low[-2],low[-1],p)<=0.:low.pop()
        low.append(p)
    high=[]
    for p in reversed(points):
        while len(high)>=2 and cross(high[-2],high[-1],p)<=0.:high.pop()
        high.append(p)
    return np.asarray(low[:-1]+high[:-1],dtype=float)


def _outside_distance(point,hull):
    starts=hull;delta=np.roll(hull,-1,axis=0)-hull
    rel=point-starts
    cross=delta[:,0]*rel[:,1]-delta[:,1]*rel[:,0]
    if np.min(cross)>=-1e-10:
        return 0.
    u=np.clip(np.sum(rel*delta,axis=1)/np.maximum(np.sum(delta*delta,axis=1),1e-15),0.,1.)
    return float(np.min(np.linalg.norm(point-starts-u[:,None]*delta,axis=1)))


def _at(values,knots,t):
    return np.array([np.interp(t,knots,v) for v in values.T])


def _headings(nodes):
    delta=np.diff(nodes,axis=0);angles=[0.]
    for d in delta:
        angles.append(math.atan2(float(d[0]),float(d[1])) if np.linalg.norm(d)>1e-6 else angles[-1])
    return np.unwrap(angles)


def _progress(nodes,geometry,arc):
    delta=np.diff(geometry,axis=0);lengths=np.diff(arc)
    relative=nodes[:,None,:]-geometry[:-1]
    u=np.clip(np.sum(relative*delta,axis=-1)/lengths**2,0.,1.)
    errors=np.linalg.norm(relative-u[:,:,None]*delta,axis=-1)
    nearest=np.argmin(errors,axis=1)
    if np.max(errors[np.arange(len(nodes)),nearest])>.002:
        raise ValueError('Previous execution is not supported by its geometry')
    progress=arc[nearest]+u[np.arange(len(nodes)),nearest]*lengths[nearest]
    if np.any(np.diff(progress)<-.002):
        raise ValueError('Previous execution reverses')
    return progress


def _tube(previous,dt,extent):
    paths=[_points(previous['xy'],10)]
    bounds=previous['execution_bounds']
    if not isinstance(bounds,(list,tuple)) or len(bounds)!=2:
        raise ValueError('Both previous execution bounds are required')
    paths.extend(_points(p,10) for p in bounds)
    geometry=_points(np.vstack(([0.,0.],_points(previous['geometry']))))
    keep=np.r_[True,np.linalg.norm(np.diff(geometry,axis=0),axis=1)>1e-8]
    geometry=geometry[keep]
    if len(geometry)<2:
        raise ValueError('Degenerate previous geometry')
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(geometry,axis=0),axis=1))]
    knots=np.arange(11)*.2
    nodes=[np.vstack(([0.,0.],p)) for p in paths]
    yaws=[_headings(p) for p in nodes]
    progress=[_progress(p,geometry,arc) for p in nodes]
    positions=[_at(p,knots,dt) for p in nodes]
    angles=[float(np.interp(dt,knots,a)) for a in yaws]
    stations=[float(np.interp(dt,knots,p)) for p in progress]
    low,high=min(stations),max(stations)
    positions.extend(geometry[(arc>=low-1e-10)&(arc<=high+1e-10)])
    positions.extend((_at(geometry,arc,low),_at(geometry,arc,high)))
    segment_yaws=_headings(geometry)[1:]
    used=(arc[:-1]<=high+1e-10)&(arc[1:]>=low-1e-10)
    if np.any(used):angles.extend(segment_yaws[used].tolist())
    # Also cover headings between the declared yaw values. This is a measured
    # residual against a footprint tube, not distance to a single centreline.
    lower,upper=min(angles),max(angles)
    angles=np.linspace(lower,upper,max(2,int(math.ceil((upper-lower)/math.radians(1.)))+1))
    vertices=np.vstack([_corners(np.asarray(p),float(angle),extent) for p in positions for angle in angles])
    return _hull(vertices)


class TrackingEnvelope:
    def __init__(self,physical_extent):
        self.physical_extent=_extent(physical_extent).copy()
        self.samples=deque()
        self.last_now=None
        self.last_update=dict(updated=False,reason='bootstrap')
        self._observed=set()

    def _prune(self,now):
        while self.samples and self.samples[0]['now']<now-WINDOW_S-1e-9:
            self.samples.popleft()
        self._observed={(s['previous_now'],s['now']) for s in self.samples}

    def observe(self,previous,current_pose,now):
        """Measure four real corners outside the previous nominal/bound hull.

        Rejected, future, duplicate and unavailable observations do not invent
        an error sample. Their explicit reason remains in certificate output.
        """
        try:
            now=_finite(now,'current decision time')
            if self.last_now is not None and now<self.last_now-1e-9:
                raise ValueError('Current decision clock went backwards')
            actual=_pose(current_pose)
            self.last_now=now
            self._prune(now)
            if previous is None:
                self.last_update=dict(updated=False,reason='no_previous_progressive_control',now=now)
                return dict(self.last_update)
            before=_finite(previous['now'],'previous decision time')
            elapsed=now-before
            if not 0.<elapsed<=MAX_OBSERVATION_DT+1e-9:
                raise ValueError('Previous control is future, repeated, or older than one held-control interval')
            if (before,now) in self._observed:
                self.last_update=dict(updated=False,reason='duplicate_observation',now=now,previous_now=before)
                return dict(self.last_update)
            old_pose=_pose(previous['pose'])
            observed_extent=_extent(previous['physical_extent'])
            if not np.allclose(observed_extent,self.physical_extent,rtol=0.,atol=1e-6):
                raise ValueError('Previous physical footprint differs')
            if 'dt' in previous and abs(_finite(previous['dt'],'trajectory dt')-.2)>1e-6:
                raise ValueError('Previous trajectory clock differs from the ten-knot contract')
            source=previous.get('source','executed_progressive_selected_or_handoff')
            if source in ('L0','planner','NAV_PP_V1','original_planner'):
                raise ValueError('Nominal navigation does not execute this geometric path')
            hull=_tube(previous,elapsed,self.physical_extent)
            theta=math.radians(old_pose['yaw'])
            basis=np.array([[-math.sin(theta),math.cos(theta)],[math.cos(theta),math.sin(theta)]])
            center=(np.array([actual['x'],actual['y']])-np.array([old_pose['x'],old_pose['y']])).dot(basis)
            yaw=math.radians((actual['yaw']-old_pose['yaw']+180.)%360.-180.)
            corners=_corners(center,yaw,self.physical_extent)
            outside=[_outside_distance(p,hull) for p in corners]
            sample=dict(source=str(source),previous_now=before,now=now,dt=elapsed,
                outside_m=max(outside),corner_outside_m=outside,
                previous_pose=old_pose,current_pose=actual,
                actual_corners_local=corners.tolist(),predicted_tube_hull_local=hull.tolist(),
                physical_extent=self.physical_extent.tolist())
            for key in ('step','frame','contract'):
                if key in previous:sample['previous_'+key]=previous[key]
            self.samples.append(sample)
            self._observed.add((before,now))
            self.last_update=dict(updated=True,reason='measured_previous_execution_tube',now=now,previous_now=before,outside_m=sample['outside_m'])
            return dict(self.last_update)
        except (AttributeError,KeyError,TypeError,ValueError,IndexError) as error:
            self.last_update=dict(updated=False,reason='invalid_tracking_observation',detail=str(error))
            return dict(self.last_update)

    def certificate(self,now):
        now=_finite(now,'certificate decision time')
        if self.last_now is not None and now<self.last_now-1e-9:
            raise ValueError('Certificate requested before its observed decision time')
        self.last_now=now
        self._prune(now)
        maximum=max((sample['outside_m'] for sample in self.samples),default=0.)
        bound=max(BOOTSTRAP_BOUND_M,maximum+NUMERIC_ALLOWANCE_M)
        return dict(ok=True,contract='measured_progressive_tracking_v1',now=now,
            window_s=WINDOW_S,bootstrap_bound_m=BOOTSTRAP_BOUND_M,
            bootstrap_calibration=copy.deepcopy(BOOTSTRAP_CALIBRATION),numeric_allowance_m=NUMERIC_ALLOWANCE_M,
            bound_m=bound,observed_max_m=maximum,bootstrap_only=not self.samples,
            physical_extent=self.physical_extent.tolist(),effective_extent=(self.physical_extent+bound).tolist(),
            samples=copy.deepcopy(list(self.samples)),last_update=dict(self.last_update),
            method='maximum_measured_actual_corner_distance_outside_previous_execution_footprint_hull')
