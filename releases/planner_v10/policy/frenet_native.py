"""Frenet spatial quintic lateral x time quartic speed trajectory lattice.

Uses the original PythonRobotics polynomial primitives. Reference conversion,
vehicle initial conditions, field objective and actual tracking are project
adaptations, not a full reproduction of Werling2010 or its benchmark.
"""
import math
import time
from collections import Counter

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

from .frenet_polynomials import QuinticPolynomial,QuarticPolynomial

DURATIONS = (1.,2.,3.,4.)


class Reference:
    def __init__(self,reference,curvature,speed):
        points = np.asarray(reference,dtype=float)
        points = points[np.r_[True,np.linalg.norm(np.diff(points,axis=0),axis=1)>1e-5]]
        original_arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
        # A differentiable Frenet chart must not interpolate every discrete
        # public-map heading knot as a sub-metre steering transient.
        self.arc = np.r_[np.arange(0.,original_arc[-1],2.),original_arc[-1]]
        if len(self.arc)>2 and self.arc[-1]-self.arc[-2]<.5:self.arc=np.delete(self.arc,-2)
        points = np.column_stack([np.interp(self.arc,original_arc,points[:,i]) for i in range(2)])
        self.spline = CubicSpline(self.arc,points,axis=0,bc_type='natural')
        segment = np.diff(points,axis=0)
        fraction = np.sum(-points[:-1]*segment,axis=1)/np.sum(segment*segment,axis=1)
        fraction[1:]=np.maximum(0.,fraction[1:])
        projected = points[:-1]+np.minimum(fraction,1.)[:,None]*segment
        nearest = int(np.argmin(np.sum(projected*projected,axis=1)))
        station = self.arc[nearest]+min(fraction[nearest],1.)*(self.arc[nearest+1]-self.arc[nearest])
        support = np.arange(max(-2.,station-2.),min(self.arc[-1],station+2.)+.001,.1)
        nearest = float(support[np.argmin(np.sum(self.curve(support)**2,axis=1))])
        projection = minimize_scalar(lambda s:float(self.curve(s)@self.curve(s)),method='bounded',
            bounds=(max(-2.,nearest-.15),min(self.arc[-1],nearest+.15)),options={'xatol':1e-8})
        station = float(projection.x)
        self.s0 = station
        p,dr,ddr,dddr = [self.curve(station,n) for n in range(4)]
        norm = float(np.linalg.norm(dr))
        if norm<.1:raise ValueError('Degenerate public reference tangent')
        tangent = dr/norm
        normal = np.array([tangent[1],-tangent[0]])
        theta = math.atan2(dr[0],dr[1])
        k = float(dr[1]*ddr[0]-dr[0]*ddr[1])/norm**3
        dk = float(dr[1]*dddr[0]-dr[0]*dddr[1])/norm**3-3.*k*float(dr@ddr)/norm**2
        dn = float(dr@ddr)/norm
        self.d0 = float(-p@normal)
        if np.linalg.norm(p+self.d0*normal)>.05 or math.cos(theta)<.25:
            raise ValueError('Reference projection cannot support current heading: station={}, residual={}, heading={}'.format(
                station,float(np.linalg.norm(p+self.d0*normal)),theta))
        A = norm*(1.-k*self.d0)
        if A<.1:raise ValueError('Singular Frenet origin')
        self.d1 = A*math.tan(-theta)
        along = dn*(1.-k*self.d0)-norm*dk*self.d0-2.*norm*k*self.d1
        self.d2 = (curvature*(A*A+self.d1*self.d1)**1.5-A*A*norm*k+self.d1*along)/A
        self.v0 = max(0.,speed)*math.cos(theta)/A
        self.a0 = (-speed*speed*curvature*math.sin(-theta)-along*self.v0*self.v0)/A

    def curve(self,station,derivative=0):
        # Natural cubic extrapolation can curl backwards before the first
        # public waypoint. Endpoint tangent continuation is the Frenet chart
        # support; it does not change the published route or road admission.
        s = np.asarray(station)
        value = self.spline(s,derivative)
        for end,mask in [(0.,s<0.),(self.arc[-1],s>self.arc[-1])]:
            extension = (self.spline(end)+(s-end)[...,None]*self.spline(end,1)
                if derivative==0 else self.spline(end,1)+np.zeros_like(value)
                if derivative==1 else np.zeros_like(value))
            value = np.where(mask[...,None],extension,value)
        return value

    def positions(self,s,polynomial):
        point = self.curve(s)
        derivative = self.curve(s,1)
        tangent = derivative/np.maximum(1e-8,np.linalg.norm(derivative,axis=-1))[...,None]
        normal = np.stack((tangent[...,1],-tangent[...,0]),axis=-1)
        u=np.minimum(s-self.s0,polynomial._frenet_join_m)
        return point+polynomial.calc_point(u)[...,None]*normal

    def speed(self,s,velocity,polynomial):
        # Differentiate the exact same Cartesian conversion, including the
        # non-unit spline parameter and lateral spatial derivative.
        h = 1e-3
        derivative = (self.positions(s+h,polynomial)-self.positions(s-h,polynomial))/(2.*h)
        return np.linalg.norm(derivative,axis=-1)*velocity


def search(session,reference,shifts,cap,visibility_actor=None,field=None):
    from . import fast_round as common
    from .motion_family import geometry_model,candidate as make_candidate
    from .prepared_commands import prepare
    from .command_conditioning import retime
    if field is None:raise ValueError('Frenet requires the same-frame field')
    begin = time.perf_counter()
    initial_curvature = float(common.lattice._current_curvature(session.manager))
    rejected = Counter()
    values = []
    original = getattr(common,'_reference_action_pool',None) or getattr(common,'_cem_brake_pool',None)
    if original is not None:
        fallback = next(original(session,reference,shifts,cap),None)
        if fallback is not None and fallback[1].path.name=='common_measured_steering_brake':values.append(fallback)
    try:route = Reference(reference,initial_curvature,session.manager._current_ego_speed)
    except ValueError as error:
        session.frame['trajectory_optimizer']=dict(method='FRENET_POLYNOMIAL_ST_V2',reference_error=str(error),returned_candidates=len(values))
        for value in values:yield value
        return
    targets = sorted(set(min(float(cap),v) for v in (.6,1.5,3.,5.,float(cap))))
    offsets = sorted(set(float(v) for v in shifts))
    for duration in DURATIONS:
        times = np.arange(.05,max(3.,duration)+.025,.05)
        for terminal_speed in targets:
            longitudinal = QuarticPolynomial(route.s0,route.v0,route.a0,terminal_speed,0.,duration)
            join = float(longitudinal.calc_point(duration))
            station = np.where(times<=duration,longitudinal.calc_point(times),join+terminal_speed*(times-duration))
            velocity = np.where(times<=duration,longitudinal.calc_first_derivative(times),terminal_speed)
            if np.any(velocity<-.001) or station[-1]-route.s0<.25 or station[-1]>route.arc[-1]+1e-6:
                rejected['longitudinal_support']+=len(offsets);continue
            for offset in offsets:
                if join-route.s0<.25:
                    rejected['short_lateral_support']+=1;continue
                lateral = QuinticPolynomial(route.d0,route.d1,route.d2,offset,0.,0.,join-route.s0)
                lateral._frenet_join_m=join-route.s0
                raw = route.positions(station,lateral)
                k = initial_curvature
                s = np.array([.01,.02])
                prefix = np.c_[(1.-np.cos(k*s))/k,np.sin(k*s)/k] if abs(k)>1e-8 else np.c_[s*0.,s]
                distance = np.linalg.norm(raw,axis=1)
                geometry = np.vstack((prefix,raw[distance>.02]))
                model = geometry_model(session.manager,geometry,common.lattice.L2_MOVING_LATERAL_LIMIT_MPS2)
                if model is None:
                    rejected['geometry_kinematics']+=1;continue
                t = np.arange(1,11)*.2
                planned_s=np.where(t<=duration,longitudinal.calc_point(t),join+terminal_speed*(t-duration))
                planned_v=np.where(t<=duration,longitudinal.calc_first_derivative(t),terminal_speed)
                schedule = route.speed(planned_s,planned_v,lateral)
                schedule = np.clip(schedule,0.,min(cap,model['cap']))
                if visibility_actor is not None:
                    allowed,visibility = common.visibility_limit(session,visibility_actor,geometry,cap,field)
                    schedule = np.minimum(schedule,allowed)
                else:visibility=None
                value = make_candidate(session.module,model,float(schedule[0]))
                value._round_prepared,_ = prepare(session,value,None)
                value._round_prepared['future_target_speeds_mps'] = schedule.tolist()
                value = retime(session,value)
                if value is None:
                    rejected['actual_response_kinematics']+=1;continue
                roi = np.asarray(session.frame['roi_bounds'])
                executed = np.vstack([value.waypoints]+list(value.execution_bounds))
                if np.any(executed<roi[0]) or np.any(executed>roi[1]):
                    rejected['roi']+=1;continue
                value.path.name='frenet_d{:+.2f}_T{:.1f}_v{:.2f}'.format(offset,duration,terminal_speed)
                value.path.reason='Frenet_spatial_quintic_x_temporal_quartic'
                value.path.requested_offset_m=offset
                value.path.transition_m=float(station[-1]-route.s0)
                value._round_visibility=visibility
                values.append((offset,value))
    session.frame['trajectory_optimizer']=dict(method='FRENET_POLYNOMIAL_ST_V2',
        lateral='PythonRobotics quintic in Frenet station; current heading and curvature initial conditions',
        longitudinal='PythonRobotics quartic in time; terminal speed and zero terminal acceleration',
        durations_s=list(DURATIONS),terminal_speeds_mps=targets,lateral_targets_m=offsets,
        initial_frenet=dict(s=route.s0,d=route.d0,d_s=route.d1,d_ss=route.d2,speed=route.v0,acceleration=route.a0),
        returned_candidates=len(values),rejected=dict(rejected),proposal_ms=1000.*(time.perf_counter()-begin),
        execution='same native geometric tracker and retained speed programme; original road/contact selector',
        scope='polynomial primitives upstream; CARLA/Frenet/field adaptation, not full original-paper benchmark')
    for value in values:yield value


def configure(cls):
    from . import fast_round
    from .cem_frenet import offsets
    if fast_round.action_pool is not search:fast_round._reference_action_pool=fast_round.action_pool
    fast_round.action_pool=search
    cls.optimizer_offsets=offsets
    cls.proposal_method='FRENET_POLYNOMIAL_ST_V2'
