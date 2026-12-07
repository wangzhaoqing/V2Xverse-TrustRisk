"""Classical nonlinear direct-shooting MPC using CasADi/IPOPT.

Only the optimizer changes: vehicle, observed field, common route objective,
native geometric tracking and final hard road/contact admission remain.
CasADi is vendored in the project without replacing its inference packages.
"""
import sys
import time
from pathlib import Path

import numpy as np


def library():
    try:import casadi
    except ImportError:
        root=next(p for p in Path(__file__).resolve().parents if (p/'simulation').is_dir())
        sys.path.insert(0,str(root/'vendor/planner_runtime'))
        import casadi
    return casadi


def build(problem):
    cs=library()
    from .mppi_native import HORIZON
    from .execution_control import DEFAULT_LIMITS,NATIVE_COMMAND_POSTPROCESS
    begin=time.perf_counter()
    def array(tensor):return tensor.detach().cpu().numpy().astype(float)
    initial=array(problem.initial)
    reference=array(problem.reference)
    segments=np.diff(reference,axis=0)
    lengths=np.maximum(1e-6,np.linalg.norm(segments,axis=1))
    arc=np.r_[0.,np.cumsum(lengths)]
    roi=array(problem.roi)
    x0,y0=array(problem.road.position)
    basis=array(problem.road.basis)
    origin=array(problem.road.origin)
    grid=array(problem.road.grid)[0,0]
    axes=[origin[i]+np.arange(129)*.5 for i in (0,1)]
    road=cs.interpolant('public_road','linear',axes,grid.ravel(order='C'))
    clearance=cs.interpolant('public_clearance','linear',axes,array(problem.road.clearance)[0,0].ravel(order='C'))
    steering=np.asarray(problem.session.manager._progressive_execution_physics[2])
    scale=cs.interpolant('own_steering','linear',[steering[:,0]],steering[:,1]) if len(steering)>1 else None
    track_count=problem.field.tracks
    if track_count:
        centers=array(problem.field.xy)
        sizes=array(problem.field.size)
        sigmas=array(problem.field.sigma)
        yaws=array(problem.field.yaw)
        weights=array(problem.field.weight)
        ceilings=array(problem.field.ceiling)
    U=cs.MX.sym('control',2,HORIZON)
    state=cs.DM(initial)
    states=[]
    channels=[]
    for step in range(HORIZON):
        request=cs.fmin(problem.cap,cs.fmax(0.,state[3]+.2*8.*U[1,step]))
        error=request-state[3]
        throttle=cs.fmin(DEFAULT_LIMITS['max_throttle'],cs.fmax(0.,error/(8.*.2)))
        deceleration=cs.fmin(DEFAULT_LIMITS['maximum_deceleration_mps2'],cs.fmax(0.,-error/.2))
        brake=deceleration/DEFAULT_LIMITS['brake_deceleration_nominal_mps2']
        throttle=cs.if_else(request<.1,0.,throttle)
        brake=cs.if_else(request<.1,1.,brake)
        brake=cs.if_else(brake<NATIVE_COMMAND_POSTPROCESS['brake_deadband'],0.,brake)
        throttle=cs.if_else(brake>NATIVE_COMMAND_POSTPROCESS['throttle_cutoff'],0.,throttle)
        requested_steer=U[0,step]
        longitudinal=throttle-brake
        for tick in range(4):
            steer=state[5] if tick==0 else requested_steer
            actual_long=state[6] if tick==0 else longitudinal
            steering_scale=scale(cs.fmin(problem.curve_max,cs.fmax(problem.curve_min,state[3]*3.6))) if scale is not None else 1.
            desired=cs.tan(steer*problem.maximum*steering_scale)/problem.wheelbase
            curvature=state[4]+.25*(desired-state[4])
            acceleration=4.*cs.fmax(actual_long,0.)-8.*cs.fmax(-actual_long,0.)
            speed=cs.fmin(8.,cs.fmax(0.,state[3]+.05*acceleration))
            average=.5*(state[3]+speed)
            heading=state[2]+.05*average*curvature
            middle=.5*(state[2]+heading)
            state=cs.vertcat(state[0]+.05*average*cs.sin(middle),
                state[1]+.05*average*cs.cos(middle),heading,speed,curvature,
                requested_steer,longitudinal,state[7]+.05)
        states.append(state)
        channels.append(cs.vertcat(requested_steer,throttle,brake))
    stations=[]
    distances=[]
    risks=[]
    penalty=0.
    boundary_risks=[]
    length,width=problem.field.extent
    for step,state in enumerate(states[:10]):
        dx=state[0]-cs.DM(reference[:-1,0])
        dy=state[1]-cs.DM(reference[:-1,1])
        raw=(dx*cs.DM(segments[:,0])+dy*cs.DM(segments[:,1]))/cs.DM(lengths**2)
        fraction=cs.vertcat(cs.fmin(raw[0],1.),cs.fmin(1.,cs.fmax(0.,raw[1:])))
        error=(dx-fraction*cs.DM(segments[:,0]))**2+(dy-fraction*cs.DM(segments[:,1]))**2
        minimum=cs.mmin(error)
        selected=cs.if_else(error<=minimum+1e-10,1.,0.)
        station=cs.sum1(selected*(cs.DM(arc[:-1])+fraction*cs.DM(lengths)))/cs.sum1(selected)-problem.origin_station
        stations.append(station)
        distances.append(minimum)
        risk=0.
        if track_count:
            t=(step+1)*.2
            knots=np.arange(centers.shape[1])*problem.field.dt
            xy=np.array([[np.interp(t,knots,a[:,i]) for i in range(2)] for a in centers])
            extent=np.array([[np.interp(t,knots,a[:,i]) for i in range(2)] for a in sizes])
            sigma=np.array([np.interp(t,knots,a) for a in sigmas])
            theta=state[2]
            sy,cy=cs.DM(np.sin(yaws)),cs.DM(np.cos(yaws))
            cosine,sine=cs.fabs(cs.cos(theta-cs.DM(yaws))),cs.fabs(cs.sin(theta-cs.DM(yaws)))
            ox,oy=state[0]-cs.DM(xy[:,0]),state[1]-cs.DM(xy[:,1])
            l,w=cs.DM(extent[:,0]),cs.DM(extent[:,1])
            gaps=[cs.fabs(ox*sy+oy*cy)-l-length*cosine-width*sine,
                cs.fabs(ox*cy-oy*sy)-w-width*cosine-length*sine,
                cs.fabs(ox*cs.sin(theta)+oy*cs.cos(theta))-length-l*cosine-w*sine,
                cs.fabs(ox*cs.cos(theta)-oy*cs.sin(theta))-width-w*cosine-l*sine]
            gap=cs.fmax(cs.fmax(gaps[0],gaps[1]),cs.fmax(gaps[2],gaps[3]))
            tail=cs.DM(weights)*cs.exp(-.5*(cs.fmax(0.,gap)/cs.DM(sigma))**2)
            risk=cs.mmax(cs.DM(ceilings)*cs.if_else(gap<=0.,1.,tail))
        risks.append(risk)
        penalty+=cs.fmax(state[3]**2*cs.fabs(state[4])-4.,0.)/10.
        penalty+=.3*cs.fmax(minimum-problem.lateral_limit**2,0.)/10.
        penalty+=20.*sum(cs.fmax(roi[0,i]-state[i],0.)+cs.fmax(state[i]-roi[1,i],0.) for i in (0,1))/10.
        for r,f in [(0.,0.),(-width,-length),(-width,length),(width,-length),(width,length)]:
            local_r=state[0]+r*cs.cos(state[2])+f*cs.sin(state[2])
            local_f=state[1]+f*cs.cos(state[2])-r*cs.sin(state[2])
            world=cs.mtimes(cs.DM(basis),cs.vertcat(local_r,local_f))+cs.DM([x0,y0])
            bounded=cs.vertcat(*[cs.fmin(axes[i][-1],cs.fmax(axes[i][0],world[i])) for i in (0,1)])
            inside=cs.logic_and(cs.logic_and(world[0]>=axes[0][0],world[0]<=axes[0][-1]),
                cs.logic_and(world[1]>=axes[1][0],world[1]<=axes[1][-1]))
            covered=cs.if_else(inside,road(bounded),0.)
            penalty+=4.*(1.-covered)/50.
            boundary_risks.append(cs.exp(-cs.fmax(0.,clearance(bounded)-.25)/.4))
    s=cs.vertcat(*stations)
    risk=cs.vertcat(*risks)
    mean_progress=(cs.sum1(s)-.5*s[-1])*.1
    objective=-(s[-1]+2.*mean_progress)/16.+.6*cs.sum1(risk)/10.+1.2*cs.mmax(risk)
    objective+=.05*cs.sum1(cs.vertcat(*distances))/10./(3.5**2)+penalty+.4*cs.mmax(cs.vertcat(*boundary_risks))
    previous=cs.DM(array(problem.previous_channels))
    for control in channels[:10]:
        change=control-previous
        objective+=(.05*change[0]**2+.03*change[1]**2+.1*change[2]**2)/10.+.02*control[1]/10.
        previous=control
    vector=cs.reshape(U,-1,1)
    solver=cs.nlpsol('vehicle_mpc','ipopt',dict(x=vector,f=objective),
        dict(print_time=False,ipopt=dict(print_level=0,sb='yes',max_iter=20,max_cpu_time=.3,
            tol=1e-3,hessian_approximation='limited-memory')))
    replay=cs.Function('control_model',[vector],[cs.hcat(states),objective])
    return solver,replay,1000.*(time.perf_counter()-begin)


def solve(problem,session):
    from .mppi_native import HORIZON
    begin=time.perf_counter()
    solver,replay,build_ms=build(problem)
    current=float(problem.initial[5].cpu())
    warm=getattr(session,'_nmpc_warm',None)
    warm=np.tile([current,.5],(HORIZON,1)) if warm is None else np.vstack((warm[1:],warm[-1:]))
    starts=[warm,np.tile([np.clip(current-.12,-1.,1.),.5],(HORIZON,1)),np.tile([np.clip(current+.12,-1.,1.),.5],(HORIZON,1))]
    lower=np.tile([-1.,-.375],HORIZON)
    upper=np.tile([1.,.75],HORIZON)
    programs,receipts=[],[]
    parity=None
    if getattr(session,'_diagnostic_model_compare',False):
        import torch
        with torch.no_grad():
            control=problem.tensor(starts[0])
            state=problem.initial
            states=[]
            for action in control:
                state=problem.dynamics(state,action)
                states.append(state)
            states=torch.stack(states)
            expected_cost=float(problem.terminal_cost(states[None,None],control[None,None]).cpu())
            expected_states=states.cpu().numpy().T
        actual_states,actual_cost=replay(starts[0].reshape(-1))
        parity=dict(maximum_state_error=float(np.max(np.abs(np.asarray(actual_states)-expected_states))),
            objective_error=abs(float(actual_cost)-expected_cost),scope='one actual-input whole3s rollout and optimizer cost, not a native result')
        assert parity['maximum_state_error']<2e-4 and parity['objective_error']<2e-3,parity
    for initial in starts:
        result=solver(x0=initial.reshape(-1),lbx=lower,ubx=upper)
        value=np.asarray(result['x']).reshape(HORIZON,2)
        if not np.isfinite(value).all():raise ValueError('Non-finite IPOPT control programme')
        programs.append(value)
        statistics=solver.stats()
        receipts.append(dict(cost=float(result['f']),status=statistics['return_status'],
            converged=bool(statistics['success']),iterations=int(statistics['iter_count'])))
    order=np.argsort([r['cost'] for r in receipts])
    session._nmpc_warm=programs[int(order[0])].copy()
    return problem.tensor(np.asarray([programs[i] for i in order]+starts)),dict(method='CASADI_NONLINEAR_MPC_V2',
        solver='CasADi3.6.5/IPOPT nonlinear direct shooting',path_prefix='casadi_nmpc_bicycle',
        initializations=len(starts),control_steps=HORIZON,control_dimensions=2,solves=receipts,
        symbolic_build_ms=build_ms,solve_and_build_ms=1000.*(time.perf_counter()-begin),
        optimizer_model_comparison=parity,
        scope='classical nonlinear MPC adaptation; same model/field/tracker and hard final selector, not DR-CVaR or contingency MPC reproduction')


solve.device='cpu'
