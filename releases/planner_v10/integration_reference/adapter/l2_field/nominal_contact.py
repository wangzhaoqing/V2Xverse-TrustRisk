"""One full-body OBB pass on nominal commanded motion, every native tick."""
import numpy as np

CONTRACT='nominal_observed_obb_actual_prefix_50ms_v1'


def check(field,candidate,dt,extent):
    path=np.vstack(([0.,0.],candidate.waypoints))
    knots=np.arange(len(path))*dt
    times=np.linspace(0.,knots[-1],int(round(knots[-1]/.05))+1)
    points=np.column_stack([np.interp(times,knots,path[:,i]) for i in (0,1)])
    delta=np.diff(path,axis=0)
    angle=np.arctan2(delta[:,0],delta[:,1])
    for i in range(len(angle)):
        if np.linalg.norm(delta[i])<.02:angle[i]=angle[i-1] if i else 0.
    heading=np.interp(times,knots,np.unwrap(np.r_[0.,angle]))
    direct=getattr(candidate,'_round_nominal_poses',None)
    if direct is not None:
        points=np.vstack(([0.,0.],direct[:,:2]))
        heading=np.r_[0.,direct[:,2]]
        times=np.arange(len(points))*.05
    prefix=getattr(candidate,'_round_actual_prefix',None)
    yaws=getattr(candidate,'_round_prefix_body_yaws',None)
    if prefix is not None:
        points[1:len(prefix)+1]=prefix
        heading[1:len(prefix)+1]=yaws
    risk=field.query(points[:,0],points[:,1],times,heading,*extent)
    hit=np.flatnonzero(risk>=1.)
    return dict(ok=not len(hit),contract=CONTRACT,samples=len(times),step_seconds=.05,
        first_collision_time_s=float(times[hit[0]]) if len(hit) else None,
        maximum_risk=float(np.max(risk)),
        scope='nominal observed forecasts and actual first hold; no extreme-response envelope or recursive certificate')
