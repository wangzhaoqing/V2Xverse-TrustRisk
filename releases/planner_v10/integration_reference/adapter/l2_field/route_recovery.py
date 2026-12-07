"""Short smooth joins and a spatial route-recovery preference.

The old two-second objective can postpone a return to the route indefinitely
at crawling speed. This cost uses a fixed spatial support and remains soft.
Every selected path still traverses the original physical safety certificates.
"""
from pathlib import Path
import shutil
import numpy as np


def route_reference(reference):
    line=np.asarray(reference,dtype=float)
    if line.ndim!=2 or line.shape[1]!=2 or len(line)<2 or not np.isfinite(line).all():
        raise ValueError('Finite public route required')
    tangent=line[1]-line[0]
    norm=float(np.linalg.norm(tangent))
    if norm<=1e-8:raise ValueError('Public route has no initial tangent')
    line=np.vstack((line[0]-3.*tangent/norm,line))
    delta=np.diff(line,axis=0)
    norm2=np.einsum('ij,ij->i',delta,delta)
    keep=norm2>1e-8
    return line[:-1][keep],delta[keep],norm2[keep]


def spatial_cost(reference, geometry):
    starts,delta,norm2=route_reference(reference)
    path=np.vstack(([0.,0.],np.asarray(geometry,dtype=float)))
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    support=min(6.,float(arc[-1]))
    stations=np.linspace(0.,support,25)
    points=np.column_stack([np.interp(stations,arc,p) for p in path.T])
    rel=points[:,None,:]-starts
    fraction=np.clip(np.einsum('ijk,jk->ij',rel,delta)/norm2,0.,1.)
    residual=rel-fraction[:,:,None]*delta
    d2=np.einsum('ijk,ijk->ij',residual,residual).min(axis=1)
    drift=max(0.,float(np.sqrt(d2[1:].max())-np.sqrt(d2[0])))
    return dict(cost=5.*float(np.mean(d2[1:]))+8.*drift**2,
                support_m=support,mean_squared_distance_m2=float(np.mean(d2[1:])),
                maximum_added_deviation_m=drift,contract='fixed_spatial_route_recovery_preference_v1',
                hard_veto=False)


def needs_short_join(reference):
    starts,delta,norm2=route_reference(reference)
    tangent=delta[0]/np.sqrt(norm2[0])
    lateral=abs(float(starts[0,0]*tangent[1]-starts[0,1]*tangent[0]))
    angle=abs(float(np.degrees(np.arctan2(tangent[0],tangent[1]))))
    route=np.asarray(reference,dtype=float)
    steps=np.diff(route,axis=0)
    lengths=np.linalg.norm(steps,axis=1)
    stations=np.r_[0.,np.cumsum(lengths)]
    forward=steps[(stations[:-1]<=8.)&(lengths>1e-8)]
    headings=np.unwrap(np.arctan2(forward[:,0],forward[:,1]))
    bend=float(np.degrees(np.max(np.abs(headings-headings[0])))) if len(headings) else 0.
    return lateral>.20 or angle>8. or bend>8.


def replace(text,old,new):
    if text.count(old)!=1:raise ValueError('Unrecognized route recovery anchor '+old)
    return text.replace(old,new)


def stage(folder):
    package=Path(folder)/'l2_field'
    target=package/'risk_planner.py'
    source=target.read_text()
    source=replace(source,"            rows=[];ranked=[]", "            from .route_recovery import spatial_cost\n            rows=[];ranked=[]")
    source=replace(source,"                cost=(-1.5*progress+.12*mean+.05*peak+.12*shift**2",
        """                recovery = spatial_cost(reference, candidate.path.points)
                continuation = dict(continuation, spatial_route_recovery=recovery)
                # Spatial continuation is not diluted by the current target speed.
                cost=(recovery['cost']-1.5*progress+.12*mean+.05*peak+.12*shift**2""")
    compile(source,str(target),'exec')
    target.write_text(source)
    target=package/'lattice.py'
    source=target.read_text()
    source+='''

_generate_before_spatial_recovery = generate
def generate(manager,module,reference,offsets,speed_cap,transitions=(6.,9.,12.,16.)):
    from .route_recovery import needs_short_join
    from .curve_fallback import fallback
    import sys
    offsets,transitions=tuple(offsets),tuple(transitions)
    seen=set()
    for shift,candidate in _generate_before_spatial_recovery(manager,module,reference,offsets,speed_cap,transitions):
        key=(candidate.path.points.tobytes(),candidate.waypoints.tobytes(),candidate.command_speed)
        seen.add(key)
        yield shift,candidate
    if needs_short_join(reference):
        for shift,candidate in fallback(sys.modules[__name__],manager,module,reference,(0.,),speed_cap,(2.,3.,4.)):
            key=(candidate.path.points.tobytes(),candidate.waypoints.tobytes(),candidate.command_speed)
            if key in seen:continue
            seen.add(key)
            candidate.kinematic_proof['original_family_empty']=False
            candidate.kinematic_proof['supplemental_short_route_join']=True
            yield shift,candidate
'''
    compile(source,str(target),'exec')
    target.write_text(source)
    shutil.copyfile(str(Path(__file__)),str(package/'route_recovery.py'))
