"""Generate smooth route joins when the existing family has no physical candidate."""
import math
from pathlib import Path
import shutil
import numpy as np
from scipy.interpolate import make_interp_spline


def geometry(reference, offset, join, curvature):
    points=np.vstack(([0.,0.],np.asarray(reference,dtype=float)))
    keep=np.r_[True,np.linalg.norm(np.diff(points,axis=0),axis=1)>1e-7]
    points=points[keep]
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    if len(points)<3 or not np.isfinite(points).all() or arc[-1]<join:
        return None
    anchors=np.unique(np.r_[0.,join,np.arange(join+4.,arc[-1],4.),arc[-1]])
    # A tail shorter than the ordinary0.2m spatial resolution is not an independent anchor.
    if len(anchors)>2 and anchors[-1]-anchors[-2]<.2:anchors=np.delete(anchors,-2)
    center=np.column_stack([np.interp(anchors,arc,p) for p in points.T])
    tangent=np.gradient(points,arc,axis=0)
    tangent/=np.maximum(np.linalg.norm(tangent,axis=1)[:,None],1e-9)
    direction=np.column_stack([np.interp(anchors,arc,p) for p in tangent.T])
    direction/=np.maximum(np.linalg.norm(direction,axis=1)[:,None],1e-9)
    normal=np.column_stack((direction[:,1],-direction[:,0]))
    t=np.minimum(anchors/join,1.)
    targets=center+offset*(10*t**3-15*t**4+6*t**5)[:,None]*normal
    targets[0]=0.
    end_second=np.gradient(tangent,arc,axis=0)[-1]
    spline=make_interp_spline(anchors,targets,k=5,
        bc_type=([(1,[0.,1.]),(2,[curvature,0.])],
                 [(1,direction[-1]),(2,end_second)]))
    from .endpoint_sampling import stations as sampling_stations
    from .curve_sampling import sample_curve
    shape=sample_curve(spline,float(arc[-1]))
    if shape is None:return None
    if not np.isfinite(shape).all():
        return None
    return shape[1:]


def fallback(lattice,manager,module,reference,offsets,cap,transitions):
    cap=float(cap)
    road,_=lattice._own_limits(manager)
    cap=min(cap,float(manager._decision_max_speed),road if road is not None else cap)
    if cap<=0.:
        return
    speed=max(0.,float(manager._current_ego_speed))
    curvature=lattice._current_curvature(manager)
    limit=float(getattr(manager,'progressive_max_lateral_acceleration',
                        lattice.L2_MOVING_LATERAL_LIMIT_MPS2))
    seen=set()
    for offset in offsets:
        for join in transitions:
            shape=geometry(reference,float(offset),float(join),curvature)
            if shape is None:
                continue
            source=lattice._points(np.vstack(([0.,0.],shape)))
            delta=np.diff(source,axis=0)
            heading=np.unwrap(np.r_[0.,np.arctan2(delta[:,0],delta[:,1])])
            kmax=float(np.max(np.abs(np.diff(heading))/np.maximum(np.linalg.norm(delta,axis=1),1e-5)))
            targets={min(cap,x) for x in (.3,.6,.25*cap,.5*cap,.75*cap,cap,speed) if x>0.}
            if kmax>1e-8:
                boundary=min(cap,math.sqrt(limit/kmax)-8.*float(manager.planner_dt))
                if boundary>0.:targets.add(boundary)
            for target in sorted(targets):
                candidate=lattice.make_candidate(manager,module,shape,target,moving_lateral_limit=limit)
                if candidate is None or not candidate.moving:
                    continue
                key=(candidate.path.points.tobytes(),candidate.waypoints.tobytes(),candidate.command_speed)
                if key in seen:continue
                seen.add(key)
                candidate.path.name='field_C2_join_{:.0f}_offset_{:+.3f}'.format(join,offset)
                candidate.path.requested_offset_m=float(offset)
                candidate.path.transition_m=float(join)
                candidate.kinematic_proof.update(
                    geometry_family='quintic_bspline_with_measured_initial_tangent_and_curvature',
                    original_family_empty=True,initial_curvature_inv_m=curvature)
                yield float(offset),candidate


def stage(folder):
    package=Path(folder)/'l2_field'
    path=package/'lattice.py'
    source=path.read_text()
    if '_original_generate_c2' in source:
        raise ValueError('Continuous curve already staged')
    source+="""

_original_generate_c2 = generate

def generate(manager,module,reference,offsets,speed_cap,transitions=(6.,9.,12.,16.)):
    offsets,transitions=tuple(offsets),tuple(transitions)
    produced=False
    for pair in _original_generate_c2(manager,module,reference,offsets,speed_cap,transitions):
        produced=True
        yield pair
    if not produced:
        import sys
        from .curve_fallback import fallback
        for pair in fallback(sys.modules[__name__],manager,module,reference,offsets,speed_cap,transitions):
            yield pair
"""
    compile(source,str(path),'exec')
    shutil.copyfile(str(Path(__file__)),str(package/'curve_fallback.py'))
    path.write_text(source)
