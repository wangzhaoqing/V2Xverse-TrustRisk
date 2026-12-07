"""Route-curvature braking envelope and observed VRU approach, no actor truth."""
import math
import numpy as np

def speed_context(session, reference, cap):
    points=np.asarray(reference,dtype=float)
    ds=np.linalg.norm(np.diff(points,axis=0),axis=1)
    keep=np.r_[True,ds>.05];points=points[keep]
    receipt=dict(source='public_route_and_delivered_predictions', vru_review=False)
    if len(points)<3:return cap,receipt
    ds=np.linalg.norm(np.diff(points,axis=0),axis=1);arc=np.r_[0.,np.cumsum(ds)]
    grid=np.arange(0.,arc[-1],1.)
    sampled=np.c_[np.interp(grid,arc,points[:,0]),np.interp(grid,arc,points[:,1])]
    if len(sampled)>=5:
        chord=sampled[2:]-sampled[:-2]
        yaw=np.unwrap(np.arctan2(chord[:,0],chord[:,1]))
        curvature=np.abs(np.diff(yaw))
        lateral_speed=np.sqrt(1.8/np.maximum(curvature,1e-4))
        envelope=np.sqrt(lateral_speed**2+2.*2.5*np.maximum(grid[2:-1]-3.,0.))
    else:envelope=np.asarray([cap])
    target=min(float(cap),float(envelope.min()))
    now=float(session.manager._current_timestamp)
    old=getattr(session,'_curvature_speed_memory',None)
    if old is not None and 0.<=now-old[0]<.5:target=min(target,old[1]+1.2*(now-old[0]))
    session._curvature_speed_memory=(now,target)
    receipt.update(curvature_speed_cap=target, vru=[])
    segments=np.diff(points,axis=0);l2=np.sum(segments**2,axis=1)
    for pred in session.manager._physical_predictions or []:
        if getattr(pred,'label',None)!=1 or float(getattr(pred,'age',0.))>.6:continue
        xy=np.asarray(pred.positions,dtype=float)
        if xy.ndim==3:xy=xy[int(getattr(pred,'selected_mode',0))]
        if len(xy)<1:continue
        q=xy[0];frac=np.clip(np.sum((q-points[:-1])*segments,axis=1)/l2,0.,1.)
        err=q-(points[:-1]+frac[:,None]*segments);idx=int(np.argmin(np.sum(err**2,axis=1)))
        lateral=float(np.linalg.norm(err[idx]));ahead=float(arc[idx]+frac[idx]*ds[idx])
        if q[1]<-2.5 or not 0.<ahead<20. or lateral>4.5:continue
        # Nearby stationary pedestrians merit a passable low-speed approach,
        # not a fabricated hard crossing trajectory. Occupied lane stays stop.
        gap=max(0.,ahead-float(session._effective_extent[0])-1.)
        stop_speed=max(0.,math.sqrt(2.*3.*gap)-.6)
        local=min(cap, max(2.0 if lateral>1.6 else 0.,stop_speed))
        if lateral>2.:local=min(local,3.)
        target=min(target,local)
        receipt['vru_review']=True
        receipt['vru'].append(dict(track_id=str(pred.track_id),ahead_m=ahead,lateral_m=lateral,speed_cap=local))
    receipt['speed_cap']=target
    return target,receipt
