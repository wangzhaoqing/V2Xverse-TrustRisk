"""Batch the existing soft risk scores; hard contact remains separate."""
import numpy as np

from .ranking_field_batch import RankingQuery


def scores(field,candidates,dt,extent):
    if not candidates:
        return np.empty((0,2))
    if not field.tracks:
        return np.zeros((len(candidates),2))
    times = np.linspace(0.,dt*len(candidates[0].waypoints),
        int(np.ceil(dt*len(candidates[0].waypoints)/.1))+1)
    knots = np.arange(len(candidates[0].waypoints)+1)*dt
    paths,angles = [],[]
    for candidate in candidates:
        item,heading = [],[]
        for path in [candidate.waypoints]+list(candidate.execution_bounds):
            nodes = np.vstack(([0.,0.],path))
            p = np.column_stack([np.interp(times,knots,v) for v in nodes.T])
            item.append(p)
            delta = np.diff(p,axis=0,prepend=p[:1])
            angle = np.arctan2(delta[:,0],delta[:,1])
            for j in np.flatnonzero(np.linalg.norm(delta,axis=1)<1e-6):
                angle[j] = angle[j-1] if j else 0.
            heading.append(angle)
        paths.append(item)
        angles.append(heading)
    paths,angles = np.asarray(paths),np.asarray(angles)
    center = .5*(paths[:,1]+paths[:,2])
    heading = angles[:,0]
    forward = np.stack((np.sin(heading),np.cos(heading)),axis=-1)
    right = np.stack((np.cos(heading),-np.sin(heading)),axis=-1)
    cosine,sine = np.abs(np.cos(angles-heading[:,None,:])),np.abs(np.sin(angles-heading[:,None,:]))
    displacement = paths-center[:,None,:,:]
    length = (np.abs((displacement*forward[:,None,:,:]).sum(axis=3))
        +extent[0]*cosine+extent[1]*sine).max(axis=1)[:,None,:]
    width = (np.abs((displacement*right[:,None,:,:]).sum(axis=3))
        +extent[1]*cosine+extent[0]*sine).max(axis=1)[:,None,:]
    query = RankingQuery(field)
    query._prepare(times)
    dx,dy = center[:,None,:,0]-query.xx[None,:,:],center[:,None,:,1]-query.yy[None,:,:]
    heading = heading[:,None,:]
    cosine,sine = np.abs(np.cos(heading-query.yaw[None,:,:])),np.abs(np.sin(heading-query.yaw[None,:,:]))
    sh,ch = np.sin(heading),np.cos(heading)
    gap = np.maximum.reduce((
        np.abs(dx*query.sy[None,:,:]+dy*query.cy[None,:,:])-query.length[None,:,:]-length*cosine-width*sine,
        np.abs(dx*query.cy[None,:,:]-dy*query.sy[None,:,:])-query.width[None,:,:]-width*cosine-length*sine,
        np.abs(dx*sh+dy*ch)-length-query.length[None,:,:]*cosine-query.width[None,:,:]*sine,
        np.abs(dx*ch-dy*sh)-width-query.width[None,:,:]*cosine-query.length[None,:,:]*sine))
    ceiling = query.ceiling[None,:,:]
    tail = ceiling*query.weight[None,:,:]*np.exp(-.5*(np.maximum(0.,gap)/query.sigma[None,:,:])**2)
    risk = np.max(np.where(gap<=0.,ceiling,tail),axis=1)
    return np.column_stack((np.trapz(risk,times,axis=1)/times[-1],risk.max(axis=1)))
