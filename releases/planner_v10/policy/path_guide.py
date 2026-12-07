"""Persistent body-feasible navigation guide, refreshed from observations.

A cached guide never authorizes execution. The original dynamic contact and
public-road tests still apply to each selected actual control prefix.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F
from .spatial_search import search


class Guide:
    def __init__(self,p):
        self.p=p;actor=p.session.manager._current_ego_actor;pose=actor.get_transform()
        yaw=math.radians(pose.rotation.yaw);position=p.road.position.cpu().numpy();basis=p.road.basis.cpu().numpy()
        now=float(p.session.manager._current_timestamp);cache=getattr(p.session,'_se2_path_cache',None);path=None;reason='new_search'
        goal_mode = 'published_destination' if p.destination is not None else 'route_horizon'
        if cache is not None and cache.get('goal_mode') == goal_mode:
            local=(cache['world']-position)@basis
            idx=int(np.argmin(np.sum(local*local,axis=1)))
            candidate=np.c_[local[idx:],cache['heading'][idx:]-yaw]
            if len(candidate)>3 and now-cache['at']<2.:
                length=float(np.linalg.norm(np.diff(candidate[:,:2],axis=0),axis=1).sum())
                value=p.tensor(candidate);risk=p.static_preview.field.query(value,torch.zeros(len(value),device=p.device))
                world=value[:,:2]@p.road.basis.T+p.road.position
                q=(2.*(world-p.road.origin)/96.-1.).reshape(1,-1,1,2)
                covered=F.grid_sample(p.road.grid,q,align_corners=True).reshape(-1)
                if length>10. and bool((risk<1.-1e-6).all()):
                    path=candidate;reason='same_public_world_path_current_observed_body_valid'
        if path is None:
            answer=search(p)
            self.receipt={k:v for k,v in answer.items() if k not in ('path','nearest_path','road_grid','road_origin','world_position','world_basis')}
            if answer['found']:
                path=np.asarray(answer['path']);p.session._se2_path_cache=dict(world=path[:,:2]@basis.T+position,heading=path[:,2]+yaw,at=now,goal_mode=goal_mode)
            else:p.session._se2_path_cache=None
        else:self.receipt=dict(found=True,searched_nodes=0,elapsed_ms=0.)
        self.path=path
        if path is not None:
            ref=np.vstack(([0.,0.],path[:,:2]));ref=ref[np.r_[True,np.linalg.norm(np.diff(ref,axis=0),axis=1)>1e-5]]
            # A spatial search may finish at its start inside the goal tolerance.
            # Keep the actual navigation target as a point, not an empty segment.
            self.reference=(p.tensor([p.destination]) if len(ref)<2 and p.destination is not None
                            else p.tensor(ref) if len(ref)>1 else p.reference)
        else:self.reference=p.reference
        self.receipt.update(cache=reason,goal_source=goal_mode,road_window_m=96.,navigation_source='public_road_and_observed_slow_bodies',execution_scope='guide only; original dynamic forecast/actual command admission',path_local=path.tolist() if path is not None else None)

    def programmes(self):
        p=self.p
        if self.path is None:return p.tensor(np.empty((0,15,2)))
        ref=self.path[:,:2]
        if len(ref)<2 and p.destination is not None:
            ref=np.vstack((ref,p.destination))
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(ref,axis=0),axis=1))]
        keep=np.r_[True,np.diff(arc)>1e-5];ref,arc=ref[keep],arc[keep]
        s=np.arange(0.,arc[-1]+.01,.25);lookup=p.tensor(np.c_[np.interp(s,arc,ref[:,0]),np.interp(s,arc,ref[:,1])])
        # Same feasible guide at multiple speeds; MPPI optimizes around it.
        speeds=p.tensor([min(p.cap,v) for v in (1.,2.,4.,8.)]);state=p.initial.repeat(len(speeds),1)
        cursor=torch.zeros(len(speeds),device=p.device,dtype=torch.long);indices=torch.arange(len(lookup),device=p.device);actions=[]
        for _ in range(15):
            distance=(lookup[None]-state[:,None,:2]).square().sum(-1)
            distance=torch.where(indices[None]<cursor[:,None],torch.full_like(distance,float('inf')),distance)
            cursor=distance.argmin(-1);aim_index=torch.clamp(cursor+(torch.clamp(.6*state[:,3],min=1.5)/.25).long(),max=len(lookup)-1)
            aim=lookup[aim_index]-state[:,:2];right=aim[:,0]*torch.cos(state[:,2])-aim[:,1]*torch.sin(state[:,2])
            curvature=2.*right/torch.clamp(aim.square().sum(-1),min=.25)
            steering=torch.clamp(torch.atan(p.wheelbase*curvature)/(p.maximum*p.steering_scale(state[:,3])),-1.,1.)
            target=torch.minimum(speeds,torch.sqrt(4./torch.clamp(curvature.abs(),min=1e-5)))
            action=torch.stack((steering,torch.clamp((target-state[:,3])/1.6,-.375,.75)),-1)
            actions.append(action);state=p.dynamics(state,action)
        return torch.stack(actions,1)
