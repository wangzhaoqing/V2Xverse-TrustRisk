"""Public-map window covers32m spatial planning and full-body approach. Research only."""
import math
import numpy as np
import torch

class LongRoadPreference:
    """Cached public-map grid for proposal scoring, not safety admission."""
    def __init__(self,session,device):
        surface = session._round_road_surface
        pose = session.manager._current_ego_actor.get_transform()
        nearest = surface.route_cursor.match['segment_index']
        low,high = max(0,nearest-10),min(len(surface.route),nearest+61)
        topology = surface.corridor.context['topology']
        ids = {i for i,a in enumerate(topology['anchors']) if low<=a['route_index']<high}
        allowed = {(a['road_id'],a['section_index'],a['lane_id']) for i,a in enumerate(topology['anchors']) if i in ids}
        allowed.update((e['road_id'],e['section_index'],e['to_lane_id']) for e in topology['lateral_edges']
            if e['allowed'] and e['anchor_index'] in ids)
        allowed.update(surface.junction_lanes(allowed))
        tile = (math.floor(pose.location.x/16.),math.floor(pose.location.y/16.))
        key = (tile,tuple(sorted(allowed)),round(pose.location.z/.5),str(device))
        cache = getattr(surface,'_long_optimizer_road_tiles',None)
        if cache is None:cache={};surface._long_optimizer_road_tiles=cache
        value = cache.get(key)
        if value is None:
            from scipy.ndimage import distance_transform_edt
            origin = np.asarray(tile)*16.-40.
            axes = [origin[i]+np.arange(193)*.5 for i in (0,1)]
            x,y = np.meshgrid(*axes)
            world = np.c_[x.reshape(-1),y.reshape(-1)]
            window = surface.route[low:high]
            points = np.vstack(([pose.location.x,pose.location.y],world))
            segment = np.diff(window,axis=0)
            length2 = np.sum(segment[:,:2]**2,axis=1)
            fraction = np.clip(np.sum((points[:,None,:]-window[None,:-1,:2])*segment[None,:,:2],axis=-1)
                /np.maximum(length2,1e-10),0.,1.)
            projection = window[None,:-1,:2]+fraction[:,:,None]*segment[None,:,:2]
            chosen = np.argmin(np.linalg.norm(projection-points[:,None,:],axis=-1),axis=1)
            z = window[chosen,2]+fraction[np.arange(len(points)),chosen]*segment[chosen,2]
            z += pose.location.z-z[0]
            grid = surface.coverage(world,z[1:],allowed).reshape(193,193).astype(np.float32)
            clearance=.5*(distance_transform_edt(grid>0.)-distance_transform_edt(grid==0.))
            value = (origin,torch.as_tensor(grid,device=device)[None,None],
                torch.as_tensor(clearance,device=device,dtype=torch.float32)[None,None])
            cache[key]=value
        self.origin = torch.as_tensor(value[0],device=device,dtype=torch.float32)
        self.grid = value[1]
        self.clearance = value[2]
        self.position = torch.as_tensor([pose.location.x,pose.location.y],device=device,dtype=torch.float32)
        forward,right = pose.get_forward_vector(),pose.get_right_vector()
        self.basis = torch.as_tensor([[right.x,forward.x],[right.y,forward.y]],device=device,dtype=torch.float32)
        self.extent = session._effective_extent

    def cost(self,poses):
        samples=[]
        # Body-map overhang is not a collision. The directed route center
        # and observed-body contact are handled once by the shared selector.
        for r,f in [(0.,0.)]:
            x = poses[...,0]+r*torch.cos(poses[...,2])+f*torch.sin(poses[...,2])
            y = poses[...,1]+f*torch.cos(poses[...,2])-r*torch.sin(poses[...,2])
            samples.append(torch.stack((x,y),dim=-1))
        local = torch.stack(samples,dim=-2)
        world = local.matmul(self.basis.T)+self.position
        normalized = 2.*(world-self.origin)/96.-1.
        query = normalized.reshape(1,-1,1,2)
        covered = torch.nn.functional.grid_sample(self.grid,query,mode='bilinear',
            padding_mode='zeros',align_corners=True).reshape(local.shape[:-1])
        clearance = torch.nn.functional.grid_sample(self.clearance,query,mode='bilinear',
            padding_mode='zeros',align_corners=True).reshape(local.shape[:-1])
        boundary=torch.exp(-torch.clamp(clearance-.25,min=0.)/.4)
        return (4.*(1.-covered).mean(dim=(-1,-2)) + 12.*torch.clamp(-clearance,min=0.).square().mean(dim=(-1,-2)) + .05*boundary.amax(dim=(-1,-2)))


