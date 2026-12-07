"""Perception-derived interaction lifetime in a fixed public navigation frame.

No scenario IDs, actor truth, benchmark end flags, or map-specific lane IDs.
Missing observations never erase an unfinished interaction. Resolution needs
rear-body passage of the last conflict station, not simply three raw L0s.
"""
import hashlib
import json
import math
import numpy as np

CONTRACT='observed_route_conflict_episode_v1'


class RouteProgress:
    def __init__(self,route):
        points=np.asarray([[p['x'],p['y'],p.get('z',0.)] for p in route],dtype=float)
        if points.ndim!=2 or points.shape[1]!=3 or len(points)<2 or not np.isfinite(points).all():raise ValueError('Invalid public route')
        points=points[np.r_[True,np.linalg.norm(np.diff(points,axis=0),axis=1)>1e-6]]
        if len(points)<2:raise ValueError('Public route has no length')
        self.points=points;self.delta=np.diff(points,axis=0)
        self.length=np.linalg.norm(self.delta,axis=1);self.arc=np.r_[0.,np.cumsum(self.length)]
        self.previous=None;self.previous_position=None
        self.identity=hashlib.sha256(points.tobytes()).hexdigest()

    def project(self,points):
        points=np.asarray(points,dtype=float)
        u=np.clip(np.sum((points[:,None,:]-self.points[:-1])*self.delta,axis=-1)/self.length**2,0.,1.)
        near=self.points[:-1]+u[:,:,None]*self.delta
        distance=np.linalg.norm(near-points[:,None,:],axis=-1)
        return self.arc[:-1]+u*self.length,distance

    def ego(self,position,heading,extent):
        station,distance=self.project([position]);station=station[0];distance=distance[0]
        tangent=self.delta[:,:2]/self.length[:,None]
        aligned=tangent.dot(np.asarray(heading))>0.
        if self.previous is not None:
            travel=np.linalg.norm(np.asarray(position)-self.previous_position)
            # Bound association by measured own displacement and body length;
            # prohibit jumping to another lap/overlapping route branch.
            aligned &= np.abs(station-self.previous)<=travel+2.*extent[0]
        eligible=np.flatnonzero(aligned)
        if not len(eligible):return None
        order=eligible[np.argsort(distance[eligible],kind='stable')]
        chosen=order[0]
        # Ambiguous separated route visits remain unknown.
        competing=order[(distance[order]<=distance[chosen]+1e-6)&(np.abs(station[order]-station[chosen])>2.*extent[0])]
        if len(competing):return None
        self.previous=float(station[chosen]);self.previous_position=np.asarray(position)
        return self.previous


class InteractionEpisode:
    def __init__(self,route):
        self.route=RouteProgress(route);self.active=False;self.clearance_station=None
        self.participants=set();self.sequence=0;self.anchor_count=0

    def reset(self):
        self.active=False;self.clearance_station=None;self.participants.clear();self.anchor_count=0

    def observe(self,raw,frame,pose,extent,fresh,speed,stopping_distance,normal_safe=False):
        if raw>=2 and not self.active:self.active=True;self.sequence+=1
        position=np.array([pose['x'],pose['y'],pose.get('z',0.)]);yaw=math.radians(pose['yaw'])
        if (not np.isfinite(np.r_[position,yaw,extent,speed,stopping_distance]).all()
                or len(extent)!=2 or min(extent)<=0. or stopping_distance<0.):
            raise ValueError('Invalid own observation')
        forward=np.array([math.cos(yaw),math.sin(yaw)]);right=np.array([-math.sin(yaw),math.cos(yaw)])
        proof=dict(contract=CONTRACT,episode=self.sequence,active=self.active,resolved=not self.active,
            route_sha256=self.route.identity,reason='not_armed',participants=len(self.participants))
        if not self.active:return proof
        if not fresh or not frame.get('field_built'):
            return dict(proof,resolved=False,reason='current_cooperative_field_missing')
        # An invalid forecast is unknown, not evidence that an encounter ended.
        for track in frame.get('tracks',[]):
            xy=np.asarray(track['xy'],dtype=float);sigma=np.asarray(track['sigma'],dtype=float)
            size=np.asarray(track['extent'],dtype=float)
            if (xy.ndim!=2 or xy.shape[1]!=2 or not len(xy) or sigma.shape!=(len(xy),)
                    or size.shape!=(2,) or not np.isfinite(xy).all() or not np.isfinite(sigma).all()
                    or not np.isfinite(size).all() or np.any(sigma<0.) or np.any(size<=0.)):
                return dict(proof,resolved=False,reason='invalid_perceived_forecast')
        progress=self.route.ego(position,forward,extent)
        if progress is None:return dict(proof,resolved=False,reason='public_route_progress_ambiguous')
        reference=np.asarray(frame.get('reference',[]),dtype=float)
        if reference.ndim!=2 or reference.shape[1]!=2 or len(reference)<2 or not np.isfinite(reference).all():
            return dict(proof,resolved=False,reason='public_reference_missing')
        local=np.vstack(([0.,0.],reference));seg=np.diff(local,axis=0);length2=np.sum(seg*seg,axis=1)
        valid=length2>1e-8;starts=local[:-1][valid];seg=seg[valid];length2=length2[valid]
        if not len(seg):return dict(proof,resolved=False,reason='public_reference_degenerate')
        new_anchors=[];active_participants=[]
        for track in frame.get('tracks',[]):
            key=(str(track['source']),str(track.get('id')),str(track.get('group','')))
            if raw<2 and key not in self.participants:continue
            xy=np.asarray(track['xy'],dtype=float);sigma=np.asarray(track['sigma'],dtype=float)
            radius=float(np.linalg.norm(track['extent']))
            fraction=np.clip(np.sum((xy[:,None,:]-starts)*seg,axis=-1)/length2,0.,1.)
            residual=np.linalg.norm(xy[:,None,:]-starts-fraction[:,:,None]*seg,axis=-1)
            # Conservative conflict association only; this is not a new
            # collision permission and never replaces the original hard gate.
            relevant=(residual.min(axis=1)<=extent[1]+radius+2.*sigma)&(xy[:,1]>=-extent[0]-radius)
            if not relevant.any():continue
            self.participants.add(key)
            # A safely settled lead vehicle must not move the old conflict
            # region away forever. Only the unchanged full normal-handoff
            # certificate can establish settled tracking. Passing the stored
            # conflict footprint and the separate three-second latch remain
            # mandatory; merely losing a track cannot provide this evidence.
            if raw<2 and normal_safe:continue
            active_participants.append(key)
            world_xy=position[:2]+xy[relevant,0,None]*right+xy[relevant,1,None]*forward
            points=np.c_[world_xy,np.repeat(position[2],len(world_xy))]
            station,distance=self.route.project(points)
            supported=(station>=progress-2.*extent[0])&(station<=progress+np.linalg.norm(np.diff(local,axis=0),axis=1).sum()+radius)
            for i in range(len(points)):
                available=np.flatnonzero(supported[i])
                if not len(available):continue
                j=available[np.argmin(distance[i,available])]
                new_anchors.append(float(station[i,j]+radius))
        if new_anchors:
            self.clearance_station=max([self.clearance_station] + new_anchors) if self.clearance_station is not None else max(new_anchors)
            self.anchor_count+=len(new_anchors)
        if self.clearance_station is None:
            # Geometry/unknown-source intervention: keep its observed forward
            # maneuver support as an encounter, instead of inventing an actor.
            support=min(float(np.linalg.norm(np.diff(local,axis=0),axis=1).sum()),max(2.*extent[0],float(stopping_distance),2.*max(0.,speed)))
            self.clearance_station=progress+support
        rear=progress-float(extent[0]);passed=rear>self.clearance_station
        return dict(proof,resolved=bool(passed and not active_participants),reason='rear_passed_observed_conflict' if passed and not active_participants else 'interaction_not_finished',
            ego_station_m=progress,rear_station_m=rear,required_clearance_station_m=self.clearance_station,
            participants=len(self.participants),currently_relevant_participants=len(active_participants),anchor_observations=self.anchor_count)
