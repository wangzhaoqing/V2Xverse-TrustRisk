"""Route-arc trigger projection for native roadside crossing actors.

The inherited helper snaps an off-road crossing actor to a different lane
and can return the entire route length. Project the same declared location
onto the published route instead. This only controls scenario activation.
"""
import json
import os
from pathlib import Path
import numpy as np


def project(route,point):
    values=np.asarray(route,dtype=float);point=np.asarray(point,dtype=float)
    a=values[:-1];delta=np.diff(values,axis=0);length=np.linalg.norm(delta,axis=1)
    valid=length>1e-6
    if not valid.any():raise ValueError('No route support for activation')
    fraction=np.clip(np.sum((point-a)*delta,axis=1)/np.maximum(length**2,1e-12),0.,1.)
    closest=a+fraction[:,None]*delta
    distance=np.linalg.norm(closest-point,axis=1)
    valid&=np.abs(closest[:,2]-point[2])<=2.5
    if not valid.any():raise ValueError('Crossing trigger has no same-height route support')
    index=int(np.argmin(np.where(valid,distance,np.inf)))
    arc=np.r_[0.,np.cumsum(length)]
    return float(arc[index]+fraction[index]*length[index]),float(distance[index])


def install():
    import py_trees
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.scenarioatomics.atomic_trigger_conditions import InTriggerDistanceToLocationAlongRoute
    original=InTriggerDistanceToLocationAlongRoute.__init__
    def initialise(self,*args,**kwargs):
        original(self,*args,**kwargs)
        self._activation_route=np.asarray([[p.x,p.y,p.z] for p,_ in self._route],dtype=float)
        old=self._location_distance
        self._location_distance,lateral=project(self._activation_route,
            [self._location.x,self._location.y,self._location.z])
        if lateral>20.:raise ValueError('Declared interaction lies outside its route neighborhood')
        with (Path(os.environ['DIVERSITY_TRIAL'])/'activation_projection.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(condition=self.name,original_distance_m=old,
                projected_distance_m=self._location_distance,route_lateral_distance_m=lateral,
                trigger_distance_m=self._distance,scope='Scenario trigger only; no planner input or control change'))+'\n')
    def update(self):
        point=CarlaDataProvider.get_location(self._actor)
        if point is not None and point.distance(self._location)<self._distance+20.:
            progress,_=project(self._activation_route,[point.x,point.y,point.z])
            if 0.<self._location_distance-progress<self._distance or self._location_distance<1.:
                return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.RUNNING
    InTriggerDistanceToLocationAlongRoute.__init__=initialise
    InTriggerDistanceToLocationAlongRoute.update=update
