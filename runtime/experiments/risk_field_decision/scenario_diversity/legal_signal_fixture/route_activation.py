"""Isolated fixture correction for unreachable discrete route trigger points.

Original reachable triggers retain their original update. For an unreachable
point, activate at its station on the same nearby, same-height route segment.
Only scenario blackboard activation changes. No actor or ego controller input
is added. Both comparison arms must use this fixture revision together.
"""
import json
import os
from pathlib import Path
import numpy as np


def prepare(route,point,radius):
    route=np.asarray(route,dtype=float);point=np.asarray(point,dtype=float)
    if route.ndim!=2 or route.shape[1]!=3 or len(route)<2 or point.shape!=(3,):
        raise ValueError('3D native route and declared trigger required')
    if not np.isfinite(route).all() or not np.isfinite(point).all() or radius<=0:
        raise ValueError('Invalid activation geometry')
    nearest=float(np.linalg.norm(route-point,axis=1).min())
    delta=np.diff(route,axis=0);length=np.linalg.norm(delta,axis=1)
    fractions=np.clip(np.sum((point-route[:-1])*delta,axis=1)/np.maximum(length**2,1e-12),0.,1.)
    projected=route[:-1]+fractions[:,None]*delta
    distance=np.linalg.norm(projected-point,axis=1)
    valid=(length>1e-6)&(np.abs(projected[:,2]-point[2])<=.5)
    if not valid.any():raise ValueError('No same-height trigger projection')
    index=int(np.argmin(np.where(valid,distance,np.inf)))
    if distance[index]>2.5:raise ValueError('Trigger outside inspected route neighborhood')
    arc=np.r_[0.,np.cumsum(length)]
    return dict(requires_correction=nearest>=radius,original_nearest_waypoint_m=nearest,
                projected_lateral_distance_m=float(distance[index]),segment=index,
                station_m=float(arc[index]+fractions[index]*length[index]),
                radius_m=float(radius),contract='unreachable_native_route_trigger_projection_v1')


def should_activate(previous,progress,trigger,local_distance):
    if not trigger['requires_correction'] or local_distance>20.:
        return False
    station=trigger['station_m'];radius=trigger['radius_m']
    if abs(progress-station)<radius:return True
    return bool(previous is not None and 0.<=progress-previous<=5. and
                previous<station-radius and progress>station+radius)


def install():
    import py_trees
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.scenarioatomics.atomic_behaviors import ScenarioTriggerer
    original_init,original_update=ScenarioTriggerer.__init__,ScenarioTriggerer.update
    def initialise(self,*args,**kwargs):
        original_init(self,*args,**kwargs)
        route=np.array([[w.location.x,w.location.y,w.location.z] for w in self._waypoints])
        self._arc_trigger_route=route
        self._arc_trigger_arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(route,axis=0),axis=1))]
        self._arc_trigger_previous=None
        self._arc_trigger_proofs={key:prepare(route,[point.x,point.y,point.z],self._distance)
                                  for key,point in self._blackboard_list}
        path=Path(os.environ['DIVERSITY_TRIAL'])/'scenario_activation_contract.json'
        path.write_text(json.dumps(self._arc_trigger_proofs,indent=2)+'\n')
    def update(self):
        result=original_update(self)
        location=CarlaDataProvider.get_location(self._actor)
        if location is None:return result
        point=np.array([location.x,location.y,location.z])
        route=self._arc_trigger_route
        low=max(0,self._current_index-1);high=min(len(route)-1,self._current_index+2)
        if high<=low:return result
        a=route[low:high];delta=route[low+1:high+1]-a
        length=np.linalg.norm(delta,axis=1)
        fractions=np.clip(np.sum((point-a)*delta,axis=1)/np.maximum(length**2,1e-12),0.,1.)
        projection=a+fractions[:,None]*delta
        i=int(np.argmin(np.linalg.norm(projection-point,axis=1)))
        progress=float(self._arc_trigger_arc[low+i]+fractions[i]*length[i])
        board=py_trees.blackboard.Blackboard()
        for key,target in self._blackboard_list:
            proof=self._arc_trigger_proofs[key]
            if (not board.get(key) and (self._repeat or key not in self._triggered_scenarios)
                    and should_activate(self._arc_trigger_previous,progress,proof,location.distance(target))):
                board.set(key,True);self._triggered_scenarios.append(key)
                snapshot=CarlaDataProvider.get_world().get_snapshot()
                event=dict(key=key,frame=snapshot.frame,time=snapshot.timestamp.elapsed_seconds,
                           progress_m=progress,proof=proof,scope='Fixture activation only; shared by both paired arms')
                with (Path(os.environ['DIVERSITY_TRIAL'])/'scenario_activation_events.jsonl').open('a') as stream:
                    stream.write(json.dumps(event)+'\n')
        self._arc_trigger_previous=progress
        return result
    ScenarioTriggerer.__init__=initialise
    ScenarioTriggerer.update=update
