"""Evaluation-only physical interaction closure, kept separate from tree status.

The fixed route still must finish. Never feed these actor-truth measurements
into the planner or TrustRisk. Original behavior-tree results remain recorded.
"""
import numpy as np


def projection(route, point):
    delta=np.diff(route,axis=0);length=np.linalg.norm(delta,axis=1)
    u=np.clip(np.sum((point-route[:-1])*delta,axis=1)/np.maximum(length**2,1e-9),0.,1.)
    error=point-(route[:-1]+u[:,None]*delta)
    i=int(np.argmin(np.sum(error**2,axis=1)))
    return float(np.r_[0.,np.cumsum(length)][i]+u[i]*length[i]),float(np.linalg.norm(error[i]))


def install():
    import interaction_observer as observer
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    original=observer.state
    histories={};cleared=set();settled=[None]
    def state(now):
        value=original(now)
        if observer.ROUTE is None:return value
        raw=CarlaDataProvider.get_ego_vehicle_route()[0]
        route=np.asarray([[p.x,p.y] for p,_ in raw],dtype=float)
        ego=observer.ROUTE.ego_vehicles[0];loc=ego.get_location()
        own=np.array([loc.x,loc.y]);station,_=projection(route,own)
        evidence={}
        for group in observer.ROUTE.list_scenarios:
            for scenario in group:
                key=scenario.config.route_var_name or scenario.name
                history=histories.setdefault(key,{})
                rows=[]
                for actor in scenario.other_actors:
                    if not actor.is_alive:
                        rows.append(dict(id=actor.id,clear=False,reason='actor_disappeared'));continue
                    pos=actor.get_location();xy=np.array([pos.x,pos.y]);gap=float(np.linalg.norm(xy-own))
                    item=history.setdefault(actor.id,dict(origin=xy.copy(),seen_close=False,moved=False))
                    item['seen_close'] |= gap<=20. and abs(pos.z-loc.z)<4.
                    item['moved'] |= float(np.linalg.norm(xy-item['origin']))>1.
                    dynamic=actor.type_id.startswith(('vehicle.','walker.'))
                    actor_station,lateral=projection(route,xy)
                    behind=actor_station < station-float(ego.bounding_box.extent.x)-8.
                    separated=gap>12. and (behind or lateral>8.)
                    clear=bool(item['seen_close'] and (item['moved'] or not dynamic) and separated)
                    rows.append(dict(id=actor.id,gap_m=gap,route_station_m=actor_station,
                        route_lateral_m=lateral,encountered=item['seen_close'],moved=item['moved'],clear=clear))
                physically_clear=bool(rows) and all(r['clear'] for r in rows) and key in observer.TRIGGERED
                if physically_clear:cleared.add(key)
                evidence[key]=dict(physical_clear=key in cleared,actors=rows)
        for item in value['interactions']:
            item['behavior_tree_succeeded']=item['ever_succeeded']
            item['physical_clear_evidence']=evidence.get(item['key'],{})
            item['ever_succeeded']=item['ever_succeeded'] or item['key'] in cleared
        complete=bool(value['interactions']) and all(i['ever_succeeded'] for i in value['interactions'])
        if complete and settled[0] is None:settled[0]=now
        if not complete:settled[0]=None
        elapsed=0. if settled[0] is None else now-settled[0]
        value.update(original_behavior_tree_complete=value['all_interactions_completed'],
            all_interactions_completed=complete,post_completion_seconds=elapsed,
            ready_to_finish=complete and elapsed>=3.,
            completion_protocol='TREE_SUCCESS_OR_ENCOUNTERED_MOVED_AND_PHYSICALLY_CLEARED_V1')
        return value
    observer.state=state
