"""Observe actual interaction behavior completion separately from route score."""
import json
import os
from pathlib import Path

ROUTE=None
SUCCESS=set()
TRIGGERED=set()
SETTLED_SINCE=None


def register(route):
    global ROUTE
    ROUTE=route


def state(now):
    global SETTLED_SINCE
    items=[]
    for group in ROUTE.list_scenarios if ROUTE is not None else []:
        for scenario in group:
            behavior=scenario.scenario.behavior
            status=str(behavior.status).split('.')[-1]
            key=scenario.config.route_var_name or scenario.name
            try:
                import py_trees
                if py_trees.blackboard.Blackboard().get(key):TRIGGERED.add(key)
            except (AttributeError,KeyError):pass
            if status=='SUCCESS':SUCCESS.add(key)
            tip=behavior.tip() if hasattr(behavior,'tip') else None
            items.append(dict(name=type(scenario).__name__,key=key,status=status,ever_succeeded=key in SUCCESS,
                trigger_seen=key in TRIGGERED,active_node=None if tip is None else tip.name))
    complete=bool(items) and all(row['ever_succeeded'] for row in items)
    if complete:
        if SETTLED_SINCE is None:SETTLED_SINCE=now
    else:SETTLED_SINCE=None
    return dict(interactions=items,all_interactions_completed=complete,
        post_completion_seconds=0. if SETTLED_SINCE is None else now-SETTLED_SINCE,
        ready_to_finish=complete and now-SETTLED_SINCE>=3.)


def observe(frame,now):
    value=dict(state(now),frame=frame,time=now)
    # Evaluation-only motion evidence, deliberately outside decision inputs.
    # CARLA recorder v1 omits position packets for some physics-enabled props.
    actors=[]
    seen=set()
    for group in ROUTE.list_scenarios if ROUTE is not None else []:
        for scenario in group:
            for actor in scenario.other_actors:
                if actor.id in seen or not actor.is_alive:continue
                seen.add(actor.id)
                pose,velocity=actor.get_transform(),actor.get_velocity()
                actors.append(dict(id=actor.id,type=actor.type_id,
                    xyz=[pose.location.x,pose.location.y,pose.location.z],
                    rpy=[pose.rotation.roll,pose.rotation.pitch,pose.rotation.yaw],
                    velocity=[velocity.x,velocity.y,velocity.z]))
    value['evaluation_actor_motion']=actors
    folder=Path(os.environ['DIVERSITY_TRIAL'])
    with (folder/'interaction_progress.jsonl').open('a') as stream:stream.write(json.dumps(value)+'\n')
    (folder/'interaction_closure.json').write_text(json.dumps(value,indent=2)+'\n')


def guard_completion(criterion,original):
    """Only used in the explicit complete-interaction evaluation revision."""
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    import py_trees
    now=CarlaDataProvider.get_world().get_snapshot().timestamp.elapsed_seconds
    count=len(criterion.list_traffic_events)
    result=original(criterion)
    progress=state(now)
    if criterion.test_status=='SUCCESS' and not progress['ready_to_finish']:
        # A route-completed event is not evidence of a completed interaction.
        del criterion.list_traffic_events[count:]
        criterion.test_status='RUNNING'
        criterion._percentage_route_completed=min(99.,criterion._percentage_route_completed)
        criterion._traffic_event.set_dict({'route_completed':criterion._percentage_route_completed})
        return py_trees.common.Status.RUNNING
    return result
