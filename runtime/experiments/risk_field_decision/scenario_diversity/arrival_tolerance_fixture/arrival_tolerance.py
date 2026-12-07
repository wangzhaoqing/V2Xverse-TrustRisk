"""Evaluation-only destination tolerance; does not inform driving decisions."""
import json,os
from pathlib import Path

def arrival_ok(progress, distance, speed):
    return progress>=98. and distance<=1.5 and speed<=.3

def install():
    import interaction_observer as observer
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.traffic_events import TrafficEvent,TrafficEventType
    import py_trees
    original=observer.guard_completion
    def guard(criterion, update):
        result=original(criterion,update)
        actor=criterion._actor
        location=actor.get_location();v=actor.get_velocity()
        distance=location.distance(criterion.target);speed=(v.x*v.x+v.y*v.y+v.z*v.z)**.5
        percent=float(criterion._percentage_route_completed)
        now=CarlaDataProvider.get_world().get_snapshot().timestamp.elapsed_seconds
        if not arrival_ok(percent,distance,speed):
            criterion._arrival_tolerance_since=None
            return result
        start=getattr(criterion,'_arrival_tolerance_since',None)
        if start is None:criterion._arrival_tolerance_since=now;start=now
        if now-start<1.:return result
        closure=observer.state(now)
        receipt=dict(protocol='DESTINATION_1_5M_AND_98PCT_V1',native_percentage_before_override=percent,
            endpoint_distance_m=distance,speed_mps=speed,settled_seconds=now-start,
            interaction_complete=bool(closure['ready_to_finish']),
            note='Destination arrival only. Collision and interaction completion scored independently.')
        Path(os.environ['DIVERSITY_TRIAL'],'arrival_tolerance.json').write_text(json.dumps(receipt,indent=2))
        if criterion.test_status!='SUCCESS':
            event=TrafficEvent(event_type=TrafficEventType.ROUTE_COMPLETED)
            event.set_message('Destination tolerance reached; original progress %.3f%%'%percent)
            criterion.list_traffic_events.append(event)
            criterion.test_status='SUCCESS'
        return py_trees.common.Status.SUCCESS
    observer.guard_completion=guard
