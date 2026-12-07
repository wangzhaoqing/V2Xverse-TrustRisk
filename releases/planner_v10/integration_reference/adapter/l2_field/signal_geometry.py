"""Bind a current public signal to the own vehicle's actual trigger overlap."""
import math


def observe(actor):
    cached = str(actor.get_traffic_light_state()).lower()
    light = actor.get_traffic_light()
    if light is None:
        affected = bool(actor.is_at_traffic_light())
        return dict(affected=affected,state=cached,
            must_stop=affected and cached not in ('green','off'),light_id=None,
            source='own_vehicle_signal_fallback')
    state = str(light.get_state()).lower()
    pose = actor.get_transform()
    box = actor.bounding_box
    center = pose.transform(type(box.location)(x=box.location.x,y=box.location.y,z=box.location.z))
    transform = light.get_transform()
    trigger = light.trigger_volume
    target = transform.transform(type(trigger.location)(
        x=trigger.location.x,y=trigger.location.y,z=trigger.location.z))
    angle,own_angle = math.radians(transform.rotation.yaw),math.radians(pose.rotation.yaw)
    x = (math.cos(angle),math.sin(angle)); y = (-x[1],x[0])
    forward = (math.cos(own_angle),math.sin(own_angle));right = (-forward[1],forward[0])
    delta = (center.x-target.x,center.y-target.y)
    def dot(a,b):return a[0]*b[0]+a[1]*b[1]
    gap = max(abs(dot(delta,axis))
        -trigger.extent.x*abs(dot(x,axis))-trigger.extent.y*abs(dot(y,axis))
        -box.extent.x*abs(dot(forward,axis))-box.extent.y*abs(dot(right,axis))
        for axis in (x,y,forward,right))
    height_gap = abs(center.z-target.z)-box.extent.z-trigger.extent.z
    affected = gap<=0. and height_gap<=0.
    # A trigger is a detector strip, not the complete approach lane. Leaving
    # its volume does not establish that the stop line was passed legally.
    # Retain the vehicle's red-wait authority; only the independently proved
    # overlap is used to exempt time in the evaluation blockage counter.
    vehicle_flag = bool(actor.is_at_traffic_light())
    forward_gap=dot(delta,forward)-trigger.extent.x*abs(dot(x,forward))-trigger.extent.y*abs(dot(y,forward))-box.extent.x
    # A cached red detector behind the whole body is not a new stop line.
    # Clear the intersection instead of stopping beyond that detector.
    passed_detector=bool(forward_gap>0.5 and not affected)
    return dict(affected=affected,state=state,
        must_stop=(affected or vehicle_flag) and not passed_detector and state not in ('green','off'),
        passed_detector=passed_detector,forward_gap_m=forward_gap,
        light_id=int(light.id),source='current_public_light_and_own_body_trigger_geometry',
        trigger_body_gap_m=gap,height_gap_m=height_gap,cached_vehicle_state=cached,
        vehicle_trigger_flag=vehicle_flag)
