"""Initialization guard; never controls or repositions an active pedestrian."""
import math


def settled(case,target,ground_z):
    initial=case['target_path'][0]
    xy_error=math.hypot(target['transform']['x']-initial['x'],target['transform']['y']-initial['y'])
    bottom=target['z']-target['ez']
    delta=None if ground_z is None else bottom-ground_z
    ok=ground_z is not None and xy_error<=.1 and target['speed']<=.15 and -.1<=delta<=.35
    return dict(initial_xy=initial,actual=target,xy_error_m=xy_error,
        spawn_lift_m=case.get('walker_spawn_lift_m',.5),body_bottom_z=bottom,map_surface_z=ground_z,
        body_bottom_surface_delta_m=delta,settled=ok,no_in_motion_reposition=True,
        scope='Stable XY/velocity and body bottom near mapped ground; curb/mesh traversal still tested during solo probes')
