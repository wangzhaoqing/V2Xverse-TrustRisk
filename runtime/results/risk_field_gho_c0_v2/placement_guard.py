import math
from scene_core import corners,local_xy

def check(occluder,target,origin,world=None,case=None):
    if case and case.get('source_layout_sha256'):
        if world is None:raise RuntimeError('New-layout placement needs the current map')
        import carla
        samples=[]
        for x,y in corners(occluder):
            wp=world.get_map().get_waypoint(carla.Location(x=x,y=y,z=occluder['transform']['z']),project_to_road=False,lane_type=carla.LaneType.Any)
            from map_support import shoulder
            certificate=shoulder(dict(x=x,y=y,z=occluder['transform']['z']))
            samples.append(dict(x=x,y=y,lane_type=None if wp is None else str(wp.lane_type),same_height=bool(wp and abs(wp.transform.location.z-occluder['transform']['z'])<=.5),exact_shoulder_certificate=certificate))
        footprint=[local_xy(dict(x=x,y=y),origin) for x,y in corners(occluder)]
        gap=local_xy(target,origin)[0]-math.hypot(target['ex'],target['ey'])-max(s for s,l in footprint)
        return dict(revision='NEW_LAYOUT_PINNED_SHOULDER_REVIEW_V2',samples=samples,conservative_target_path_gap_m=gap,
            placement_screen=all(q['lane_type'] in ['Shoulder','Sidewalk'] and q['same_height'] or q['exact_shoulder_certificate']['accepted'] for q in samples) and gap>=.1,
            scope='Declared temporary occlusion obstacle footprint; no universal parking-law claim',legal_parking_review='PENDING')
    footprint=[local_xy(dict(x=x,y=y),origin) for x,y in corners(occluder)]
    within=all(1.80<=l<=5.20 for s,l in footprint)
    gap=local_xy(target,origin)[0]-math.hypot(target['ex'],target['ey'])-max(s for s,l in footprint)
    return dict(footprint_local=footprint,within_audited_shoulder=within,
                conservative_path_gap_m=gap,placement_screen=bool(within and gap>=.1),
                legal_parking_review='PENDING',G0_G1='NOT_APPROVED')
