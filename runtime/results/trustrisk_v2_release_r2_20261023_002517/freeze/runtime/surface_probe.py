"""Read-only static map diagnosis; no actors, controls, ticks or map reload."""
import json,math,hashlib
from pathlib import Path
MAP_SHA='7edc53b0be840e177598da7a4ed9571146d7b2595ce280d154c90f92e8a48851'
def inspect(world,carla):
    m=world.get_map()
    if hashlib.sha256(m.to_opendrive().encode()).hexdigest()!=MAP_SHA:raise RuntimeError('Wrong map for saved surface coordinates')
    source=json.loads((Path(__file__).parent/'RTV_SURFACE_POINTS.json').read_text());results=[]
    for p in source['points']:
        loc=carla.Location(x=p['x'],y=p['y'],z=p['z']);raw=m.get_waypoint(loc,project_to_road=False,lane_type=carla.LaneType.Driving);nearest=m.get_waypoint(loc,project_to_road=True,lane_type=carla.LaneType.Driving)
        row=dict(p,raw_driving=raw is not None,projected=None)
        if nearest is not None:
            tf=nearest.transform;dx=p['x']-tf.location.x;dy=p['y']-tf.location.y;angle=math.radians(tf.rotation.yaw)
            lateral=-dx*math.sin(angle)+dy*math.cos(angle)
            row['projected']=dict(road_id=nearest.road_id,lane_id=nearest.lane_id,s=nearest.s,junction=nearest.is_junction,lane_width=nearest.lane_width,center_distance_m=math.hypot(dx,dy),lateral_offset_m=lateral,half_width_margin_m=nearest.lane_width*.5-abs(lateral),height_difference_m=p['z']-tf.location.z)
        results.append(row)
    return dict(source=source,points=results,scope='Static map query only; projected nearest lane and width margin do not certify lane-union containment or legality',actors_spawned=0,world_ticks=0,automatic_pass=False)
