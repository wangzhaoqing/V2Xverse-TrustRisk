"""Probe the fixed-route connector for the archived IVI wrong-direction rejection."""
import json
import math
from pathlib import Path
import sys

import carla
import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE/'cells/IVI_Q09/C1/P22_attempt_1'
P24 = HERE.parent/'p24_tracking_envelope_20261127/policy'
sys.path.insert(0, str(P24))
from l2_field.route_corridor import MAX_HEIGHT_ERROR, MIN_DIRECTION_DOT, RouteCorridor


def lane_key(waypoint):
    return waypoint.road_id, waypoint.section_id, waypoint.lane_id


def check_projection(road_map, corridor, route_xy, position, heading):
    """Return only a unique overlapping, forward, directly anchored connector."""
    raw = road_map.get_waypoint(position, project_to_road=False,lane_type=carla.LaneType.Driving)
    if raw is None or not raw.is_junction:
        return None
    junction = raw.get_junction().id
    raw_forward = raw.transform.get_forward_vector()
    raw_dot = float(heading.dot([raw_forward.x,raw_forward.y]))
    if raw_dot >= .25:
        return None
    direct = {}
    for anchor in corridor.context['topology']['anchors']:
        key = (anchor['road_id'],anchor['section_index'],anchor['lane_id'])
        direct.setdefault(key,[]).append(anchor['s_m'])
    hits = []
    xy = np.array([[position.x,position.y]])
    ends = np.diff(route_xy,axis=0)
    usable = np.linalg.norm(ends,axis=1)>1e-8
    starts, deltas = route_xy[:-1][usable], ends[usable]
    squared_lengths = np.sum(deltas*deltas,axis=1)
    for road in corridor.roads:
        for key, _, s, _, z, direction in road.intersections(xy,direct):
            for station,height,yaw in zip(s,z,direction):
                dot = float(heading.dot([math.cos(yaw),-math.sin(yaw)]))
                near_anchor = min(abs(float(station)-v) for v in direct[key])
                if dot < MIN_DIRECTION_DOT or abs(float(height)-position.z)>MAX_HEIGHT_ERROR or near_anchor>1.:
                    continue
                waypoint = road_map.get_waypoint_xodr(key[0],key[2],float(station))
                if waypoint is None or lane_key(waypoint)!=key or not waypoint.is_junction or waypoint.get_junction().id!=junction:
                    continue
                forward = waypoint.transform.get_forward_vector()
                world_forward = np.array([forward.x,forward.y])
                if float(heading.dot(world_forward)) < MIN_DIRECTION_DOT:
                    continue
                center = waypoint.transform.location
                relative = np.array([center.x,center.y])-starts
                u = np.clip(np.sum(relative*deltas,axis=1)/squared_lengths,0.,1.)
                distances = np.linalg.norm(relative-u[:,None]*deltas,axis=1)
                nearest = int(np.argmin(distances))
                tangent = deltas[nearest]/math.sqrt(squared_lengths[nearest])
                if distances[nearest] > .25*waypoint.lane_width or tangent.dot(world_forward)<MIN_DIRECTION_DOT:
                    continue
                hits.append(dict(lane=list(key),s_m=float(station),height_m=float(height),
                    route_anchor_distance_m=float(near_anchor),analytic_direction_dot=dot,
                    connector_center_distance_to_route_m=float(distances[nearest])))
    unique = {tuple(hit['lane']):hit for hit in hits}
    if len(unique)!=1:
        return None
    return dict(raw_query_lane=list(lane_key(raw)),raw_direction_dot=raw_dot,
        junction_id=junction,forward_published_connector=next(iter(unique.values())))


def main():
    route = ARCHIVE/'navigation_route.json'
    geometry = ARCHIVE/'Town05_geometry.xodr'
    road_map = carla.Map('Town05',geometry.read_text())
    corridor = RouteCorridor.from_files(route,geometry)
    route_xy = np.array([[p['x'],p['y']] for p in json.loads(route.read_text())['route']])
    trace = json.loads((HERE/'IVI_Q09_C1_triage.json').read_text())
    pose = trace['blocked_trajectory']['final_ego_pose']
    position = carla.Location(x=pose['x'],y=pose['y'],z=pose['z'])
    yaw = math.radians(pose['yaw'])
    axis = np.array([math.cos(yaw),math.sin(yaw)])
    choice = check_projection(road_map,corridor,route_xy,position,axis)
    assert choice and choice['raw_query_lane']==[1419,0,2]
    assert choice['forward_published_connector']['lane']==[1307,0,-1]
    opposite = check_projection(road_map,corridor,route_xy,position,-axis)
    off_layer = check_projection(road_map,corridor,route_xy,carla.Location(x=pose['x'],y=pose['y'],z=pose['z']+3.),axis)
    assert opposite is None and off_layer is None
    nominal = check_projection(road_map,corridor,route_xy,carla.Location(x=pose['x']-.1,y=pose['y'],z=pose['z']),axis)
    assert nominal is None  # Existing strict query works there.
    result = dict(status='OFFLINE_WITNESS_ONLY',source=trace['source'] if 'source' in trace else str(ARCHIVE.relative_to(HERE.parents[1])),
        route_identity=corridor.context['source'],pose=pose,choice=choice,
        opposite_heading_rejected=True,wrong_height_rejected=True,existing_forward_lookup_retained=True,
        scope='Only lane association at one recorded failure pose. No gates or native results were modified.')
    (HERE/'IVI_Q09_C1_connector_probe.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(choice,indent=2))


if __name__=='__main__':
    main()
