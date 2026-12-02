"""Find official Town05 route candidates for distinct difficult interactions."""

import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import yaml

import carla
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LEADERBOARD = ROOT/'simulation/leaderboard'
sys.path[:0] = [str(LEADERBOARD), str(ROOT/'simulation/scenario_runner'),
                str(ROOT/'carla/PythonAPI/carla')]
from agents.navigation.global_route_planner import GlobalRoutePlanner
from agents.navigation.global_route_planner_dao import GlobalRoutePlannerDAO
from leaderboard.utils.route_parser import RouteParser, TRIGGER_ANGLE_THRESHOLD, TRIGGER_THRESHOLD


def configured_cases():
    presets = yaml.safe_load((LEADERBOARD/'leaderboard/scenarios/scenario_parameter_3.yaml').read_text())
    configured = [(kind+' / '+family, family, kind,
             '2' if family in ('Scenario1','Scenario3') else 'complete')
            for family, choices in presets.items() if family.startswith('Scenario')
            for kind in choices if kind != 'FreeRide']
    extra = [('Scenario7','OppositeVehicleRunningRedLight'),('Scenario8','SignalizedJunctionLeftTurn'),
             ('Scenario9','SignalizedJunctionRightTurn'),('Scenario10','NoSignalJunctionCrossing'),
             ('Scenario8','HighRiskUnprotectedLeftTurn'),('Scenario7','HighRiskIllegalJunctionIntrusion'),
             ('Scenario1','HighRiskForcedCutIn')]
    return configured + [(kind+' / '+family,family,kind,'2' if family=='Scenario1' else 'complete')
                         for family,kind in extra]


CASES = configured_cases()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locations(route):
    return [carla.Location(**{axis: float(waypoint.get(axis)) for axis in ('x','y','z')})
            for waypoint in route.findall('waypoint')]


def matching_candidates(trajectory, events, family):
    positions = np.array([(point.location.x,point.location.y,point.location.z) for point,_ in trajectory])
    yaws = np.array([point.rotation.yaw for point,_ in trajectory])
    progress = np.r_[0.,np.linalg.norm(np.diff(positions,axis=0),axis=1).cumsum()]
    tree = cKDTree(positions)
    vectors = np.array([[float(event['transform'][axis]) for axis in ('x','y','z')] for event in events])
    viable = []
    for event, near in zip(events, tree.query_ball_point(vectors, TRIGGER_THRESHOLD)):
        heading = float(event['transform']['yaw'])
        if not near or not any(abs((heading-yaws[i]+180)%360-180)<TRIGGER_ANGLE_THRESHOLD for i in near):
            continue
        match = RouteParser.match_world_location_to_route(event['transform'], trajectory)
        if match is None:
            continue
        subtype = RouteParser.get_scenario_type(family,match,trajectory)
        if subtype is not None:
            viable.append((float(progress[match]),float(progress[-1]-progress[match]),subtype,event))
    return viable


def main():
    data = LEADERBOARD/'data'
    archive = ROOT/'results/p22_m2_paired_20261126/cells/RTV_Q01/C0/P22_attempt_1/Town05_geometry.xodr'
    road_map = carla.Map('Town05',archive.read_text())
    graph = GlobalRoutePlanner(GlobalRoutePlannerDAO(road_map,1.))
    graph.setup()
    files = {variant:data/'scenarios'/('town05_all_scenarios_'+variant+'.json')
             for variant in ('complete','2')}
    annotations = {variant:{entry['scenario_type']: entry['available_event_configurations']
                   for town in json.loads(path.read_text())['available_scenarios']
                   for entry in town.get('Town05',[])} for variant,path in files.items()}
    candidates = {family:[] for _,family,_,_ in CASES}
    routes = sorted((data/'evaluation_routes').glob('town05_short_r*.xml'))
    unusable = []
    for path in routes:
        for route in ET.parse(path).getroot().findall('route'):
            if route.get('town')!='Town05':
                continue
            points = locations(route)
            try:
                trajectory = [(waypoint.transform, option) for first,last in zip(points,points[1:])
                              for waypoint,option in graph.trace_route(first,last)]
            except (KeyError, IndexError, TypeError):
                unusable.append(path.name)
                continue
            if len(trajectory)<2:
                continue
            for family,variant in sorted({(family,variant) for _,family,_,variant in CASES}):
                # Scenario5 uses the same lane-follow trigger geometry as
                # Scenario2; the source association remains explicit below.
                source_family = 'Scenario2' if family=='Scenario5' else family
                for before,after,subtype,event in matching_candidates(trajectory,annotations[variant].get(source_family,[]),family):
                    if before>=12. and after>=15.:
                        candidates[family].append((before,after,subtype,event,path,route.get('id')))

    used_routes = set()
    selection = []
    for name,family,variant_kind,variant in CASES:
        choices = sorted(candidates[family], key=lambda slot: (
            abs(slot[0]-28.)+abs(slot[1]-45.),slot[4].name,slot[5]))
        eligible = [entry for entry in choices if entry[4].name not in used_routes] or choices
        row = dict(interaction=name,scenario=family,scenario_class=variant_kind,
                   annotation=str(files[variant].relative_to(ROOT)),candidate_count=len(choices))
        if family=='Scenario5':
            row['annotation_source_family']='Scenario2'
        if eligible:
            before,after,subtype,event,path,route_id = eligible[0]
            used_routes.add(path.name)
            row.update(route=str(path.relative_to(ROOT)),route_sha256=digest(path),route_id=route_id,
                       subtype=subtype,trigger=event,lead_distance_m=before,post_trigger_distance_m=after)
        selection.append(row)
    output = dict(scope='Offline geometry screen only. Native actor spawn and interaction activation remain to be verified.',
                  conditions=['C0'],map_sha256=digest(archive),routes_scanned=len(routes),
                  interpolation_failures=sorted(set(unusable)),selected=selection)
    (HERE/'shortlist.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(output,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
