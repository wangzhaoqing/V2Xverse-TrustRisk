"""Prepare one route window and explicit scenario configuration per interaction."""

import copy
import json
import math
import xml.etree.ElementTree as ET

import yaml

from select_routes import (HERE, ROOT, LEADERBOARD, GlobalRoutePlanner, GlobalRoutePlannerDAO,
                           RouteParser, carla, digest, locations)


def trace(graph, points):
    return [(waypoint.transform,option) for start,stop in zip(points,points[1:])
            for waypoint,option in graph.trace_route(start,stop)]


def main():
    archive = ROOT/'results/p22_m2_paired_20261126/cells/RTV_Q01/C0/P22_attempt_1/Town05_geometry.xodr'
    graph = GlobalRoutePlanner(GlobalRoutePlannerDAO(carla.Map('Town05',archive.read_text()),1.))
    graph.setup()
    parameters_path = LEADERBOARD/'leaderboard/scenarios/scenario_parameter_3.yaml'
    presets = yaml.safe_load(parameters_path.read_text())
    records = []
    for job in json.loads((HERE/'shortlist.json').read_text())['selected']:
        if 'route' not in job:
            continue
        directory = HERE/'prepared'/(job['scenario']+'_'+job['scenario_class'])
        directory.mkdir(parents=True,exist_ok=True)
        original = next(row for row in ET.parse(ROOT/job['route']).getroot().findall('route')
                        if row.get('id')==job['route_id'])
        trajectory = trace(graph,locations(original))
        index = RouteParser.match_world_location_to_route(job['trigger']['transform'],trajectory)
        start = max(0,index-30)
        stop = min(len(trajectory)-1,index+48)
        stations = sorted({start,index,stop,*range(start,stop,8)})
        routes = ET.Element('routes')
        route = ET.SubElement(routes,'route',id=job['route_id'],town='Town05')
        for station in stations:
            pose = trajectory[station][0]
            fields = {axis:str(getattr(pose.location,axis)) for axis in ('x','y','z')}
            fields.update({axis:str(getattr(pose.rotation,axis)) for axis in ('pitch','roll','yaw')})
            ET.SubElement(route,'waypoint',fields)
        window = trace(graph,locations(route))
        match = RouteParser.match_world_location_to_route(job['trigger']['transform'],window)
        clipped = match is not None and RouteParser.get_scenario_type(job['scenario'],match,window)==job['subtype']
        if not clipped:
            routes.remove(route)
            routes.append(copy.deepcopy(original))
            window,match = trajectory,index
        route_path = directory/'route.xml'
        ET.ElementTree(routes).write(route_path,encoding='utf-8',xml_declaration=True)
        distance = lambda a,b: a[0].location.distance(b[0].location)
        lead = sum(distance(a,b) for a,b in zip(window[:match],window[1:match+1]))
        tail = sum(distance(a,b) for a,b in zip(window[match:],window[match+1:]))
        if not (math.isfinite(lead+tail) and lead>=10. and tail>=12.):
            raise ValueError('Clipped route no longer has approach and post-event support')
        scenario_path = directory/'scenarios.json'
        scenario_path.write_text(json.dumps(dict(available_scenarios=[dict(Town05=[
            dict(scenario_type=job['scenario'],available_event_configurations=[job['trigger']])])]),indent=2)+'\n')
        bg = dict(presets['Background'],turn_off_light=job['scenario']!='Scenario7')
        interaction = copy.deepcopy(presets[job['scenario']].get(job['scenario_class'],{}))
        if job['scenario_class']=='OppositeVehicleRunningRedLight':
            interaction.update(ego_max_velocity_allowed=20,ego_avg_velocity_expected=4,
                ego_expected_driven_distance=70,ego_distance_to_traffic_light=32,
                ego_distance_to_drive=40,other_actor_target_velocity=10,
                other_actor_max_brake=1.,other_actor_distance=50)
        interaction['proportion'] = 1.
        cfg = directory/'scenario.yaml'
        cfg.write_text(yaml.safe_dump(dict(Background=bg,**{job['scenario']:{job['scenario_class']:interaction}})))
        records.append(dict(interaction=job['interaction'],route_id=job['route_id'],family=job['scenario'],
            condition='C0',approach_m=lead,after_m=tail,clipped=clipped,
            files={str(path.relative_to(HERE)):digest(path) for path in (route_path,scenario_path,cfg)}))
    (HERE/'prepared_manifest.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
    print([(r['family'],r['route_id'],round(r['approach_m']+r['after_m'],1)) for r in records])


if __name__ == '__main__':
    main()
