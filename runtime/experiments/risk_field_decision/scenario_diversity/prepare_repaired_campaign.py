"""Freeze revised paired fixtures while keeping the complete first pass intact."""
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import carla

from select_routes import digest, HERE, ROOT
from run_pairs import save


def main():
    base = ROOT / 'results/scenario_diversity_20261128'
    target = base / 'fixture_regression_v3'
    target.mkdir(exist_ok=True)
    if (target/'plan.json').exists():
        raise FileExistsError('Revised campaign already frozen')
    plan = json.loads((base/'complete_interaction/plan.json').read_text())
    follow = json.loads((base/'follow_route_retest/plan.json').read_text())[0]
    plan = [follow if j['kind'] == 'FollowLeadingVehicle' else j for j in plan]
    job = next(j for j in plan if j['kind'] == 'CutIn')
    source = Path(job['cfg']).parent
    dst = target/'fixtures'/job['case']
    dst.mkdir(parents=True, exist_ok=True)
    for name in ('scenario.yaml','scenarios.json'):
        shutil.copyfile(str(source/name), str(dst/name))
    tree = ET.parse(str(source/'route.xml'))
    route = tree.getroot().find('route')
    end = route.findall('waypoint')[-1]
    geometry = base/'complete_interaction'/job['case']/'M2/attempt_1/Town05_geometry.xodr'
    road = carla.Map('Town05',geometry.read_text())
    wp = road.get_waypoint(carla.Location(**{a:float(end.get(a)) for a in ('x','y','z')}))
    extra = 0.
    # Native cut-in includes a 300 m target-lane segment and 200 m exit.
    while extra < 510:
        last = wp.transform
        choices = wp.next(4.)
        wp = min(choices,key=lambda w:abs((w.transform.rotation.yaw-last.rotation.yaw+180)%360-180))
        pose = wp.transform
        step = pose.location.distance(last.location)
        if step < .1:
            raise ValueError('Cut-in route stopped advancing')
        extra += step
        ET.SubElement(route,'waypoint',{a:str(getattr(pose.location,a)) for a in ('x','y','z')})
    tree.write(str(dst/'route.xml'),encoding='utf-8',xml_declaration=True)
    job.update(cfg=str(dst/'scenario.yaml'),cutin_lane_control=True,protocol='CUTIN_LANE_CONTROL_V3',
               files={n:digest(dst/n) for n in ('scenario.yaml','scenarios.json','route.xml')})
    save(dst/'route_support.json',dict(original=str(source),extended_m=extra,catchup_threshold_m=5,
        scripted_lane_distance_m=300,scripted_exit_m=200))
    for item in plan:
        if item['kind'] in ('FollowLeadingVehicle','FollowLeadingVehicleWithObstacle'):
            item['lead_stop_gate'] = True
    plan.sort(key=lambda j:(j['kind']!='FollowLeadingVehicle', j['kind']!='CutIn'))
    assert len(plan)==len({j['kind'] for j in plan})==21
    save(target/'plan.json',plan)


if __name__ == '__main__':
    main()
