"""Extend the public route through the lead vehicle's native intersection stop."""
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import carla

from run_pairs import HERE, ROOT, save


def prepare(kind='FollowLeadingVehicle', output='follow_route_retest'):
    parent = ROOT / 'results/scenario_diversity_20261128'
    target = parent / output
    if (target / 'plan.json').exists():
        raise FileExistsError('Existing fixture must remain frozen')
    plan = json.loads((parent / 'complete_interaction/plan.json').read_text())
    job = next(item for item in plan if item['kind'] == kind)
    source = Path(job['cfg']).parent
    out = target / 'fixture'
    out.mkdir(exist_ok=True, parents=True)
    for name in ('scenarios.json', 'scenario.yaml'):
        shutil.copyfile(str(source / name), str(out / name))
    road = carla.Map('Town05', (parent / 'complete_interaction' / job['case'] /
        'M2/attempt_1/Town05_geometry.xodr').read_text())
    tree = ET.parse(str(source / 'route.xml'))
    route = tree.getroot().find('route')
    end = route.findall('waypoint')[-1]
    wp = road.get_waypoint(carla.Location(**{k:float(end.get(k)) for k in ('x','y','z')}))
    first_junction = None
    distance = 0.
    for _ in range(500):
        previous = wp.transform
        choices = wp.next(2.)
        if not choices:
            raise ValueError('Route ends before native stop')
        wp = min(choices, key=lambda c: abs((c.transform.rotation.yaw - previous.rotation.yaw + 180) % 360 - 180))
        pose = wp.transform
        distance += pose.location.distance(previous.location)
        ET.SubElement(route,'waypoint', {k:str(getattr(pose.location,k)) for k in ('x','y','z')})
        if wp.is_junction and first_junction is None:
            first_junction = distance
        if first_junction is not None and distance > first_junction + 30:
            break
    else:
        raise ValueError('No supported intersection exit')
    tree.write(str(out / 'route.xml'),encoding='utf-8',xml_declaration=True)
    job.update(cfg=str(out/'scenario.yaml'),protocol='FOLLOW_NATIVE_STOP_ROUTE_V3',
        files={name:hashlib.sha256((out/name).read_bytes()).hexdigest()
               for name in ('route.xml','scenarios.json','scenario.yaml')})
    if kind == 'FollowLeadingVehicleWithObstacle':
        job['lead_stop_gate'] = True
    save(target/'plan.json',[job])
    save(out/'route_support.json',dict(parent=str(source),added_m=distance,
        first_junction_after_old_endpoint_m=first_junction,
        native_leader_stop_before_intersection_m=20,post_junction_runway_m=distance-first_junction))
    print(target)


if __name__=='__main__':
    prepare()
