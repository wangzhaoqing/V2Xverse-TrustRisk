"""Add a geometry-supported adversary for standalone junction scenario classes."""
import json
from pathlib import Path
import sys

from select_routes import HERE,ROOT,carla,digest

sys.path.insert(0,str(ROOT))
from simulation.scenario_runner.srunner.scenarios.highrisk_scenarios import _junction_pair,_previous


def main():
    geometry = ROOT/'results/p22_m2_paired_20261126/cells/RTV_Q01/C0/P22_attempt_1/Town05_geometry.xodr'
    road_map = carla.Map('Town05',geometry.read_text())
    manifest = json.loads((HERE/'prepared_manifest.json').read_text())
    kinds = {'NoSignalJunctionCrossing','OppositeVehicleRunningRedLight',
             'SignalizedJunctionLeftTurn','SignalizedJunctionRightTurn'}
    evidence = []
    for row in manifest:
        path = next(HERE/name for name in row['files'] if name.endswith('/scenarios.json'))
        kind = path.parent.name.split('_',1)[1]
        if kind not in kinds:
            continue
        document = json.loads(path.read_text())
        event = document['available_scenarios'][0]['Town05'][0]['available_event_configurations'][0]
        point = event['transform']
        location = carla.Location(**{axis:float(point[axis]) for axis in ('x','y','z')})
        waypoint = road_map.get_waypoint(location,project_to_road=False)
        if waypoint is None:
            raise ValueError('Junction trigger is outside the road')
        mode = 'oncoming' if kind=='SignalizedJunctionLeftTurn' else 'crossing'
        entry,_,_ = _junction_pair(waypoint,mode,70.)
        actor = _previous(entry,18.).transform
        actor.location.z += .4
        transform = {axis:getattr(actor.location,axis) for axis in ('x','y','z')}
        transform.update({axis:getattr(actor.rotation,axis) for axis in ('pitch','yaw','roll')})
        event['other_actors'] = {'front':[transform]}
        path.with_name('scenarios_before_actor_fix.json').write_text(path.read_text())
        path.write_text(json.dumps(document,indent=2)+'\n')
        row['files'][str(path.relative_to(HERE))] = digest(path)
        evidence.append(dict(scenario=kind,trigger=point,actor=transform,
            selection_mode=mode,source='Town05 same-junction Driving topology'))
    (HERE/'prepared_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    (HERE/'junction_actor_receipt.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print([(row['scenario'],row['selection_mode']) for row in evidence])


if __name__=='__main__':
    main()
