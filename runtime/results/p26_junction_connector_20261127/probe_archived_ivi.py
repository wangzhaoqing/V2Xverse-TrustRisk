"""Replay the staged junction adapter and independent audit on recorded paths."""

from collections import Counter
import hashlib
import json
from pathlib import Path
from subprocess import check_output
import sys

import carla
import numpy as np

from connector_audit import ConnectorAudit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = HERE.parent / 'p22_m2_paired_20261126/cells/IVI_Q09/C1/P22_attempt_1'
sys.path.insert(0, str(HERE/'policy'))
sys.path.append(str(ROOT/'simulation/leaderboard'))
sys.path.append(str(ROOT/'experiments/risk_field_decision'))

from l2_field.connector_association import ConnectorAssociation
from l2_field.junction_road import validate_road
from l2_field.route_corridor import RouteCorridor
import progressive_audit
from team_code.trustrisk import road_policy
from team_code.trustrisk.multilevel_decision import MultiLevelDecisionManager


def main():
    trial = json.loads((ARCHIVE.parent.parent.parent.parent/'IVI_Q09_C1_triage.json').read_text())
    frame = json.loads(check_output(['tail','-n','1',str(ARCHIVE/'field_frames.jsonl')]))
    pose = trial['blocked_trajectory']['final_ego_pose']
    actor_pose = carla.Transform(carla.Location(**{k: pose[k] for k in ('x','y','z')}),
        carla.Rotation(**{k: pose[k] for k in ('pitch','yaw','roll')}))
    route_file = ARCHIVE/'navigation_route.json'
    map_file = ARCHIVE/'Town05_geometry.xodr'
    road_map = carla.Map('Town05', map_file.read_text())
    corridor = RouteCorridor.from_files(route_file,map_file)
    connector = ConnectorAssociation(corridor,json.loads(route_file.read_text())['route'])
    source_names = ('l2_field/junction_road.py','l2_field/connector_association.py','policy_manifest.json')
    sources = {name: HERE/'policy'/name for name in source_names}
    sources.update({path.name:path for path in (route_file,map_file)})
    class BoundTrial:
        def __truediv__(self, name):
            return sources[name]
    identity = dict(sha256={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in sources.items()})
    audit = ConnectorAudit(BoundTrial(), identity, progressive_audit)

    manager = MultiLevelDecisionManager()
    manager._road_validation_context = (road_map,actor_pose)
    observed, reconciled = Counter(), Counter()
    first = None
    for candidate in frame['candidates']:
        row = candidate['rejection']['road']
        extent = tuple(row['execution_extent_used'])
        manager._ego_extent = lambda: extent
        points = np.asarray(candidate['xy'],dtype=float)
        raw = road_policy.validate_road(manager,points,object())
        original_context = manager._road_validation_context
        road = validate_road(manager,points,object(),frame['reference'],road_policy.validate_road,connector)
        assert manager._road_validation_context is original_context
        assert raw['reason']=='opposes_lane_direction' and raw['sample']==0
        assert road['origin_connector_association']['matched']['lane']==[1307,0,-1]
        road['execution_extent_used'] = list(extent)
        core = progressive_audit._rebuild_junction_road(
            road,points,frame['reference'],pose,np.asarray(row['tracking_extent_requested']),
            lambda: (road_map,corridor.context['source']['public_map_sha256']))
        rebuilt = audit.rebuild(road,points,pose,core)
        observed[road['reason']] += 1
        adapter = dict(road['native_adapter'], source_identity_rebuilt=True)
        method = audit.reconcile(road,raw,rebuilt,adapter)
        if method:
            reconciled[method] += 1
        if first is None:
            first = road, points
    assert sum(observed.values()) == 214
    assert reconciled == {'verified_published_origin_connector':199}, reconciled
    recorded, points = first
    proof = recorded['origin_connector_association']
    reversed_heading = -np.asarray(proof['heading'])
    origin = actor_pose.location
    raw_waypoint = road_map.get_waypoint(origin, project_to_road=False)
    assert connector.resolve(road_map,origin,reversed_heading,raw_waypoint) is None
    layer = carla.Location(x=origin.x,y=origin.y,z=origin.z+3.)
    assert connector.resolve(road_map,layer,proof['heading'],road_map.get_waypoint(layer,project_to_road=False)) is None
    nearby = carla.Location(x=origin.x-.1,y=origin.y,z=origin.z)
    strict_forward = road_map.get_waypoint(nearby,project_to_road=False)
    assert strict_forward is not None
    assert connector.resolve(road_map,nearby,proof['heading'],strict_forward) is None
    invalid = dict(recorded, origin_connector_association=dict(recorded['origin_connector_association'],sample=1))
    try:
        audit.rebuild(invalid,points,pose,{})
    except ValueError:
        pass
    else:
        raise AssertionError('The audit accepted a modified origin sample')
    result = dict(scope='Offline staged road adapter and independent audit. The native closed-loop pilot is pending.',
        case='IVI_Q09',condition='C1',step=frame['step'], road_results=dict(observed),
        independently_reconciled=dict(reconciled), independently_rebuilt_associations=audit.checked)
    (HERE/'offline_replay.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
