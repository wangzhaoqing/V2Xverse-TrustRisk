"""Recheck archived IVI paths with only the initial lane association corrected."""

from collections import Counter
import hashlib
import inspect
import json
from subprocess import check_output
import sys

import carla
import numpy as np

from IVI_Q09_C1_connector_probe import ARCHIVE, HERE, RouteCorridor, check_projection, lane_key
from l2_field.bypass import LaneFootprintMap
from l2_field.junction_road import NATIVE_SOURCE_SHA256

sys.path.insert(0, str(HERE.parents[1] / 'simulation/leaderboard'))
from team_code.trustrisk import road_policy
from team_code.trustrisk.multilevel_decision import MultiLevelDecisionManager


def with_initial_connector():
    """Retain all native sample, boundary and footprint checks in the probe."""
    source = inspect.getsource(road_policy.validate_road)
    assert hashlib.sha256(source.encode()).hexdigest() == NATIVE_SOURCE_SHA256
    anchor = '            if direction < .25:\n'
    assert source.count(anchor) == 1
    source = source.replace(anchor,
        '            if i == 0 and direction < .25:\n'
        '                better = initial_connector(location, heading)\n'
        '                if better is not None:\n'
        '                    wp = better\n'
        '                    direction = float(np.dot(heading, forward(wp)))\n' + anchor)

    def compile_check(resolver):
        namespace = dict(vars(road_policy), initial_connector=resolver)
        exec(compile(source, '<IVI offline first-sample replay>', 'exec'), namespace)
        return namespace['validate_road']

    return compile_check


def main():
    trace = json.loads((HERE/'IVI_Q09_C1_triage.json').read_text())
    field = json.loads(check_output(['tail', '-n', '1', str(ARCHIVE/'field_frames.jsonl')]))
    assert field['step'] == trace['terminal_decision']['step']
    pose = trace['blocked_trajectory']['final_ego_pose']
    transform = carla.Transform(carla.Location(**{k: pose[k] for k in ('x', 'y', 'z')}),
        carla.Rotation(**{k: pose[k] for k in ('pitch', 'yaw', 'roll')}))
    route = ARCHIVE/'navigation_route.json'
    xodr = ARCHIVE/'Town05_geometry.xodr'
    road_map = carla.Map('Town05', xodr.read_text())
    corridor = RouteCorridor.from_files(route, xodr)
    line = np.array([[row['x'], row['y']] for row in json.loads(route.read_text())['route']])
    uses = Counter()

    def connector(location, heading):
        match = check_projection(road_map, corridor, line, location, heading)
        if match is None:
            return None
        support = match['forward_published_connector']
        key = support['lane']
        waypoint = road_map.get_waypoint_xodr(key[0], key[2], support['s_m'])
        assert list(lane_key(waypoint)) == key
        uses[tuple(key)] += 1
        return waypoint

    original_reasons, corrected_reasons = Counter(), Counter()
    manager = MultiLevelDecisionManager()
    ego = object()  # Pose and map come exclusively from the recorded road context.
    manager._road_validation_context = (LaneFootprintMap(manager, road_map), transform)
    changed = with_initial_connector()(connector)
    admissible_paths = []
    for row in field['candidates']:
        record = row.get('rejection', {}).get('road')
        if not record:
            continue
        points = np.asarray(row['xy'], dtype=float)
        used = tuple(record['execution_extent_used'])
        manager._ego_extent = lambda: used
        original = road_policy.validate_road(manager, points, ego)
        corrected = changed(manager, points, ego)
        original_reasons[original['reason']] += 1
        corrected_reasons[corrected['reason']] += 1
        if corrected['ok']:
            admissible_paths.append(dict(path=row['path'], shift_m=row['shift'],
                speed_mps=row['speed'], last_local_xy=points[-1].tolist()))
    assert original_reasons == {'opposes_lane_direction': 214}, original_reasons
    assert sum(uses.values()) == 214, uses
    assert set(uses) == {(1307, 0, -1)}, uses

    result = dict(scope='Recorded timed candidate waypoints only. Full road horizons, body, collision and control still require native certification.',
        step=field['step'], original_native_reasons=dict(original_reasons),
        first_sample_corrected_reasons=dict(corrected_reasons),
        downstream_native_road_ok=len(admissible_paths), passing_examples=admissible_paths[:10])
    (HERE/'IVI_Q09_C1_road_replay_probe.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
