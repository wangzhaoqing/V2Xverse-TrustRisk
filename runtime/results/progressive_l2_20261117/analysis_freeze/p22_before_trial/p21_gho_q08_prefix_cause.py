"""Reconstruct the failed P21 first-hold body tests using only recorded inputs."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull


ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / 'trials/p21/GHO_Q08/C1'
RUN = CASE / 'run'


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            result.update(block)
    return result.hexdigest()


def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def corners(center, yaw, extent):
    forward = np.array([math.sin(yaw), math.cos(yaw)])
    right = np.array([forward[1], -forward[0]])
    return np.array([center + sign_f * extent[0] * forward + sign_r * extent[1] * right
                     for sign_f, sign_r in [(-1, -1), (-1, 1), (1, -1), (1, 1)]])


def diagnose():
    comparison_path = CASE / 'comparison.json'
    field_path = RUN / 'field_frames.jsonl'
    scene_path = RUN / 'M2_C1_scene.jsonl'
    control_path = RUN / 'M2_C1_applied_control.jsonl'
    summary = json.loads(comparison_path.read_text())
    prior = summary['progressive']['prior_execution_prefix_hull']
    failure_steps = {event['step'] for event in prior['violations']}
    assert failure_steps == {496}
    field = next(row for row in rows(field_path) if row['step'] in failure_steps)
    record = field['candidates'][field['selected_candidate_index']]
    prefix = record['execution_prefix']
    model, own = prefix['model'], prefix['own_state']
    anchor = own['world_frame']
    scenes = {row['frame']: row['ego'] for row in rows(scene_path)
              if anchor - 12 <= row['frame'] <= anchor + 4}
    controls = [dict(frame=row['frame'], provider=row['provider'], action=row['returned_controls'][0])
                for row in rows(control_path) if anchor - 12 <= row['frame'] < anchor + 4]
    basis = np.array(own['planar_basis_world_xy'])
    pose = own['actor_transform']
    offset = np.array([pose['x'], pose['y']])
    results = []
    for tick in range(1, 5):
        instant = .05 * tick
        ego = scenes[anchor + tick]
        actual_center = (np.array([ego['x'], ego['y']]) - offset).dot(basis.T)
        actor = ego['transform']
        actor_center = (np.array([actor['x'], actor['y']]) - offset).dot(basis.T)
        heading = math.radians(ego['yaw'] - pose['yaw'])
        body = corners(actual_center, heading, (ego['ex'], ego['ey']))
        poses = np.array([branch['local_poses'][10 * tick] for branch in model['branches']])
        physical = np.concatenate([corners(p[:2], p[2], field['physical_ego_extent']) for p in poses])
        residual = model['residual_envelope']['maximum_offset_m'] * instant / model['request']['hold_s']
        points = np.concatenate([physical + np.array([i * residual, j * residual])
                                 for i, j in [(-1, -1), (-1, 1), (1, -1), (1, 1)]])
        # SciPy Qhull supplies independent normalized supporting half-spaces.
        equations = ConvexHull(points).equations
        supports = body.dot(equations[:, :2].T) + equations[:, 2]
        corner, edge = np.unravel_index(np.argmax(supports), supports.shape)
        gap = float(supports[corner, edge])
        event = next((v for v in prior['violations'] if v['actual_frame'] == anchor + tick), None)
        if event:
            assert np.allclose(body, event['actual_corners_local'], rtol=0, atol=1e-9)
            assert abs(gap - event['outside_m']) < 1e-9
        else:
            assert gap <= prior['numeric_allowance_m']
        results.append(dict(frame=anchor + tick, elapsed_s=instant, actual_speed_mps=ego['speed'],
                            actual_actor_xy_local_m=actor_center.tolist(), bank_max_forward_m=float(poses[:, 1].max()),
                            actual_yaw_change_deg=math.degrees(heading), bank_max_yaw_change_deg=math.degrees(poses[:, 2].max()),
                            worst_corner=('rear_left', 'rear_right', 'front_left', 'front_right')[corner],
                            edge_outward_unit_normal_right_forward=equations[edge, :2].tolist(),
                            signed_gap_to_nearest_support_m=gap, prior_residual_m=residual))
    return dict(source_sha256={str(path.relative_to(ROOT)): digest(path) for path in
                               (comparison_path, field_path, scene_path, control_path, Path(__file__).resolve())},
                case='GHO_Q08/C1', revision='p21', decision_step=field['step'], decision_frame=anchor,
                gate=field['gate'], candidate=record['path'], actual_native=summary['candidate'],
                collisions=summary['collisions'], interval_count=prior['certificates'], checked_ticks=prior['checked_ticks'],
                failing_ticks=len(prior['violations']), numeric_allowance_m=prior['numeric_allowance_m'],
                two_second_tube_violations=summary['progressive']['prior_execution_tube']['violations'],
                coordinate_system='decision-local x right, y forward',
                request=model['request'], initial_actual_speed_mps=scenes[anchor]['speed'],
                model_longitudinal_profiles_mps2={b['profile']: b['acceleration_mps2'] for b in model['branches']},
                previous_and_held_applied_controls=controls, observed_body_samples=results,
                conclusion='Following a change from 0.75 throttle to 0.375 brake, forward motion initially exceeded the coast upper profile. '
                           'The front left body corner exceeded a forward facing support at two ticks. '
                           'The trace constrains the longitudinal transient but cannot identify the internal drivetrain mechanism.')


if __name__ == '__main__':
    print(json.dumps(diagnose(), indent=2, allow_nan=False))
