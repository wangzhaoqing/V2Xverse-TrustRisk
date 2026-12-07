#!/usr/bin/env python3
"""Offline integrity and illustrative-contract checks; never starts CARLA.

No model import, network request, environment mutation or control command.
This is not a validator for the recipient's live perception output.
"""
import ast
import hashlib
import json
import math
from pathlib import Path


def main():
    here = Path(__file__).resolve().parent
    repo = here.parent.parent
    reference = repo / 'releases/planner_v10/integration_reference'
    manifest = json.loads((reference / 'MANIFEST.json').read_text())
    for row in manifest['files']:
        data = (reference / row['path']).read_bytes()
        assert hashlib.sha256(data).hexdigest() == row['sha256'], row['path']
        ast.parse(data, filename=row['path'])
    for check in manifest['cross_condition_checks']:
        assert check['conditions'] == 21 and len(check['distinct_sha256']) == 1
    frame = json.loads((here / 'prediction_frame.example.json').read_text())
    assert frame['illustrative_only'] is True
    assert frame['coordinate_frame'] == 'ego_right_forward_at_decision'
    now = frame['decision_time_s']
    for source in frame['sources']:
        assert source['capture_time_s'] <= source['prediction_time_s'] <= source['delivery_time_s'] <= now
    for obj in frame['objects']:
        times = obj['forecast_times_s']
        assert len(times) == 10 and all(abs(t - .2 * (i + 1)) < 1e-6 for i, t in enumerate(times))
        modes, sigmas = obj['trajectories_m'], obj['sigma_m']
        assert len(modes) == len(sigmas) == len(obj['mode_probabilities'])
        assert abs(sum(obj['mode_probabilities']) - 1.) < 1e-6
        assert all(p >= 0. for p in obj['mode_probabilities'])
        assert 0. <= obj['detection_confidence'] <= 1.
        assert obj['box']['half_length_m'] > 0 and obj['box']['half_width_m'] > 0
        assert math.isfinite(obj['box']['yaw_local_rad'])
        for mode, sigma, mask in zip(modes, sigmas, obj['valid_mask']):
            assert len(mode) == len(sigma) == len(mask) == 10
            assert all(len(point) == 2 and all(math.isfinite(x) for x in point) for point in mode)
            assert all(x > 0. and math.isfinite(x) for x in sigma)
            assert all(mask)
        assert len(obj['current_position_m']) == 2
    # CARLA yaw=0: world forward=(1,0), right=(0,1).
    # An object 20 m ahead must be local [0,20], not [20,0] or [0,-20].
    origin, point = (100., 200.), (120., 200.)
    delta = [point[i] - origin[i] for i in range(2)]
    right, forward = (0., 1.), (1., 0.)
    local = [sum(delta[i] * axis[i] for i in range(2)) for axis in (right, forward)]
    assert local == [0., 20.]
    assert frame['objects'][0]['current_position_m'] == local
    print('Verified {} exact source files; illustrative input shapes/times/coordinates consistent.'.format(len(manifest['files'])))
    print('No recipient integration or native driving validation was performed by this check.')


if __name__ == '__main__':
    main()
