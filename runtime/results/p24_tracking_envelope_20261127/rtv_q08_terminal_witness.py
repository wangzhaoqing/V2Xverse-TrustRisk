"""Summarize archived P24 geometry and rejection evidence without CARLA ticks."""

from collections import Counter
import json
from math import hypot
from pathlib import Path
import re
from subprocess import check_output


HERE = Path(__file__).resolve().parent


def scene_samples(folder, condition):
    with (folder / f'M2_{condition}_scene.jsonl').open() as source:
        return [json.loads(line) for line in source]


def sample_at_station(rows, station):
    row = min(rows, key=lambda item: abs(item['ego_s'] - station))
    if abs(row['ego_s'] - station) > .2:
        return None
    return {
        'frame': row['frame'],
        'station_m': row['ego_s'],
        'cross_track_m': row['ego_error_m'],
        'speed_mps': row['ego']['speed'],
        'target_path_completed': row['target_path_completed'],
    }


def moving_witnesses(path):
    selected_steps = {512, 524, 540, 556, 580, 596}
    observations = []
    with path.open('rb') as source:
        for line in source:
            match = re.search(rb'"step":(\d+),"now":', line[-1024:])
            if not match:
                match = re.search(rb'"step":(\d+),"now":', line)
            if not match:
                continue
            step = int(match.group(1))
            if step > max(selected_steps):
                break
            if step not in selected_steps:
                continue
            frame = json.loads(line)
            core_safe = [
                {'shift_m': item['shift'], 'cost': item['cost'], 'path': item['path'],
                 'preview_passed': item.get('control_preview', {}).get('ok'),
                 'selected': item['gate'] == 'accepted'}
                for item in frame['candidates']
                if item['gate'] in ('accepted', 'certified')
            ]
            observations.append({
                'step': step,
                'gate': frame['gate'],
                'original_level': frame['original_level'],
                'nominal_alignment': frame.get('nominal_alignment'),
                'field_track_count': len(frame['tracks']),
                'certified_options': core_safe,
            })
    return observations


def main():
    folder = HERE / 'cells/RTV_Q08/C1/P24_attempt_1'
    endpoint = json.loads((folder / 'M2_C1_scene_end.json').read_text())
    final = endpoint['final_scene']
    field = json.loads(check_output(['tail', '-n', '1', str(folder / 'field_frames.jsonl')]))
    published_gate = field['control_preview_selection']
    gates = Counter(item['gate'] for item in field['candidates'])
    assert sum(gates.values()) == published_gate['core_evaluated_count']
    assert published_gate['core_safe_count'] == 0
    assert final['target_path_completed'] and not endpoint['collision_events']
    assert final['ego']['speed'] < .001
    audit = (folder / 'evaluator_audit.log').read_text()
    route_result = re.search(r'RouteCompletionTest.*?([0-9]+\.[0-9]+) %', audit)
    assert route_result and 'AgentBlockedTest' in audit

    stations = [62, 64, 66, 68, 70, 72]
    comparison = {}
    for condition in ('C0', 'C1'):
        run = folder.parents[1] / condition / 'P24_attempt_1'
        rows = scene_samples(run, condition)
        comparison[condition] = [sample_at_station(rows, station) for station in stations]
    ego, target = final['ego'], final['target']
    result = {
        'scope': 'Archived failure diagnosis. Native acceptance is determined by the separate audit.',
        'case': 'RTV_Q08',
        'condition': 'C1',
        'native_route_completion_pct': float(route_result.group(1)),
        'native_collision_events': endpoint['collision_events'],
        'sampled_stop_test_failed': bool(re.search(r'RunningStopTest.*?FAILURE', audit)),
        'terminal_frame': final['frame'],
        'terminal_policy_step': field['step'],
        'terminal_gate': field['gate'],
        'terminal_gate_reason': field['reason'],
        'terminal_ego_speed_mps': ego['speed'],
        'target_path_completed': final['target_path_completed'],
        'target_distance_m': hypot(ego['x']-target['x'], ego['y']-target['y']),
        'nominal_alignment': field['nominal_alignment'],
        'moving_candidate_gates': dict(gates),
        'moving_physical_body_rejections': sum(
            item.get('rejection', {}).get('reason') == 'physical_body_rejected'
            for item in field['candidates']
        ),
        'route_progress_samples': dict(stations_m=stations, conditions=comparison),
        'upstream_motion_witnesses': moving_witnesses(folder / 'field_frames.jsonl'),
    }
    path = HERE / 'rtv_q08_terminal_witness.json'
    path.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
