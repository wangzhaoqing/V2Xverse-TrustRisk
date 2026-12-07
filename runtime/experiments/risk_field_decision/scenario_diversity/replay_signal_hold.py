"""Diagnose the final consecutive native L3 segment using the trial's frozen manager."""
import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import carla
import numpy as np


def rows(path):
    with path.open() as src:
        for line in src:
            yield json.loads(line)


def keyed(path, first, key=lambda row: row['step']):
    return {key(row): row for row in rows(path) if key(row) >= first}


def finite(value):
    return float(value) if math.isfinite(value) else None


def describe(candidate):
    m = candidate.metrics
    a = m.global_critical_actor
    return dict(name=candidate.name, moving=candidate.moving, speed=candidate.command_speed,
                admissible=m.admissible_safe, preferred=m.preferred_safe,
                collision_free=m.collision_free, hard_violations=m.hard_violation_count,
                hard_gap=finite(m.hard_min_clearance), hard_ttc=finite(m.hard_admissible_ttc),
                risk=m.hard_max_risk, global_gap=finite(m.global_min_clearance),
                road_ok=candidate.road_check.get('ok'), road_enforced=candidate.road_check.get('enforced'),
                geometry_rejected=bool(getattr(candidate, 'geometry_rejected', False)),
                endpoint_overrun=bool(getattr(candidate, 'endpoint_overrun', False)),
                actor_id=a.actor_id, region=a.region, actor_gap=finite(a.min_clearance))


def rear_geometry_probe(manager, replay, sense, frame, transform, trial):
    """Geometry counterfactual only. No changes to the replay manager or native outputs."""
    sys.path.insert(0, str(trial))
    from l2_field.field import oriented_extent
    track_id = replay.selected.metrics.global_critical_actor.actor_id
    pred = next(p for p in manager._physical_predictions if p.track_id == track_id)
    state = sense['tracker_state'][str(track_id)]
    # Use the same public coordinate conversion as the actual fused field.
    polygon = manager._world_to_local(state['world_polygon'], transform)
    measured, yaw = oriented_extent(polygon)
    default, _ = manager._extent(pred)
    bounded = np.maximum(default, measured)
    sigma = float(np.max(pred.sigma))
    risk_pad = manager.uncertainty_inflation * manager._prediction_uncertainty(pred)
    probes = {}
    # Keep at least the full class dimensions. A disk-enclosing square additionally
    # contains every orientation. All values are present for sensitivity analysis.
    radius = float(np.linalg.norm(bounded))
    tracking = frame['tracking']['bound_m']
    for label, extent, heading in (
            ('frozen_shape', default, 0.),
            ('measured_heading_and_class_dimensions', bounded, yaw),
            ('all_headings_enclosure', (radius,radius), 0.)):
        probe = replace(pred, metadata=dict(pred.metadata,half_length=float(extent[0]),
                                            half_width=float(extent[1]),yaw_local=heading))
        points = manager._prediction_positions(probe)
        current, _ = manager._current_position(probe, points, manager._current_ego_actor)
        envelope = []
        for c in replay.candidates:
            ts, gaps, _, _ = manager._physical_clearances(c, probe, current)
            stricter = gaps + risk_pad - sigma - tracking
            envelope.append(dict(name=c.name, start=float(gaps[0]), end=float(gaps[-1]),
                min_native_margin_m=float(np.min(gaps)),
                min_peak_1sigma_with_tracking_m=float(np.min(stricter)),
                min_step_delta_m=float(np.min(np.diff(gaps))),
                minimum_at_s=float(ts[np.argmin(gaps)])))
        probes[label]=envelope
    return dict(actor=track_id, hits=state['hits'], score=state['score'],
        measured_half_extents_m=measured, default_half_extents_m=default,
        measured_local_yaw_deg=math.degrees(yaw), shape_source='same tracked world polygon as archived fused field',
        native_inflation_m=risk_pad, peak_forecast_sigma_m=sigma, tracking_bound_m=tracking,
        native_min_admissible_m=manager.admissible_clearance,
        sensitivity=probes, scope='Counterfactual shape sensitivity of the frozen candidate envelopes. '
        'The 1-sigma sensitivity is not a calibrated collision guarantee. Full prefix/backup '
        'and static occupancy are not certified in this inactive terminal field; cannot authorize release.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    trial = args.trial.resolve()
    frozen = trial/'native_results/scripts/simulation/leaderboard'
    sys.path.insert(0, str(frozen))
    from team_code.trustrisk import multilevel_decision as native
    from team_code.trustrisk.types import TrajectoryPrediction

    raw_decisions = [r for r in rows(trial/'M2_C0_recovery_candidate.jsonl')
                     if r.get('kind') == 'DECISION']
    last_clear_index = max(i for i, r in enumerate(raw_decisions) if r['level'] != 3)
    first = raw_decisions[last_clear_index + 1]['step']
    fields = keyed(trial/'field_frames.jsonl', first)
    telemetry = keyed(trial/'M2_C0_perception.jsonl', first, lambda r: r['context']['step'])
    nav = keyed(trial/'M2_C0_navigation_control.jsonl', first)
    control = keyed(trial/'M2_C0_speed_audit.jsonl', first)
    road = carla.Map('Town05', (trial/'Town05_geometry.xodr').read_text())
    manager = native.MultiLevelDecisionManager(dict(mode='perception', decision_dt=.2, planner_dt=.2,
                                                  prediction_dt=.2, prediction_start_at_zero=0,
                                                  max_speed=8.))
    if manager.runtime_mode != 'perception':
        raise ValueError('Expected archived perception mode')
    results = []
    for observed in raw_decisions[last_clear_index + 1:]:
        step = observed['step']
        c, steer, frame, sense = control[step], nav[step], fields[step], telemetry[step]
        pose = sense['context']['ego_pose']
        transform = carla.Transform(carla.Location(x=pose['x'], y=pose['y'], z=pose['z']),
                                    carla.Rotation(yaw=pose['yaw'], pitch=pose['pitch'], roll=pose['roll']))
        extent = frame['physical_ego_extent']
        ego = SimpleNamespace(get_transform=lambda:transform, get_location=lambda:transform.location,
            get_world=lambda:SimpleNamespace(get_map=lambda:road),
            bounding_box=carla.BoundingBox(carla.Location(),carla.Vector3D(extent[0],extent[1],.75)))
        preds = [TrajectoryPrediction(**p) for p in sense['predictions']]
        replay = manager.step(np.asarray(c['raw_planner_waypoints'], dtype=np.float32),
                              preds, c['ego_speed'], timestamp=sense['timestamp'], ego_actor=ego,
                              nominal_steer=steer['nominal_steer'], nominal_curvature=steer['executable_nominal_curvature'],
                              planner_target=c['input_target'])
        manager.record_applied_control(**c['returned_control'])
        results.append(dict(step=step, now=sense['timestamp'], observed_reason=observed['reason'],
            observed_level=observed['level'], field_active=frame['active_owned'], replay_level=replay.level,
            replay_reason=replay.reason, release_frames=replay.release_safe_frames,
            moving_admissible=replay.safe_moving_count, shadow=replay.shadow_best.name if replay.shadow_best else None,
            selected=describe(replay.selected), candidates=[describe(candidate) for candidate in replay.candidates]))
    summary = dict(frames=len(results), identical_level_and_reason=sum(
        r['replay_level']==r['observed_level'] and r['replay_reason']==r['observed_reason'] for r in results),
        maximum_safe_moving_count=max(r['moving_admissible'] for r in results),
        maximum_release_counter=max(r['release_frames'] for r in results),
        native_manager_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
        scope='Direct archived base-manager .step replay on recorded nominal, predictions, ego pose and public map, '
              'starting from NORMAL as logged preceding first terminal L3. '
              'Does not recreate field or other wrappers. Original field state and decision compared independently per step.',
        reason_counts=dict(Counter(r['replay_reason'] for r in results)))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    probe = rear_geometry_probe(manager,replay,sense,frame,transform,trial)
    args.output.write_text(json.dumps(dict(summary=summary,steps=results,terminal_geometry=probe),indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary))
    print(json.dumps(results[-1],indent=2)[:5000])


if __name__ == '__main__':
    main()
