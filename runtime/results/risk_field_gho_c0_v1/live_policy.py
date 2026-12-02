"""Attach to a separate research agent. One ego + one fixed RSU per case."""
import importlib
import json
import math
import time
from pathlib import Path

import numpy as np
from team_code.month3_prediction_probe import Month3PredictionProbe, _TrackBank
from planning import LongitudinalPolicy
from risk_field import RiskCloud, Upload, axes


class SourceStreams:
    def __init__(self):
        self.trackers = {key: _TrackBank() for key in ('ego', 'rsu')}
        self.last_stamp = {}
        self.tracks = {}
        self.poses = []
        self.policy = LongitudinalPolicy()

    def update(self, infer, ego, roadside, now, ages):
        started = time.perf_counter()
        m = ego['measurements']
        self.origin = np.array([m['x'], m['y']])
        self.yaw = float(m['theta'] - math.pi / 2)
        self.poses = [(t, p, y) for t, p, y in self.poses if t > now - 1.]
        self.poses.append((now, self.origin, self.yaw))
        self.stamps = {}
        uploads = []
        for source, packet, stamp in [('ego', ego, now), ('rsu', roadside, now - ages[0] if ages else None)]:
            if packet is None or stamp is None or now-stamp > .65:
                continue
            self.stamps[source] = stamp
            if stamp > self.last_stamp.get(source, -math.inf) + 1e-6:
                # Pass only sensor fields to the detector. No actor lists, scene
                # identifiers, ground-truth boxes, or diagnostic associations.
                raw = {key: packet[key] for key in ('lidar', 'measurements', 'rgb_front',
                       'rgb_left', 'rgb_right', 'rgb_rear') if key in packet}
                result = Month3PredictionProbe._single_source_inference(
                    raw, infer.perception_dataloader, infer.perception_model, infer.device)
                detections = Month3PredictionProbe._detections(result, raw)
                # RSU can see our own car. Exclude its box by measured ego pose
                # at CAPTURE, without filtering nearby pedestrians or cyclists.
                t, pos, yaw = min(self.poses, key=lambda row: abs(row[0]-stamp))
                def belongs_to_ego(d):
                    if d['label'] != 0 or abs(t-stamp) > .06:
                        return False
                    x, y = (np.asarray(d['world_xy']) - pos).dot(axes(yaw))
                    return abs(x) <= 1.05 and abs(y) <= 2.45
                detections = [d for d in detections if d['world_xy'] is not None and not belongs_to_ego(d)]
                self.tracks[source] = self.trackers[source].update(detections, stamp, 1, .2)
                self.last_stamp[source] = stamp
            for r in self.tracks.get(source, []):
                uploads.append(Upload(source, r['track_id'], r['label'], self.last_stamp[source],
                                      r['age'], tuple(r['current_world_xy']),
                                      tuple(r['world_velocity_xy']), r['score']))
        self.cloud = RiskCloud(uploads)
        self.dual_fresh = len(self.stamps) == 2 and now-self.stamps['rsu'] <= .45
        self.sensor_ms = 1000 * (time.perf_counter() - started)


def install(agent, ego_data, rsu_data, now):
    import recovery_candidate
    if len(ego_data) != 1 or len(rsu_data) > 1:
        raise ValueError('Research cell requires one ego and at most one delivered RSU')
    if not hasattr(agent, '_risk_streams'):
        agent._risk_streams = SourceStreams()
        attach(agent, agent.infer.trust_risk_decision[0], agent._risk_streams)
    quality = recovery_candidate._quality
    if quality.get('step') != agent.step:
        raise ValueError('RSU timing and control step do not agree')
    agent._risk_streams.update(agent.infer, ego_data[0], rsu_data[0] if rsu_data else None,
                               now, quality.get('aoi_s', []))


def attach(agent, manager, streams):
    native = manager._make_result
    module = importlib.import_module(type(manager).__module__)
    trace = Path(__file__).with_name('risk_decisions.jsonl')
    def decide(level, state, mode, reason, selected, baseline, candidates,
               safe_candidates, shadow_best, ego_speed):
        start = time.perf_counter()
        now = float(manager._current_timestamp)
        options = [c for c in candidates if c.path.name in ('keep', 'keep_recovery')
                   and hasattr(c, 'execution_bounds')]
        field = streams.cloud.for_ego(now, streams.origin, streams.yaw,
                    [p for c in options for p in (c.waypoints, *c.execution_bounds)],
                    max([len(c.waypoints)*manager.planner_dt for c in options] or [2.]),
                    manager._dynamic_stop_distance(ego_speed))
        initial = selected
        initial_reason = reason
        initial_level = level
        # Protect the native emergency, blocker, side-VRU and lateral branches.
        ordinary = (reason == 'l2_safe_replan:non_blocker_keep_only' or
                    reason.startswith('REC_CAND_V5_confirmed_nominal_stall_recovery') or
                    (streams.policy.holding and reason == 'l0_safe_planner_owned'))
        scores = []
        action = 'native_protected'
        if ordinary and level <= 2 and not manager._lane_change_execution_active() and not manager._post_bypass_active:
            for c in options:
                if (not c.metrics.admissible_safe or not c.path.legal or not c.road_check.get('ok')
                        or c.endpoint_overrun or (selected.metrics.preferred_safe and not c.metrics.preferred_safe)
                        or (c.path.name == 'keep_recovery' and c is not selected)
                        or (c.profile.kind != 'stop' and not any(c is s for s in safe_candidates) and c is not selected)):
                    continue
                if not all(module.validate_road(manager, b, manager._current_ego_actor)['ok'] for b in c.execution_bounds):
                    continue
                scores.append((c, *field.evaluate(c, manager.planner_dt, manager._ego_extent())))
            selected, action = streams.policy.choose(now, streams.dual_fresh, ego_speed, selected, scores)
            if selected is not initial or action in ('hold_wait', 'hold', 'yield_stop', 'restart'):
                mode = ('hold' if ego_speed <= .15 else 'controlled_stop') if selected.profile.kind == 'stop' else 'recommended_trajectory'
                level, state, reason = module.LEVEL_REPLAN, module.STATE_REPLAN, 'risk_field_' + action
        else:
            streams.policy.gate.update(now, False)
            # A new safety owner takes control; do not revive an obsolete hold.
            streams.policy.holding = False
        policy_ms = 1000 * (time.perf_counter()-start)
        result = native(level, state, mode, reason, selected, baseline, candidates,
                        safe_candidates, shadow_best, ego_speed)
        if result.selected is not selected:
            streams.policy.holding = False
        row = dict(step=agent.step, now=now, stamps=streams.stamps, dual_fresh=streams.dual_fresh,
                   modes=field.modes, uploaded=len(streams.cloud.uploads), sensor_ms=streams.sensor_ms,
                   policy_ms=policy_ms, initial=initial.name, initial_level=initial_level,
                   initial_reason=initial_reason, action=action, scored=[
                       [c.name, integral, peak] for c, integral, peak in scores],
                   proposed=selected.name, final=result.selected.name, final_reason=result.reason,
                   level=int(result.level), mode=result.control_mode, speed=float(result.command_speed),
                   clear_count=streams.policy.gate.count)
        with trace.open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False)+'\n')
        return result
    manager._make_result = decide
