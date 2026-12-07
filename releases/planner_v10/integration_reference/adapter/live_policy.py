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
from single_source import SingleSource


class SourceStreams:
    def __init__(self):
        self.trackers = {key: _TrackBank() for key in ('ego', 'rsu')}
        self.last_stamp = {}
        self.tracks = {}
        self.boxes = {}
        self.poses = []
        self.policy = LongitudinalPolicy()
        self.detector = SingleSource()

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
            if (packet is None or stamp is None or not np.isfinite(stamp)
                    or not -1e-6 <= now-stamp <= .65
                    or stamp < self.last_stamp.get(source, -math.inf) - 1e-6):
                continue
            self.stamps[source] = stamp
            if stamp > self.last_stamp.get(source, -math.inf) + 1e-6:
                # Pass only sensor fields to the detector. No actor lists, scene
                # identifiers, ground-truth boxes, or diagnostic associations.
                raw = {key: packet[key] for key in ('lidar', 'measurements', 'rgb_front',
                       'rgb_left', 'rgb_right', 'rgb_rear') if key in packet}
                result = self.detector.infer(source,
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
                # A freshly updated track is at its assigned detector center.
                # Fit the observed rectangle in LiDAR [forward,right] axes.
                by_center = {(d['label'], tuple(d['world_xy'])): d for d in detections}
                boxes = {}
                for r in self.tracks[source]:
                    tid = r['track_id']
                    box = self.boxes.get(source, {}).get(tid, ())
                    detection = by_center.get((r['label'], tuple(r['current_world_xy'])))
                    if detection is not None:
                        points = np.array(detection['box_local_forward_right'])[:4, :2]
                        centered = points - points.mean(axis=0)
                        _, directions = np.linalg.eigh(centered.T.dot(centered))
                        length_axis = directions[:, -1]
                        length, width = .5 * np.ptp(centered.dot(directions[:, ::-1]), axis=0)
                        heading = packet['measurements']['theta'] - math.pi/2 + math.atan2(*length_axis[::-1])
                        if .05 < width <= length < 12.:
                            box = (float(length), float(width), float(heading))
                    boxes[tid] = box
                self.boxes[source] = boxes
                self.last_stamp[source] = stamp
            for r in self.tracks.get(source, []):
                uploads.append(Upload(source, r['track_id'], r['label'], self.last_stamp[source],
                                      r['age'], tuple(r['current_world_xy']),
                                      tuple(r['world_velocity_xy']), r['score'],
                                      self.boxes[source][r['track_id']], r['hits'], self.trackers[source].velocity_momentum))
        self.cloud = RiskCloud(uploads)
        self.dual_fresh = len(self.stamps) == 2 and now-self.stamps['rsu'] <= .45
        self.sensor_ms = 1000 * (time.perf_counter() - started)


def install(agent, ego_data, rsu_data, now, lidar_frame, world_frame):
    import recovery_candidate
    if int(lidar_frame) != int(world_frame):
        raise ValueError('Expected the current synchronous ego LiDAR frame')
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


def eligible(c, selected, safe_candidates):
    if c.path.name not in ('keep', 'keep_recovery') or c.path.lane_change or not c.path.legal:
        return False
    if not c.metrics.admissible_safe or not c.road_check.get('ok') or c.endpoint_overrun:
        return False
    if selected.metrics.preferred_safe and not c.metrics.preferred_safe:
        return False
    if c.path.name == 'keep_recovery' and c is not selected:
        return False
    return (c is selected or c.profile.name == 'risk_restart_0p8' or c.profile.kind == 'stop'
            or any(c is admitted for admitted in safe_candidates))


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
        ordinary = reason in ('l0_safe_planner_owned', 'l1_side_vru_warning_only',
                              'l2_safe_replan:non_blocker_keep_only',
                              'REC_CAND_V5_confirmed_nominal_stall_recovery')
        scores = []
        action = 'native_protected'
        nominal_peak = 0.
        recovery_contact = None
        clear_corridors = []
        if ordinary and level <= 2 and not manager._lane_change_execution_active() and not manager._post_bypass_active:
            extent = manager._ego_extent()
            selected_score = field.evaluate(selected, manager.planner_dt, extent)
            nominal_peak = selected_score[1]
            # Query the original trajectory even in L0. Only enumerate/map-check
            # alternatives when the field signals a conflict or owns a recovery.
            owned = streams.policy.phase != 'driving'
            review = owned or (nominal_peak >= (.45 if level == 0 else .18))
            confirmed = initial.path.name == 'keep_recovery'
            if confirmed:
                # The native recovery gate has already established a safe, route-
                # connected restart. A negligible planner speed is not a useful
                # substitute. Keep it unless the additional field predicts body
                # overlap. A true conflict must request an explicit checked stop.
                recovery_contact = bool(field.evaluate(initial, manager.planner_dt, extent, contact_only=True)[1])
                review = owned or recovery_contact
            if owned:
                profile = module.MotionProfile('risk_restart_0p8', 'cruise', 1., comfort_cost=.5)
                profile.speed_cap = .8
                restart = manager._combine_path_profile(baseline.path, profile)
                manager._evaluate_candidate(restart, manager._physical_predictions, manager._current_ego_actor)
                manager._candidate_cost(restart)
                options.append(restart)
            if review:
                for c in options:
                    if not eligible(c, selected, safe_candidates):
                        continue
                    if not all(module.validate_road(manager, b, manager._current_ego_actor)['ok'] for b in c.execution_bounds):
                        continue
                    value = selected_score if c is selected else field.evaluate(c, manager.planner_dt, extent)
                    scores.append((c, *value))
                if confirmed and recovery_contact:
                    stops = [c for c, _, _ in scores if c.profile.kind == 'stop'
                             and not field.evaluate(c, manager.planner_dt, extent, contact_only=True)[1]]
                    selected = stops[0] if stops else None
                    streams.policy.phase = 'holding'
                    streams.policy.clear.update(now, False)
                    action = 'yield_stop' if selected is not None else 'no_safe_hold'
                else:
                    if streams.dual_fresh:
                        clear_corridors = [c for c, _, _ in scores if
                                           field.slow_corridor_clear(c, manager.planner_dt, extent)]
                    selected, action = streams.policy.choose(now, streams.dual_fresh, ego_speed, selected,
                                                            scores, clear_corridors)
            else:
                action = 'confirmed_recovery' if confirmed else 'monitor'
            if selected is None:
                selected = manager._emergency_stop_candidate(baseline.path.points, manager._physical_predictions,
                                                              manager._current_ego_actor)
                level, state, mode, reason = module.LEVEL_TAKEOVER, module.STATE_TAKEOVER, 'emergency_brake', 'risk_field_no_safe_hold'
                streams.policy.reset()
            elif selected is not initial or action in ('hold_wait', 'hold', 'yield_stop', 'restart', 'restart_track'):
                mode = ('hold' if ego_speed <= .15 else 'controlled_stop') if selected.profile.kind == 'stop' else 'recommended_trajectory'
                level, state, reason = module.LEVEL_REPLAN, module.STATE_REPLAN, 'risk_field_' + action
                if not any(selected is c for c in candidates):
                    candidates = list(candidates) + [selected]
                if not any(selected is c for c in safe_candidates):
                    safe_candidates = list(safe_candidates) + [selected]
            elif level == 0 and nominal_peak >= .18:
                level, state, mode, reason = module.LEVEL_WARNING, module.STATE_WARNING, 'warning_only', 'risk_field_nominal_warning'
        else:
            # A native emergency, committed bypass or blocker branch has its own
            # control and release conditions and cancels any previous field hold.
            streams.policy.reset()
        policy_ms = 1000 * (time.perf_counter()-start)
        result = native(level, state, mode, reason, selected, baseline, candidates,
                        safe_candidates, shadow_best, ego_speed)
        if result.selected is not selected:
            streams.policy.reset()
        row = dict(step=agent.step, now=now, stamps=streams.stamps, dual_fresh=streams.dual_fresh,
                   modes=field.modes, uploaded=len(streams.cloud.uploads), sensor_ms=streams.sensor_ms,
                   policy_ms=policy_ms, initial=initial.name, initial_level=initial_level,
                   initial_reason=initial_reason, action=action, scored=[
                       [c.name, integral, peak] for c, integral, peak in scores],
                   proposed=selected.name, final=result.selected.name, final_reason=result.reason,
                   level=int(result.level), mode=result.control_mode, speed=float(result.command_speed),
                   clear_corridors=[c.name for c in clear_corridors], recovery_contact=recovery_contact, nominal_peak=nominal_peak, phase=streams.policy.phase, clear_count=streams.policy.clear.count)
        with trace.open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False)+'\n')
        return result
    manager._make_result = decide
