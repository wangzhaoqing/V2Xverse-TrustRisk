"""Shared three-level driving state, independent of benchmark scene names."""
import json
import importlib
import os
from pathlib import Path
from types import MethodType

import numpy as np

VERSION = 'COMMON_THREE_LEVEL_ENCOUNTER_V2'


class ClearanceLatch:
    def __init__(self):
        self.armed = False
        self.clear_since = None
        self.previous_time = None

    def update(self, now, raw, normal_safe, resolved):
        if self.previous_time is not None and not 0. <= now-self.previous_time <= .3:
            self.clear_since = None
        self.previous_time = now
        if raw >= 2:
            self.armed = True
        if self.armed and raw == 0 and normal_safe and resolved:
            if self.clear_since is None:
                self.clear_since = now
            if now-self.clear_since >= 3.-1e-6:
                self.armed = False
                self.clear_since = None
                return 0, 'interaction_finished_release', 3.
        else:
            self.clear_since = None
        elapsed = 0. if self.clear_since is None else now-self.clear_since
        if self.armed and raw < 2:
            return 2, 'l2_clearance_observation' if resolved else 'l2_interaction_pending', elapsed
        return raw, 'emergency' if raw == 3 else 'native_level', elapsed


def immediate(manager, selected, speed):
    """Use the executed action's danger, not the rejected nominal path's risk."""
    metrics = selected.metrics
    if metrics is None:
        return True
    for risk in getattr(metrics, 'actor_risks', []):
        if (getattr(risk, 'hard_relevant', False) and
                float(getattr(risk, 'collision_ttc', float('inf'))) <= .8):
            return True
    return bool(speed > .3 and not metrics.collision_free)


def install(agent):
    if os.environ.get('DIVERSITY_LEVEL_PERSISTENCE') != '1':
        return
    manager = agent.infer.trust_risk_decision[0]
    from native_geometry_reuse import install as install_geometry_reuse
    install_geometry_reuse(importlib.import_module(type(manager).__module__))
    if getattr(manager, '_round_three_level_installed', False):
        return
    from interaction_episode import InteractionEpisode
    episode = InteractionEpisode(json.loads(Path(os.environ['TRUSTRISK_NAV_ROUTE']).read_text())['route'])
    latch = ClearanceLatch()
    original = manager._base__make_result
    trace = Path(os.environ['DIVERSITY_TRIAL'])/'level_transitions.jsonl'
    classify = manager._classify_level

    def classify_three(*args, **kwargs):
        level, state, mode, reason = classify(*args, **kwargs)
        if level == 1:
            # An executable preferred cruise needs no warning-only slowdown.
            return 0, 'NORMAL', 'planner', 'l1_disabled_preferred_cruise'
        return level, state, mode, reason

    manager._classify_level = classify_three

    def commit(self, level, state, mode, reason, selected, baseline, candidates,
               safe_candidates, shadow_best, ego_speed):
        native = int(level)
        if level == 1:
            level = 0 if selected.metrics.preferred_safe and selected.moving else 2
            state = 'NORMAL' if level == 0 else 'REPLAN'
        urgent = immediate(self, selected, float(ego_speed))
        if level == 3 and not urgent and (selected.metrics.collision_free or ego_speed < .1):
            # The same physical braking action remains in force. Lack of a
            # forward path is L2 planning/waiting, not an emergency by itself.
            level, state = 2, 'REPLAN'
            reason = 'safe_wait_search:' + reason
        raw = int(level)
        now = float(self._current_timestamp)
        session = getattr(agent, '_l2_field_session', None)
        frame = dict(getattr(session, 'frame', None) or {})
        if not frame.get('field_built'):
            tracks = []
            for index, prediction in enumerate(self._physical_predictions or []):
                xy = np.asarray(prediction.positions, dtype=float)
                if xy.ndim == 3:
                    xy = xy[int(getattr(prediction, 'selected_mode', 0))]
                extent = getattr(prediction, 'metadata', {}).get('extent', [2., .9])
                if len(xy) >= 2:
                    tracks.append(dict(id=str(getattr(prediction, 'actor_id', index)),
                        source='fused', group='', xy=xy.tolist(), sigma=[.2]*len(xy), extent=list(extent)))
            reference = np.asarray(baseline.path.points, dtype=float)
            frame.update(tracks=tracks, reference=reference.tolist(),
                episode_observations_from_native_predictions=True)
        # Selecting a field path labels the final result L2. Do not feed that
        # ownership label back as fresh risk and keep the encounter alive
        # forever. Clearance uses the independent pre-field native evidence;
        # motion remains field-owned until observed resolution plus 3 seconds.
        field_normal = bool(frame.get('planner') == 'bounded_joint_field_v1'
            and frame.get('gate') == 'selected' and frame.get('native_normal_safe')
            and frame.get('original_level') == 0 and not urgent
            and mode == 'recommended_trajectory')
        if field_normal:
            raw = 0
        normal = bool(raw == 0 and (field_normal or
            (selected.metrics.preferred_safe and selected.metrics.collision_free)))
        transform = self._current_ego_actor.get_transform()
        pose = dict(x=transform.location.x, y=transform.location.y,
                    z=transform.location.z, yaw=transform.rotation.yaw)
        proof = episode.observe(raw, frame, pose, list(self._ego_extent()), True,
            float(ego_speed), float(self._dynamic_stop_distance(float(ego_speed))), normal)
        effective, transition, elapsed = latch.update(now, raw, normal, proof['resolved'])
        if transition == 'interaction_finished_release':
            episode.reset()
            state = 'NORMAL'
        if session is not None:
            session.active = bool(latch.armed)
        if effective != raw:
            state = 'REPLAN'
            reason = transition + ':' + reason
        result = original(effective, state, mode, reason, selected, baseline,
            candidates, safe_candidates, shadow_best, ego_speed)
        record = dict(version=VERSION, step=int(agent.step), now=now,
            raw_level=native, classified_level=raw, level=int(result.level),
            pre_field_level=frame.get('original_level'), continuous_field_owner=bool(field_normal),
            transition=transition, clear_seconds=elapsed, clear_required_seconds=3.,
            immediate_danger=urgent, interaction_episode=proof)
        result.temporal_state = record
        self._temporal_decision_status = record
        with trace.open('a') as stream:
            stream.write(json.dumps(record)+'\n')
        return result

    manager._base__make_result = MethodType(commit, manager)
    manager._round_three_level_installed = True
