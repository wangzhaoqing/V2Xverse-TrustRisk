"""Opt-in temporal decision state; never weakens the trajectory certificate.

Installed at the final result commit, after native/field safety arbitration.
The raw final level is retained in every trace, separately from the executed
state. A safe stopped hold can return control to the L2 planning state; actual
emergencies, rejected trajectories and moving emergency stops remain L3.
"""
import json
import math
import os
from pathlib import Path
from types import MethodType

VERSION = 'TEMPORAL_DECISION_V1'


class Persistence:
    def __init__(self, clear_seconds=3., hold_seconds=.6):
        self.clear_seconds = float(clear_seconds)
        self.hold_seconds = float(hold_seconds)
        self.active = False
        self.clear_since = None
        self.hold_since = None
        self.previous_time = None

    def update(self, now, raw_level, normal_safe, stopped_safe):
        now = float(now)
        if not math.isfinite(now):
            raise ValueError('Decision persistence requires finite simulation time')
        if self.previous_time is not None and now < self.previous_time:
            self.clear_since = self.hold_since = None
        self.previous_time = now
        if raw_level >= 2:
            self.active = True
            self.clear_since = None
        if raw_level == 3 and stopped_safe:
            if self.hold_since is None:
                self.hold_since = now
            if now - self.hold_since >= self.hold_seconds - 1e-8:
                return 2, 'certified_stopped_l2_wait'
        else:
            self.hold_since = None
        if raw_level == 3:
            return 3, 'emergency_preserved'
        if self.active and raw_level < 2:
            if raw_level == 0 and normal_safe:
                if self.clear_since is None:
                    self.clear_since = now
                if now - self.clear_since >= self.clear_seconds - 1e-8:
                    self.active = False
                    self.clear_since = None
                    return 0, 'continuous_clear_release'
            else:
                self.clear_since = None
            return 2, 'l2_clearance_observation'
        return raw_level, 'native_level'


def stopped_hold_safe(manager, selected, baseline, speed, reason):
    """Only a zero-speed, currently admissible physical hold may leave L3."""
    forbidden = ('final_trajectory_rejected', 'progressive_no_certified_motion',
                 'front_immediate_emergency', 'ghost_vru_direct_l3',
                 'ghost_vru_l2_deadline_l3')
    if any(token in reason for token in forbidden):
        return False
    metrics = selected.metrics
    return bool(
        speed <= .1 and not selected.moving and selected.command_speed <= .01
        and metrics.admissible_safe and metrics.collision_free
        and not manager._lane_change_execution_active()
        and not manager._post_bypass_active
        and not manager._immediate_takeover_needed(baseline, speed))


def install(agent):
    if os.environ.get('DIVERSITY_LEVEL_PERSISTENCE') != '1':
        return
    manager = agent.infer.trust_risk_decision[0]
    if getattr(manager, '_temporal_decision_installed', False):
        return
    manager._temporal_decision_installed = True
    temporal = Persistence()
    original = manager._base__make_result

    def commit(self, level, state, mode, reason, selected, baseline,
               candidates, safe_candidates, shadow_best, ego_speed):
        raw_level = int(level)
        safe_hold = raw_level == 3 and stopped_hold_safe(
            self, selected, baseline, ego_speed, reason)
        normal_safe = bool(raw_level == 0 and self._baseline_l0_allowed(baseline)
            and selected.metrics.admissible_safe
            and not self._lane_change_execution_active() and not self._post_bypass_active)
        level, transition = temporal.update(self._current_timestamp, raw_level,
                                            normal_safe, safe_hold)
        if level != raw_level:
            state = 'REPLAN'
            if raw_level == 3:
                # Physical zero-speed execution still produces full brake;
                # normal L2 candidate search resumes on the next decision.
                mode = 'controlled_stop'
            reason = transition + ':' + reason
        result = original(level, state, mode, reason, selected, baseline,
                          candidates, safe_candidates, shadow_best, ego_speed)
        status = dict(version=VERSION, raw_level=raw_level, level=int(level),
            transition=transition, now=float(self._current_timestamp),
            clear_seconds=0. if temporal.clear_since is None else
                float(self._current_timestamp-temporal.clear_since),
            clear_required_seconds=temporal.clear_seconds, safe_stopped_hold=bool(safe_hold))
        result.temporal_state = status
        self._temporal_decision_status = status
        with (Path(os.environ['DIVERSITY_TRIAL'])/'level_transitions.jsonl').open('a') as stream:
            stream.write(json.dumps(status)+'\n')
        return result

    manager._base__make_result = MethodType(commit, manager)
