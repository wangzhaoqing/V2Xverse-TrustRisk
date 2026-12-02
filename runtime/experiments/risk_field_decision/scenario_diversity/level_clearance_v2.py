"""Release L2 only on a continuous sequence of physically admissible L0 decisions."""
import json
import math
import os
from pathlib import Path
from types import MethodType


VERSION = 'L2_CERTIFIED_CLEAR_V2'
CLEAR_SECONDS = 3.0
# Nominal decisions are 0.20 s apart; allow one extra 0.05 s simulator tick.
MAX_OBSERVATION_GAP = 0.25 + 1e-6


class ClearanceLatch:
    def __init__(self):
        self.armed = False
        self.clear_since = None
        self.previous_time = None

    def update(self, now, raw, verified_clear):
        if not math.isfinite(now) or raw not in (0, 1, 2, 3):
            raise ValueError('Invalid TrustRisk decision timestamp or level')
        if self.previous_time is not None:
            step = now - self.previous_time
            if step < 0. or step > MAX_OBSERVATION_GAP:
                self.clear_since = None
        self.previous_time = now
        if raw >= 2:
            self.armed = True
        if not self.armed or raw != 0 or not verified_clear:
            self.clear_since = None
        elif self.clear_since is None:
            self.clear_since = now

        elapsed = 0. if self.clear_since is None else now - self.clear_since
        if self.armed and elapsed >= CLEAR_SECONDS - 1e-7:
            self.armed = False
            self.clear_since = None
            return 0, 'continuous_clear_release', elapsed
        if self.armed and raw < 2:
            return 2, 'l2_clearance_observation', elapsed
        return raw, ('emergency_preserved' if raw == 3 else 'native_level'), elapsed


def install(agent):
    if os.environ.get('DIVERSITY_LEVEL_PERSISTENCE') != '1':
        return
    manager = agent.infer.trust_risk_decision[0]
    if getattr(manager, '_temporal_decision_installed', False):
        return
    latch = ClearanceLatch()
    original = manager._base__make_result
    trace = Path(os.environ['DIVERSITY_TRIAL']) / 'level_transitions.jsonl'

    session = getattr(agent, '_l2_field_session', None)
    field_plan = getattr(manager, 'progressive_field_plan', None)
    holding_handoff = False
    if session is None or field_plan is None:
        raise RuntimeError('Clearance V2 requires the P26 risk-field session')

    def plan(level, state, mode, reason, selected, baseline):
        nonlocal holding_handoff
        if holding_handoff and level >= 3:
            # The observation period must never turn a new native emergency
            # into an opportunity to select a moving field alternative.
            session.active = False
            manager._progressive_path_owner = 'nominal_navigation'
            holding_handoff = False
        return field_plan(level, state, mode, reason, selected, baseline)

    manager.progressive_field_plan = plan

    def commit(self, level, state, mode, reason, selected, baseline, candidates,
               safe_candidates, shadow_best, ego_speed):
        nonlocal holding_handoff
        raw = int(level)
        now = float(self._current_timestamp)
        frame = session.frame or {}
        handoff = frame.get('handoff') or {}
        certified_handoff = bool(frame.get('gate') == 'handoff' and frame.get('field_built')
                and handoff.get('step') == agent.step and handoff.get('alignment', {}).get('ok')
                and handoff.get('candidate') is not None)
        needs_handoff = holding_handoff or frame.get('gate') == 'handoff'
        fresh = bool(getattr(session.streams, 'dual_fresh', False)
                     and session.batch == (int(agent.step), 2))
        normal_safe = bool(raw == 0 and fresh and (not needs_handoff or certified_handoff)
                           and self._baseline_l0_allowed(baseline)
                           and selected.metrics.admissible_safe and selected.metrics.collision_free
                           and not self._lane_change_execution_active() and not self._post_bypass_active)
        effective, transition, elapsed = latch.update(now, raw, normal_safe)
        holding_handoff = bool(certified_handoff and transition == 'l2_clearance_observation')
        if holding_handoff:
            # joint_plan has certified the nominal trajectory AND braking and
            # provisionally returned ownership. Re-arm its ordinary certificate
            # path for next frame, without using yesterday's certificate.
            session.active = True
            self._progressive_path_owner = 'continuous_contact_joint_planner'
        if effective != raw:
            state = 'REPLAN'
            reason = transition + ':' + reason
        # The final safety arbitration already selected the executable trajectory.
        # Commit through the manager so the controller, tracker and HUD share one state.
        result = original(effective, state, mode, reason, selected, baseline,
                          candidates, safe_candidates, shadow_best, ego_speed)
        record = dict(version=VERSION, step=int(agent.step), now=now,
                      raw_level=raw, level=int(result.level), transition=transition,
                      clear_seconds=elapsed, clear_required_seconds=CLEAR_SECONDS,
                      normal_safe=normal_safe, dual_observation_current=fresh,
                      safe_stopped_hold=False, field_handoff_checked=certified_handoff,
                      field_handoff_held=holding_handoff)
        result.temporal_state = record
        self._temporal_decision_status = record
        with trace.open('a') as file:
            file.write(json.dumps(record)+'\n')
        return result

    manager._base__make_result = MethodType(commit, manager)
    manager._temporal_decision_installed = True
