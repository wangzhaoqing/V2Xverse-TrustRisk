"""Release L2 only on a continuous sequence of physically admissible L0 decisions."""
import json
import math
import os
from pathlib import Path
from types import MethodType


VERSION = 'L2_INTERACTION_EPISODE_V4'
CLEAR_SECONDS = 3.0
# Nominal decisions are 0.20 s apart; allow one extra 0.05 s simulator tick.
MAX_OBSERVATION_GAP = 0.25 + 1e-6


class ClearanceLatch:
    def __init__(self):
        self.armed = False
        self.clear_since = None
        self.previous_time = None

    def update(self, now, raw, verified_clear, interaction_resolved=False):
        if not math.isfinite(now) or raw not in (0, 1, 2, 3):
            raise ValueError('Invalid TrustRisk decision timestamp or level')
        if self.previous_time is not None:
            step = now - self.previous_time
            if step < 0. or step > MAX_OBSERVATION_GAP:
                self.clear_since = None
        self.previous_time = now
        if raw >= 2:
            self.armed = True
        if not self.armed or raw != 0 or not verified_clear or not interaction_resolved:
            self.clear_since = None
        elif self.clear_since is None:
            self.clear_since = now

        elapsed = 0. if self.clear_since is None else now - self.clear_since
        if self.armed and elapsed >= CLEAR_SECONDS - 1e-7:
            self.armed = False
            self.clear_since = None
            return 0, 'continuous_clear_release', elapsed
        if self.armed and raw < 2:
            return 2, ('l2_clearance_observation' if interaction_resolved else 'l2_interaction_pending'), elapsed
        return raw, ('emergency_preserved' if raw == 3 else 'native_level'), elapsed


def install(agent):
    if os.environ.get('DIVERSITY_LEVEL_PERSISTENCE') != '1':
        return
    manager = agent.infer.trust_risk_decision[0]
    if getattr(manager, '_temporal_decision_installed', False):
        return
    from interaction_episode import InteractionEpisode
    from safe_wait import urgent, certified_wait, WaitConfirmation
    from level_evidence import snapshot
    route=Path(os.environ['TRUSTRISK_NAV_ROUTE'])
    episode=InteractionEpisode(json.loads(route.read_text())['route'])
    wait_confirmation=WaitConfirmation()
    latch = ClearanceLatch()
    original = manager._base__make_result
    trace = Path(os.environ['DIVERSITY_TRIAL']) / 'level_transitions.jsonl'

    session = getattr(agent, '_l2_field_session', None)
    field_plan = getattr(manager, 'progressive_field_plan', None)
    holding_observation = False
    safe_wait_holding = False
    if session is None or field_plan is None:
        raise RuntimeError('Clearance V2 requires the P26 risk-field session')

    def plan(level, state, mode, reason, selected, baseline):
        nonlocal holding_observation, safe_wait_holding
        if holding_observation and level >= 3 and urgent(manager,baseline,selected,manager._current_ego_speed):
            # Only immediate physical danger cancels an already armed search.
            # A nonurgent native L3 still needs the unchanged full safety chain.
            session.active = False
            manager._progressive_path_owner = 'nominal_navigation'
            holding_observation = False
        return field_plan(level, state, mode, reason, selected, baseline)

    manager.progressive_field_plan = plan

    def commit(self, level, state, mode, reason, selected, baseline, candidates,
               safe_candidates, shadow_best, ego_speed):
        nonlocal holding_observation, safe_wait_holding
        raw = int(level)
        now = float(self._current_timestamp)
        frame = session.frame or {}
        handoff = frame.get('handoff') or {}
        certified_handoff = bool(frame.get('gate') == 'handoff' and frame.get('field_built')
                and handoff.get('step') == agent.step and handoff.get('alignment', {}).get('ok')
                and handoff.get('candidate') is not None)
        needs_handoff = latch.armed or holding_observation or frame.get('gate') == 'handoff'
        fresh = bool(getattr(session.streams, 'dual_fresh', False)
                     and session.batch == (int(agent.step), 2))
        normal_safe = bool(raw == 0 and fresh and (not needs_handoff or certified_handoff)
                           and self._baseline_l0_allowed(baseline)
                           and selected.metrics.admissible_safe and selected.metrics.collision_free
                           and not self._lane_change_execution_active() and not self._post_bypass_active)
        episode_input=None
        try:
            transform=self._current_ego_actor.get_transform()
            pose=dict(x=transform.location.x,y=transform.location.y,z=transform.location.z,yaw=transform.rotation.yaw)
            episode_input=dict(pose=pose,extent=list(self._ego_extent()),speed=float(ego_speed),
                stopping_distance=float(self._dynamic_stop_distance(float(ego_speed))))
            episode_proof=episode.observe(raw,frame,pose,episode_input['extent'],fresh,float(ego_speed),
                episode_input['stopping_distance'],normal_safe)
        except (AttributeError,ValueError,TypeError,KeyError,RuntimeError) as error:
            episode_proof=dict(resolved=False,reason='interaction_evidence_unavailable',error=str(error))
        eligible_wait=bool(raw>=2 and certified_wait(self,baseline,selected,frame,float(ego_speed),int(agent.step),fresh))
        confirmed_wait=wait_confirmation.update(now,eligible_wait)
        # A preceding certified L2 standstill also supplies continuity. Do not
        # insert a needless L3 pulse when the same safe waiting action persists.
        safe_wait_holding=bool(raw==3 and confirmed_wait)
        raw_for_latch=2 if safe_wait_holding else raw
        effective, transition, elapsed = latch.update(now, raw_for_latch, normal_safe,episode_proof['resolved'])
        if safe_wait_holding:transition='certified_safe_wait_replan'
        holding_observation = bool(transition in ('l2_clearance_observation','l2_interaction_pending','certified_safe_wait_replan'))
        if transition=='continuous_clear_release':episode.reset()
        if holding_observation:
            # The next simulation decision must enter the ordinary field search,
            # including after an emergency that produced no accepted field path.
            # Only a fresh certified handoff can start the clearance timer.
            session.active = True
            self._progressive_path_owner = 'continuous_contact_joint_planner'
        if effective != raw:
            state = 'HOLD' if safe_wait_holding else 'REPLAN'
            reason = transition + ':' + reason
        # The final safety arbitration already selected the executable trajectory.
        # Commit through the manager so the controller, tracker and HUD share one state.
        result = original(effective, state, mode, reason, selected, baseline,
                          candidates, safe_candidates, shadow_best, ego_speed)
        record = dict(version=VERSION, step=int(agent.step), now=now,
                      raw_level=raw, level=int(result.level), transition=transition,
                      clear_seconds=elapsed, clear_required_seconds=CLEAR_SECONDS,
                      normal_safe=normal_safe, dual_observation_current=fresh,
                      safe_stopped_hold=safe_wait_holding, interaction_episode=episode_proof,
                      certified_wait_eligible=eligible_wait, field_handoff_checked=certified_handoff,
                      evidence=snapshot(self,baseline,selected,frame,session,episode_input,mode),
                      field_handoff_held=bool(certified_handoff and holding_observation),
                      continuous_field_search_armed=holding_observation)
        result.temporal_state = record
        self._temporal_decision_status = record
        with trace.open('a') as file:
            file.write(json.dumps(record)+'\n')
        return result

    manager._base__make_result = MethodType(commit, manager)
    manager._temporal_decision_installed = True
