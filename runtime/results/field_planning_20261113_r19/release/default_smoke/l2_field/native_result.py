from team_code.trustrisk.multilevel_decision import (LEVEL_REPLAN, LEVEL_TAKEOVER, STATE_REPLAN, STATE_TAKEOVER)


def _make_result(self, level, state, mode, reason, selected, baseline,
                 candidates, safe_candidates, shadow_best, ego_speed):
    if (self._follow_candidate is not None and not self._lane_change_execution_active()
            and not self._post_bypass_active and level < LEVEL_TAKEOVER
            and getattr(selected, 'command_speed',0.) < .3):
        selected = self._follow_candidate
        level, state, mode = LEVEL_REPLAN, STATE_REPLAN, 'follow'
        reason = 'fresh_safe_gap_follow_replaces_obsolete_stop'
    stop_requested = mode in ('hold','reserve_stop','controlled_stop','bypass_pause','emergency_brake')
    if stop_requested and not self._lane_change_execution_active() and not self._post_bypass_active:
        blocker = self._confirmed_blocker
        if blocker is not None and (level < LEVEL_TAKEOVER or ego_speed <= self.blocker_stopped_ego_speed):
            alternate, _, _ = self._choose_blocker_candidate(candidates, blocker,
                self._confirmed_blocker_diag, commit=True, update_confirmation=False)
            if alternate is not None and alternate.path.lane_change and alternate.metrics.admissible_safe:
                selected = alternate
                level, state, mode = LEVEL_REPLAN, STATE_REPLAN, 'lane_change'
                reason = 'fresh_legal_bypass_releases_stationary_hold'
                self.release_frames, self.release_signature = 0, None
                self._vru_intervention_actor_id = None
        if self._route_recovery is not None and not selected.path.lane_change:
            selected = self._route_recovery
            level, state, mode = LEVEL_REPLAN, STATE_REPLAN, 'route_recovery'
            reason = 'unsafe_nominal_path_use_connected_route'
    # Every branch, including locked bypass and post-bypass follow, passes
    # through this final arbitration. Historical ownership cannot exempt
    # an unsafe selected trajectory from current physical collision checks.
    selected = self._evaluate_candidate(selected, self._physical_predictions,
                                        self._current_ego_actor)
    if ((selected.moving and not selected.metrics.admissible_safe) or
            (not selected.moving and ego_speed > .3 and
             not selected.metrics.collision_free and mode != 'emergency_brake')):
        selected = self._emergency_stop_candidate(
            baseline.path.points, self._physical_predictions, self._current_ego_actor)
        level, state, mode = LEVEL_TAKEOVER, STATE_TAKEOVER, 'emergency_brake'
        reason = 'final_trajectory_rejected:' + reason
    field_plan = getattr(self, 'l2_field_plan', None)
    if level == LEVEL_REPLAN and field_plan is not None:
        proposal = field_plan(mode, reason, selected, baseline)
        if proposal is not None:
            alternative, new_mode, new_reason = proposal
            alternative = self._evaluate_candidate(alternative, self._physical_predictions,
                                                   self._current_ego_actor)
            if new_mode == 'emergency_brake':
                level, state = LEVEL_TAKEOVER, STATE_TAKEOVER
            if new_mode == 'emergency_brake' or alternative.metrics.admissible_safe:
                selected, mode, reason = alternative, new_mode, new_reason
                candidates = list(candidates) + [selected]
                if selected.metrics.admissible_safe:
                    safe_candidates = list(safe_candidates) + [selected]
    if mode in ('bypass_pause', 'hold', 'emergency_brake'):
        if self._paused_since is None:
            self._paused_since = self._motion_timestamp()
    else:
        self._paused_since = None
    result = self._base__make_result(
        level, state, mode, reason, selected, baseline, candidates,
        safe_candidates, shadow_best, ego_speed)
    result.command_speed = float(getattr(selected, 'command_speed', 0.0))
    result.planner_dt = self.planner_dt
    result.physical_execution = True
    result.lateral_authority = ('trustrisk' if selected.path.lane_change or selected.path.name != 'keep' else 'planner')
    result.brake_steer = self._nominal_steer if mode == 'emergency_brake' else None
    result.road_check = getattr(selected, 'road_check', {})
    self._last_final_reason = reason
    self._last_result = result
    return result
