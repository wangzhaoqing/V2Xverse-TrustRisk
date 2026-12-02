from team_code.trustrisk.multilevel_decision import LEVEL_REPLAN, LEVEL_TAKEOVER, STATE_REPLAN, STATE_TAKEOVER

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
    field_contact_authority = False
    planner = getattr(self, 'progressive_field_plan', None)
    if planner is not None:
        proposal = planner(level, state, mode, reason, selected, baseline)
        if proposal is not None:
            alternative, new_mode, new_reason = proposal
            certificate = getattr(alternative, '_progressive_certificate', None)
            if (certificate is None or not certificate.get('ok')
                    or certificate.get('timestamp') != self._current_timestamp
                    or certificate.get('contract') != 'field_continuous_collision_v1'):
                raise RuntimeError('Invalid current progressive contact authority')
            selected, mode, reason = alternative, new_mode, new_reason
            level, state = LEVEL_REPLAN, STATE_REPLAN
            candidates = list(candidates) + [selected]
            field_contact_authority = True
        elif getattr(self, '_progressive_must_stop', False):
            selected = getattr(self, '_progressive_emergency_candidate', None)
            if selected is None:
                selected = self._emergency_stop_candidate(baseline.path.points, self._physical_predictions, self._current_ego_actor)
            level, state, mode = LEVEL_TAKEOVER, STATE_TAKEOVER, 'emergency_brake'
            reason = 'progressive_no_certified_motion_full_brake:' + reason
    # Every branch, including locked bypass and post-bypass follow, passes
    # through this final arbitration. Historical ownership cannot exempt
    # an unsafe selected trajectory from current physical collision checks.
    selected = self._evaluate_candidate(selected, self._physical_predictions,
                                        self._current_ego_actor)
    if not field_contact_authority and ((selected.moving and not selected.metrics.admissible_safe) or
            (not selected.moving and ego_speed > .3 and
             not selected.metrics.collision_free and mode != 'emergency_brake')):
        selected = self._emergency_stop_candidate(
            baseline.path.points, self._physical_predictions, self._current_ego_actor)
        level, state, mode = LEVEL_TAKEOVER, STATE_TAKEOVER, 'emergency_brake'
        reason = 'final_trajectory_rejected:' + reason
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
    result.brake_steer = (getattr(self, '_progressive_brake_steer', None) if getattr(self, '_progressive_brake_steer', None) is not None else self._nominal_steer) if mode == 'emergency_brake' else None
    result.road_check = getattr(selected, 'road_check', {})
    self._last_final_reason = reason
    self._last_result = result
    return result
