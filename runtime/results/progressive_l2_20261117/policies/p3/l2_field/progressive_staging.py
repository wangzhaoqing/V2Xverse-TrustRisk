"""Explicit derived arbitration for an independently certified L2 candidate.

Native metrics are evaluated and recorded unchanged. Only this selected
policy can accept a separate continuous-contact contract in final arbitration.
"""
from textwrap import dedent


def stage(root,dest):
    parent=root/'simulation/leaderboard/team_code/trustrisk/multilevel_decision.py'
    source=parent.read_text()
    first=source.index('    def _make_result(')
    end=source.index('\n    def ',first+5)
    method=dedent(source[first:end])
    anchor='    # Every branch, including locked bypass and post-bypass follow, passes'
    assert method.count(anchor)==1
    hook='''    field_contact_authority = False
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
'''
    method=method.replace(anchor,hook+anchor)
    guard='    if ((selected.moving and not selected.metrics.admissible_safe) or'
    assert method.count(guard)==1
    method=method.replace(guard,'    if not field_contact_authority and ((selected.moving and not selected.metrics.admissible_safe) or')
    steering="result.brake_steer = self._nominal_steer if mode == 'emergency_brake' else None"
    assert method.count(steering)==1
    method=method.replace(steering,"result.brake_steer = (getattr(self, '_progressive_brake_steer', None) if getattr(self, '_progressive_brake_steer', None) is not None else self._nominal_steer) if mode == 'emergency_brake' else None")
    header='from team_code.trustrisk.multilevel_decision import LEVEL_REPLAN, LEVEL_TAKEOVER, STATE_REPLAN, STATE_TAKEOVER\n\n'
    compile(header+method,'<progressive_final_arbitration>','exec')
    (dest/'native_result.py').write_text(header+method)
