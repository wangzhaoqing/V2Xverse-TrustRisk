"""Stage a derived arbitration method against the verified frozen source. Never edit the parent."""
from textwrap import dedent, indent


EXTENSION = """field_plan = getattr(self, 'l2_field_plan', None)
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
"""


def stage(root, dest):
    parent = root/'simulation/leaderboard/team_code/trustrisk/multilevel_decision.py'
    source = parent.read_text()
    first = source.index('    def _make_result(')
    end = source.index('\n    def ', first+5)
    method = dedent(source[first:end])
    marker = "    if mode in ('bypass_pause', 'hold', 'emergency_brake')"
    if method.count(marker) != 1:
        raise ValueError('Unexpected frozen arbitration method')
    header = ('from team_code.trustrisk.multilevel_decision import (LEVEL_REPLAN, LEVEL_TAKEOVER, '
              'STATE_REPLAN, STATE_TAKEOVER)\n\n\n')
    (dest/'native_result.py').write_text(header+method.replace(marker, indent(EXTENSION, '    ')+marker))
