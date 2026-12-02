"""Post-run endpoints. Never read by controllers; missing evidence is not zero."""
from event_result_review import reconcile
from native_terminal import VERSION

KNOWN = {'ROUTE_COMPLETED', 'COLLISION', 'EGO_ROLLOVER', 'BLOCKED_30S',
         'TIME_BUDGET_120S', 'EVALUATOR_BLOCKED', 'EVALUATOR_TIMEOUT', 'OBSERVATION_END_60S'}

def evaluate(official, end, outcome, receipt, scene, runtime_valid):
    errors = []
    terminal = end.get('terminal') or {}
    controlled = bool(terminal) and not receipt
    r = reconcile(official, end, outcome, controlled)
    if not runtime_valid: errors.append('RUNTIME_EVIDENCE_INCOMPLETE')
    if outcome not in KNOWN: errors.append('UNDECLARED_OR_INVALID_TERMINAL')
    if not r['official_scores_usable']: errors.append('NATIVE_RECORD_INCOMPLETE')
    if len(official) != 1: errors.append('EXPECTED_ONE_ROUTE_RECORD')
    if receipt:
        if (receipt.get('version') != VERSION or receipt.get('reason') != outcome or
                receipt.get('frame') != terminal.get('frame') or
                receipt.get('scores_rewritten') is not False or receipt.get('world_ticks_added') != 0 or
                receipt.get('ego_controls_added') != 0):
            errors.append('TERMINAL_ADAPTER_RECEIPT_MISMATCH')
    if outcome == 'COLLISION' and r['official_collision_confirmed'] is not True:
        errors.append('CALLBACK_COLLISION_NOT_RECORDED_BY_NATIVE_CRITERION')
    if r['contact_source_disagreement']: errors.append('COLLISION_SOURCE_DISAGREEMENT')
    values = [x.get('scores', {}).get('score_route') for x in official]
    route = values[0] if len(values) == 1 else None
    active = [x for x in scene if not x.get('staging', True)]
    return dict(version='FORMAL_ENDPOINT_V1', errors=errors, endpoint_complete=not errors,
                outcome=outcome, collision=r['official_collision_confirmed'],
                diagnostic_callback_contact=r['diagnostic_callback_contact'],
                route_completed=outcome == 'ROUTE_COMPLETED', route_completion_percent=route,
                blocked=outcome in ('BLOCKED_30S', 'EVALUATOR_BLOCKED'),
                timed_out=outcome in ('TIME_BUDGET_120S', 'EVALUATOR_TIMEOUT'),
                active_duration_s=(active[-1]['t']-active[0]['t']) if active else None,
                raw_native_scores=[x.get('scores') for x in official],
                terminal_protocol=VERSION, scenario_qualified=False, formal_run=False,
                scope='Native criterion events under benchmark termination; independent of scenario qualification')
