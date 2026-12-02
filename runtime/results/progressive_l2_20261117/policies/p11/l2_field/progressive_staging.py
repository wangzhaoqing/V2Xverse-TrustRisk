"""Explicit derived arbitration for an independently certified L2 candidate.

Native metrics are evaluated and recorded unchanged. Only this selected
policy can accept a separate continuous-contact contract in final arbitration.
"""
from textwrap import dedent


def stage_navigation(directory):
    """Derive only the selected L2 execution branch before outer audit logs."""
    path=directory/'navigation_control.py'
    source=path.read_text()
    def replace(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError('Unexpected navigation staging anchor: '+old)
        source=source.replace(old,new)
    replace('        output = original(route_info)', '''        output = original(route_info)
        original_output = output
        execution = None
        session = getattr(agent, '_l2_field_session', None)
        pending = getattr(session, 'pending', None)
        if (pending is not None and pending.get('gate') == 'selected'
                and pending.get('contract') == 'field_continuous_collision_v1'):
            from l2_field.execution_control import (compute_control, VERSION as EXECUTION_VERSION,
                HOLD_S, LOOKAHEAD_SECONDS, DEFAULT_LIMITS)
            if not route_info.get('trust_risk_waypoint_steer', False):
                raise RuntimeError('Selected field geometry lacks actual lateral authority')
            matches = [item for item in pending['candidates']
                       if item.get('gate') == 'accepted' and item['path'] == pending['final']]
            if len(matches) != 1 or pending['step'] != agent.step:
                raise RuntimeError('Missing current selected execution geometry')
            own_physics = dict(wheelbase_m=float(physics[0]),
                maximum_steer_angle_rad=float(physics[1]),
                steering_curve_kmh=[[float(x),float(y)] for x,y in physics[2]])
            request = dict(version=EXECUTION_VERSION,step=int(agent.step),
                selected_step=pending['step'],geometry=matches[0]['geometry'],
                ego_speed_mps=speed,target_speed_mps=float(pending['speed']),
                hold_s=HOLD_S,physics=own_physics,limits=dict(DEFAULT_LIMITS),
                lookahead_seconds=LOOKAHEAD_SECONDS)
            result = compute_control(request)
            execution = dict(request=request,result=result)
            output = (result['steer'],result['throttle'],result['brake'],output[3])''')
    replace("original_steer=float(output[0]), nominal_steer=steer,",
            "original_steer=float(original_output[0]), nominal_steer=steer,")
    replace('        with trace.open(\'a\') as f:', '''        if execution is not None:
            info.update(execution_controller=EXECUTION_VERSION,progressive_control=execution,
                own_physics=own_physics,longitudinal_unchanged=False,
                original_throttle=float(original_output[1]),original_brake=float(original_output[2]))
        with trace.open('a') as f:''')
    compile(source,str(path),'exec')
    path.write_text(source)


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
