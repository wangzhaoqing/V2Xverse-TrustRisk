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
    replace('    physics = controller._ego_steering_physics', '''    physics = controller._ego_steering_physics
    from l2_field.execution_prefix import capture_execution_geometry
    snapshot = ego_actor.get_world().get_snapshot()
    controller._ego_execution_geometry = capture_execution_geometry(ego_actor,physics,
        int(snapshot.frame),float(snapshot.timestamp.elapsed_seconds))''')
    replace('                    physics=physics, inputs=',
            '                    physics=physics, execution_geometry=controller._ego_execution_geometry, inputs=')
    replace('        output = original(route_info)', '''        output = original(route_info)
        original_output = output
        execution = None
        prefix_binding = None
        from l2_field.execution_control import normalize_control, SELECTED_POSTPROCESS_CONTEXT
        decision_active = bool(route_info.get('trust_risk_enabled',False))
        control_mode = str(route_info.get('trust_risk_control_mode','off'))
        current_decision = getattr(agent.infer.trust_risk_decision[0],'_last_result',None)
        if decision_active and (current_decision is None
                or str(current_decision.control_mode) != control_mode):
            raise RuntimeError('Missing matching native final-command decision context')
        context = dict(decision_active=decision_active,control_mode=control_mode,
            physical_execution=bool(getattr(current_decision,'physical_execution',False)) if decision_active else False)
        lateral = bool(route_info.get('trust_risk_waypoint_steer',False))
        brake_steer = (bool(route_info.get('trust_risk_physical_execution',False))
                       and 'trust_risk_brake_steer' in route_info)
        raw_applied = float(output[0]) if lateral or brake_steer else float(steer)
        normalized = normalize_control(dict(steer=raw_applied,throttle=float(output[1]),brake=float(output[2])),context)
        native_postprocess = normalized['proof']
        output = (normalized['steer'],normalized['throttle'],normalized['brake'],output[3])
        session = getattr(agent, '_l2_field_session', None)
        pending = getattr(session, 'pending', None)
        if (pending is not None and pending.get('gate') == 'selected'
                and pending.get('contract') == 'field_continuous_collision_v1'):
            from l2_field.execution_control import (compute_control, VERSION as EXECUTION_VERSION,
                HOLD_S, LOOKAHEAD_SECONDS, DEFAULT_LIMITS)
            if not route_info.get('trust_risk_waypoint_steer', False):
                raise RuntimeError('Selected field geometry lacks actual lateral authority')
            if context != SELECTED_POSTPROCESS_CONTEXT:
                raise RuntimeError('Selected execution has a different native decision-state override')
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
            prefix = matches[0].get('execution_prefix')
            if (not isinstance(prefix,dict) or prefix.get('ok') is not True
                    or prefix.get('contract') != 'causal_rear_axle_execution_prefix_v1'
                    or prefix.get('control') != dict(kind='prepared_L2_GEOMETRIC_ACCEL_V2',request=request,result=result)):
                raise RuntimeError('Selected actual command differs from its prepared execution prefix')
            execution = dict(request=request,result=result)
            native_postprocess = result['proof']['postprocess']
            output = (result['steer'],result['throttle'],result['brake'],output[3])
            prefix_binding = dict(kind='prepared_L2_GEOMETRIC_ACCEL_V2',step=int(agent.step),
                model_input_sha256=prefix['model']['input_sha256'],matched=True,
                actual_control={key:float(result[key]) for key in ('steer','throttle','brake')})
        elif pending is not None and pending.get('gate') == 'handoff':
            prefix = pending.get('handoff',{}).get('candidate',{}).get('execution_prefix')
            actual = dict(steer=float(steer),throttle=float(output[1]),brake=float(output[2]))
            expected = None if not isinstance(prefix,dict) else prefix.get('control')
            if (pending.get('step') != agent.step or route_info.get('trust_risk_waypoint_steer',False)
                    or not isinstance(prefix,dict) or prefix.get('ok') is not True
                    or prefix.get('contract') != 'causal_rear_axle_execution_prefix_v1'
                    or not isinstance(expected,dict) or expected.get('kind') != 'NAV_longitudinal_domain'
                    or expected.get('domain') != dict(throttle=[0.,1.],brake=[0.,1.],simultaneous=False)
                    or expected.get('longitudinal_profiles') != [-13.,0.,8.]
                    or expected.get('steer') != actual['steer']
                    or not all(math.isfinite(v) for v in actual.values())
                    or not 0. <= actual['throttle'] <= 1. or not 0. <= actual['brake'] <= 1.
                    or actual['throttle']*actual['brake'] > 0.):
                raise RuntimeError('Actual NAV handoff command is outside its certified execution domain')
            prefix_binding = dict(kind='NAV_longitudinal_domain',step=int(agent.step),
                model_input_sha256=prefix['model']['input_sha256'],matched=True,actual_control=actual)
        elif pending is not None and pending.get('gate') == 'field_emergency':
            prefix = pending.get('emergency_candidate',{}).get('execution_prefix')
            if prefix is not None:
                actual = dict(steer=float(output[0]),throttle=float(output[1]),brake=float(output[2]))
                if (pending.get('step') != agent.step
                        or prefix.get('control') != dict(kind='exact_brake',command=actual)
                        or actual['throttle'] != 0. or actual['brake'] != 1.):
                    raise RuntimeError('Actual emergency control differs from its execution prefix')
                prefix_binding = dict(kind='exact_brake',step=int(agent.step),
                    model_input_sha256=None if prefix.get('model') is None else prefix['model']['input_sha256'],
                    matched=True,actual_control=actual)''')
    replace("original_steer=float(output[0]), nominal_steer=steer,",
            "original_steer=float(original_output[0]), nominal_steer=steer,")
    replace('                    longitudinal_unchanged=True, throttle=float(output[1]), brake=float(output[2]))',
        '''                    longitudinal_unchanged=(float(output[1])==float(original_output[1]) and
                        float(output[2])==float(original_output[2])),
                    original_throttle=float(original_output[1]),original_brake=float(original_output[2]),
                    throttle=float(output[1]), brake=float(output[2]))''')
    replace('        with trace.open(\'a\') as f:', '''        if execution is not None:
            info.update(execution_controller=EXECUTION_VERSION,progressive_control=execution,
                own_physics=own_physics,longitudinal_unchanged=False,
                original_throttle=float(original_output[1]),original_brake=float(original_output[2]))
        if prefix_binding is not None:
            info['execution_prefix_control_binding'] = prefix_binding
        info['native_command_postprocess'] = native_postprocess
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
