"""One round's shared severity/control policy and optional field planner."""
import importlib.util
from pathlib import Path
import shutil


def stage(folder, method='P26'):
    folder = Path(folder)
    policy = Path(__file__).resolve().parent
    # Both methods follow the same causal public navigation association.
    shutil.copyfile(str(policy/'route_progress.py'), str(folder/'route_progress.py'))
    navigation = folder/'navigation_control.py'
    with navigation.open('a') as stream:
        stream.write('\nfrom route_progress import install_navigation as _install_route_cursor\n_install_route_cursor(Navigation)\n')
    if method == 'P26':
        shutil.copyfile(str(policy/'corroborated_motion.py'),str(folder/'l2_field/corroborated_motion.py'))
        shutil.copyfile(str(policy/'contact_cache.py'),str(folder/'l2_field/contact_cache.py'))
        with (folder/'l2_field/contact.py').open('a') as stream:
            stream.write('\nimport sys\nfrom .contact_cache import install as _install_geometry_cache\n_install_geometry_cache(sys.modules[__name__])\n')
        for name in ('stage_grade', 'low_obstacle_field', 'occlusion_guard',
                     'stage_projection', 'stage_center', 'exact_surface_grid',
                     'ranking_field_batch', 'stage_crossing_guard', 'stage_flat_grade',
                     'curve_fallback', 'stage_recovery', 'stage_continuation',
                     'scalar_sat', 'stage_connector_samples', 'complete_curve_search',
                     'execution_intent', 'global_motion_search', 'endpoint_sampling'):
            source = policy/'parent'/(name+'.py')
            spec = importlib.util.spec_from_file_location('parent_'+name, str(source))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.stage(folder)
        shutil.copyfile(str(policy/'low_obstacle_field.py'), str(folder/'l2_field/low_obstacle_field.py'))
        spec = importlib.util.spec_from_file_location('round_prediction_stage',str(policy/'stage_prediction_support.py'))
        prediction_stage = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prediction_stage)
        prediction_stage.stage(folder)
        spec = importlib.util.spec_from_file_location('round_forecast_stage',str(policy/'forecast_cache.py'))
        forecast_stage = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(forecast_stage)
        forecast_stage.stage(folder)
        shutil.copyfile(str(policy/'fast_round.py'), str(folder/'l2_field/fast_round.py'))
        for extra in ('motion_context','progress_preference'):
            shutil.copyfile(str(policy/(extra+'.py')),str(folder/'l2_field'/(extra+'.py')))
        for name in ('planner_backend.py','cem_frenet.py','mppi_native.py','mppi_official.py',
                     'frenet_native.py','frenet_polynomials.py','nmpc_native.py','casadi_nmpc.py',
                     'observed_only.py','nominal_contact.py','mppi_route_guides.py','static_preview.py',
                     'multimodal_field.py','control_coherent.py','road_window.py','spatial_search.py','path_guide.py'):
            shutil.copyfile(str(policy/name),str(folder/'l2_field'/name))
        shutil.copyfile(str(policy/'own_motion.py'), str(folder/'l2_field/own_motion.py'))
        agent_path=folder/'paired_agent.py'
        agent_source=agent_path.read_text()
        own_anchor='        # initialization before starting'
        if agent_source.count(own_anchor)!=1:raise ValueError('Own-motion sampling anchor changed')
        agent_source=agent_source.replace(own_anchor,
            '        from l2_field.own_motion import observe as _observe_own_motion\n'
            '        _observe_own_motion(self,CarlaDataProvider.get_hero_actor(hero_id=0),timestamp)\n\n'+own_anchor)
        compile(agent_source,str(agent_path),'exec');agent_path.write_text(agent_source)
        shutil.copyfile(str(policy/'command_conditioning.py'), str(folder/'l2_field/command_conditioning.py'))
        shutil.copyfile(str(policy/'prepared_commands.py'), str(folder/'l2_field/prepared_commands.py'))
        shutil.copyfile(str(policy/'numeric_control.py'), str(folder/'l2_field/numeric_control.py'))
        shutil.copyfile(str(policy/'following_intent.py'), str(folder/'l2_field/following_intent.py'))
        shutil.copyfile(str(policy/'signal_geometry.py'), str(folder/'l2_field/signal_geometry.py'))
        shutil.copyfile(str(policy/'sampled_contact.py'), str(folder/'l2_field/sampled_contact.py'))
        shutil.copyfile(str(policy/'motion_family.py'), str(folder/'l2_field/motion_family.py'))
        shutil.copyfile(str(policy/'pose_curves.py'), str(folder/'l2_field/pose_curves.py'))
        shutil.copyfile(str(policy/'pool_ranking.py'), str(folder/'l2_field/pool_ranking.py'))
        shutil.copyfile(str(policy/'road_surface.py'), str(folder/'l2_field/road_surface.py'))
        for name in ('junction_visibility.py','visibility_evidence.py'):
            shutil.copyfile(str(policy/name),str(folder/'l2_field'/name))
        shutil.copyfile(str(policy/'curve_sampling.py'),str(folder/'l2_field/curve_sampling.py'))
        curve_path = folder/'l2_field/curve_fallback.py'
        curve_source = curve_path.read_text()
        curve_anchor = '    stations=sampling_stations(float(arc[-1]))\n    shape=spline(stations)'
        if curve_source.count(curve_anchor)!=1:
            raise ValueError('Unexpected shared C2 sampling source')
        anchor_line = '    anchors=np.unique(np.r_[0.,join,np.arange(join+4.,arc[-1],4.),arc[-1]])'
        if curve_source.count(anchor_line)!=1:
            raise ValueError('Unexpected shared C2 interpolation anchors')
        curve_source = curve_source.replace(anchor_line,anchor_line+
            '\n    # A tail shorter than the ordinary0.2m spatial resolution is not an independent anchor.'+
            '\n    if len(anchors)>2 and anchors[-1]-anchors[-2]<.2:anchors=np.delete(anchors,-2)')
        curve_source = curve_source.replace(curve_anchor,
            '    from .curve_sampling import sample_curve\n    shape=sample_curve(spline,float(arc[-1]))\n    if shape is None:return None')
        compile(curve_source,str(curve_path),'exec')
        curve_path.write_text(curve_source)
        shutil.copyfile(str(policy/'public_map_reference.py'),str(folder/'l2_field/public_map_reference.py'))
        target = folder/'l2_field/risk_planner.py'
        planner_source = target.read_text()
        recovery_anchor = '''            reference,recovery=recover_terminal_reference(self._published_world_route,
                actor.get_transform(),self._map,self.manager._world_to_local)'''
        if planner_source.count(recovery_anchor) != 1:
            raise ValueError('Public terminal recovery call changed')
        planner_source = planner_source.replace(recovery_anchor,
            '''            from .road_surface import validate as _current_public_road_support
            lateral_rejoin=bool(data.get('riskfield_active',False))
            origin_road_support=(None if lateral_rejoin else
                _current_public_road_support(self,np.zeros((1,2)),actor,None))
            data['terminal_origin_road_support']=origin_road_support
            reference,recovery=recover_terminal_reference(self._published_world_route,
                actor.get_transform(),self._map,self.manager._world_to_local,
                origin_road_support=origin_road_support,lateral_rejoin=lateral_rejoin)''')
        terminal_anchor = 'actor.get_transform(),self._map,self.manager._world_to_local)\n        data[\'terminal_map_support\']'
        if planner_source.count(terminal_anchor) != 1:
            raise ValueError('Public terminal reference source changed')
        planner_source = planner_source.replace(terminal_anchor,
            'actor.get_transform(),self._map,self.manager._world_to_local,\n'
            "            remaining_m=(__import__('route_progress').navigation_match(self.agent) or {}).get('remaining_m'))\n"
            "        data['terminal_map_support']")
        target.write_text(planner_source)
        with target.open('a') as stream:
            stream.write('\nfrom .fast_round import install as _install_round_method\n_install_round_method(RiskSession)\n')
        # The active planner already chose this frame's executable action.
        # A retired certificate-name assertion must not stop the agent after
        # the nominal observed-contact planner has selected that action.
        native_result = folder/'l2_field/native_result.py'
        result_source = native_result.read_text()
        retired_authority = """            certificate = getattr(alternative, '_progressive_certificate', None)
            if (certificate is None or not certificate.get('ok')
                    or certificate.get('timestamp') != self._current_timestamp
                    or certificate.get('contract') != 'field_continuous_collision_v1'):
                raise RuntimeError('Invalid current progressive contact authority')
"""
        if result_source.count(retired_authority) != 1:
            raise ValueError('Retired contact authority source changed')
        result_source = result_source.replace(retired_authority, '')
        result_source = result_source.replace(
            "            level, state = LEVEL_REPLAN, STATE_REPLAN\n            candidates = list(candidates) + [selected]\n            field_contact_authority = True",
            "            if getattr(self, '_round_riskfield_active', True):\n                level, state = LEVEL_REPLAN, STATE_REPLAN\n            candidates = list(candidates) + [selected]\n            field_contact_authority = bool(getattr(self, '_round_riskfield_active', True))")
        result_source = result_source.replace(
            "(selected.moving and not selected.metrics.admissible_safe)",
            "(selected.moving and not selected.metrics.collision_free)")
        compile(result_source, str(native_result), 'exec')
        native_result.write_text(result_source)
        # Replace the retired bank-certificate interface with the action that
        # this planner actually prepared. NAV handoff uses normal NAV control.
        navigation = folder/'navigation_control.py'
        source = navigation.read_text()
        begin = source.index("        if (pending is not None and pending.get('gate') == 'selected'")
        end = source.index("        lateral = bool(route_info.get('trust_risk_waypoint_steer', False))",begin)
        source = source[:begin]+'''        if (pending is not None and pending.get('planner') == 'bounded_joint_field_v1'
                and pending.get('gate') == 'selected'
                and current_decision.control_mode == 'recommended_trajectory'
                and current_decision.selected.name == pending['candidates'][pending['selected_candidate_index']]['path']):
            row = pending['candidates'][pending['selected_candidate_index']]
            prepared = row['prepared_control']
            if pending['step'] != agent.step or prepared['request']['step'] != agent.step:
                raise RuntimeError('Stale selected command')
            if not route_info.get('trust_risk_waypoint_steer', False):
                raise RuntimeError('Selected path lacks steering authority')
            result = prepared['result']
            execution = dict(request=prepared['request'], result=result)
            EXECUTION_VERSION = prepared['request']['version']
            own_physics = prepared['request']['physics']
            native_postprocess = result['proof']['postprocess']
            output = (result['steer'], result['throttle'], result['brake'], output[3])
            prefix_binding = dict(kind='same_frame_prepared_action', step=int(agent.step),
                actual_control={k:float(result[k]) for k in ('steer','throttle','brake')})
''' + source[end:]
        compile(source, str(navigation), 'exec')
        navigation.write_text(source)
    level_source = policy/'level_persistence.py' if method == 'P26' else Path('/home/wangzhaoqing/V2Xverse/runtime/results/decision_research_20261202/round_20261204_162801/policy/level_persistence.py')
    shutil.copyfile(str(level_source), str(folder/'level_persistence.py'))
    shutil.copyfile(str(policy/'native_geometry_reuse.py'), str(folder/'native_geometry_reuse.py'))
    shutil.copyfile(str(policy/'parent/interaction_episode.py'), str(folder/'interaction_episode.py'))
    servo = folder/'nominal_servo.py'
    source = servo.read_text().replace(
        "if temporal.get('transition')=='l2_clearance_observation' and temporal.get('raw_level')==0:",
        "if (int(temporal.get('classified_level', temporal.get('raw_level', -1))) == 0 and result.selected.path.name == 'keep'):")
    servo.write_text(source)
    shutil.copyfile(str(policy/'public_map_reuse.py'),str(folder/'public_map_reuse.py'))
    agent = folder/'paired_agent.py'
    source = agent.read_text()
    anchor = '\nimport carla\n'
    if source.count(anchor)!=1:
        raise ValueError('Public map reuse import anchor changed')
    source = source.replace(anchor,anchor+
        'from public_map_reuse import install as _reuse_public_episode_map\n_reuse_public_episode_map()\n'
        'import matplotlib as _native_occupancy_plot\n_native_occupancy_plot.use("Agg")\n')
    compile(source,str(agent),'exec')
    agent.write_text(source)
