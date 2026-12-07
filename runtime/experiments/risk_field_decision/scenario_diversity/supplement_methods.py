"""Explicit additional method adapters; simulation fixtures remain shared."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil


def substitute(source, old, new):
    if source.count(old) != 1:
        raise ValueError('Supplement adapter anchor: '+old[:100])
    return source.replace(old,new)


def stage(folder,method,policy,frozen):
    folder,policy,frozen=map(Path,(folder,policy,frozen))
    if method == 'MPPI_NO_FIELD':
        spec=importlib.util.spec_from_file_location('supplement_parent',str(policy/'stage_candidate.py'))
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        module.stage(folder,'P26')
        path=folder/'l2_field/fast_round.py';s=path.read_text()
        s=substitute(s,'    start = time.perf_counter()\n    manager, actor = self.manager, self.manager._current_ego_actor',
            '    self.manager._round_mppi_no_field_active = False\n'
            '    if level < 2 and not self.active:\n'
            '        self.frame = None\n'
            '        return None\n'
            '    self.manager._round_mppi_no_field_active = True\n'
            '    start = time.perf_counter()\n    manager, actor = self.manager, self.manager._current_ego_actor')
        s=substitute(s,'    risk_enabled = bool(level >= 2 or self.active)','    risk_enabled = False  # explicit no-field experimental arm')
        s=substitute(s,"        if data['motion_context']['vru_review']:","        if False:  # field activation disabled in this arm")
        s=substitute(s,"        data.update(field_built=risk_enabled, tracks=field.tracks, reference=reference.tolist(),", "        data['ablation'] = 'TRUSTRISK_L2_MPPI_WITHOUT_RISKFIELD'\n        data.update(field_built=risk_enabled, tracks=field.tracks, reference=reference.tolist(),")
        s=substitute(s,"                if risk_enabled else dict(ok=True, scope='L0_native_TrustRisk_arbitration_follows'))", "                if risk_enabled else dict(ok=bool(manager._evaluate_candidate(candidate,\n                    manager._physical_predictions,actor).metrics.collision_free),\n                    scope='native_TrustRisk_prediction_collision_check_without_field'))")
        s=substitute(s,'            if risk_enabled:self.take_ownership()','            self.take_ownership()  # L2 planner ownership, not risk-field activation')
        compile(s,str(path),'exec');path.write_text(s)
        path=folder/'l2_field/native_result.py';s=path.read_text().replace("if getattr(self, '_round_riskfield_active', True):", "if getattr(self, '_round_riskfield_active', True) or getattr(self, '_round_mppi_no_field_active', False):")
        path.write_text(s)
        path=folder/'l2_field/online.py';s=path.read_text();s=substitute(s,"if os.environ.get('TRUSTRISK_FIELD_PLANNER')=='1':", "if os.environ.get('TRUSTRISK_FIELD_PLANNER')=='1' or os.environ.get('V2X_L2_MPPI_NO_FIELD')=='1':");path.write_text(s)
        description=dict(trustrisk=True,mppi='L2 only; native navigation in L0',risk_field=False,
            hard_collision='Existing TrustRisk prediction collision metric, no scalar field/cost or LiDAR occupancy layer',parent_policy=str(policy))
    elif method == 'V2X_ORIGINAL':
        for name in ('original_infer','original_controller','original_route_planner'):
            shutil.copyfile(str(frozen/(name+'.py')),str(folder/(name+'.py')))
        agent=(frozen/'original_agent.py').read_text()
        agent=agent.replace('from team_code.pnp_infer_action_e2e import PnP_infer','from original_infer import PnP_infer')
        agent=agent.replace('from team_code.planner_pnp import RoutePlanner','from original_route_planner import RoutePlanner')
        agent=agent.replace('import imp\n','import imp\nimport json\nfrom pathlib import Path\n')
        a=agent.index('    def spawn_rsu(self):');b=agent.index('    @torch.no_grad()',a)
        agent=agent[:a]+'''    def spawn_rsu(self):
        if getattr(self, '_fixed_rsu_ready', False):return
        pose=json.loads((Path(__file__).parent/'native_rsu.json').read_text())
        unit=RoadSideUnit(save_path=None,id=1000,is_None=False,use_semantic=self.use_semantic)
        self.rsu.append(unit)
        unit.setup_sensors(parent=None,spawn_point=carla.Location(**pose))
        self._fixed_rsu_ready=True

'''+agent[b:]
        agent=substitute(agent,'        # spawn the rsu.','''        if not getattr(self,'_fixed_rsu_ready',False):
            self.spawn_rsu()
            self.infer.prev_control=[carla.VehicleControl(brake=1.)]
            from hud_output import publish
            publish(self)
            return self.infer.prev_control
        # spawn the rsu.''')
        agent=substitute(agent,"        if self.step % self.config['RSU']['change_rsu_frame'] != 0:","        if self._fixed_rsu_ready:")
        agent=substitute(agent,'            return self.infer.prev_control','            from hud_output import publish\n            publish(self)\n            return self.infer.prev_control') if agent.count('            return self.infer.prev_control')==1 else agent
        # Both bootstrap and held frames must be observable for full HQ coverage.
        agent=agent.replace('            # return the previous control signal.   \n            return self.infer.prev_control', '            # return the previous control signal.\n            from hud_output import publish\n            publish(self)\n            return self.infer.prev_control')
        agent=substitute(agent,'        return control_all','        from hud_output import publish\n        publish(self)\n        return control_all')
        agent=substitute(agent,'    def destroy(self):','    def destroy(self):\n        for unit in getattr(self,"rsu",[]):unit.cleanup()')
        agent=substitute(agent,"load_planning_model_checkpoint(self.config['planning']['planner_model_checkpoint'], device, planning_model)","load_planning_model_checkpoint(self.config['planning']['planner_model_checkpoint'], torch.device('cpu'), planning_model)")
        (folder/'paired_agent.py').write_text(agent)
        path=folder/'original_infer.py';s=path.read_text().replace('from team_code.v2x_controller import V2X_Controller','from original_controller import V2X_Controller')
        s=substitute(s,'\t\tself._hic = DisplayInterface()','\t\tself._hic = None  # external synchronized recorder handles display only\n\t\tself.trust_risk_enabled = False')
        # Remove legacy bitmap/UI/file output after controls; preserve the exact
        # upstream waypoint rounding, controller call and brake postprocessing.
        a=s.index('\t\t\t#### useful for a extral expert decision',s.index('\tdef generate_action_from_model_output'))
        b=s.index('\n\tdef ',a)
        original_tail=s[a:b]
        s=s[:a]+'''\t\t\tself._video_last_waypoints = pred_waypoints.tolist()
\t\treturn control_all
'''+s[b:]
        path.write_text(s)
        description=dict(trustrisk=False,mppi=False,risk_field=False,
            source=json.loads((frozen/'repository_provenance.json').read_text()),
            simulation_adapters=['same fixed RSU / same sensors-model-config / bootstrap sensor frame','CPU checkpoint deserialization only','external same-frame HUD and recorder replace legacy plotting and file output'],
            driving='Unmodified upstream waypoint rounding + original controller.run_step + brake/throttle postprocessing; original route cursor and MotionNet inference')
    else:
        raise ValueError(method)
    for p in folder.glob('*.py'):compile(p.read_text(),str(p),'exec')
    description.update(method=method,staged_sha256={str(p.relative_to(folder)):hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.rglob('*.py')})
    (folder/'supplement_method_identity.json').write_text(json.dumps(description,ensure_ascii=False,indent=2)+'\n')
    identity=json.loads((folder/'pair_identity.json').read_text());identity.update(method=method,policy_label=method)
    (folder/'pair_identity.json').write_text(json.dumps(identity,indent=2)+'\n')
