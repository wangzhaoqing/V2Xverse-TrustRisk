"""Adapt the frozen policies to native routes without the historical actors.

Only the evaluation adapter is derived. Frozen policies and receipts stay intact.
"""
import hashlib
import json
import shutil
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
POLICY = ROOT/'results/p26_junction_connector_20261127/policy'
TEMPLATE = ROOT/'results/p26_junction_connector_20261127/cells/GHO_Q09/C0/P26_attempt_1'
FREEZE = ROOT/'results/trustrisk_main_completion_r4_20261028_021930/freeze/runtime'


def replace(source, old, new):
    if source.count(old)!=1:
        raise ValueError('Native adapter anchor mismatch: '+old[:100])
    return source.replace(old,new)


def stage(folder, cfg, method):
    import carla
    from types import SimpleNamespace
    sys.path[:0] = [str(ROOT/'carla/PythonAPI/carla'),str(ROOT/'simulation/leaderboard'),
        str(ROOT/'simulation/scenario_runner')]
    from leaderboard.utils.route_manipulation import interpolate_trajectory
    for path in TEMPLATE.glob('*.py'):
        shutil.copyfile(str(path),str(folder/path.name))
    shutil.copyfile(str(TEMPLATE/'agent.yaml'),str(folder/'agent.yaml'))
    shutil.copyfile(str(TEMPLATE/'Town05_geometry.xodr'),str(folder/'Town05_geometry.xodr'))
    shutil.copytree(str(POLICY/'l2_field'),str(folder/'l2_field'),
        ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(str(TEMPLATE/'l2_field/native_result.py'),str(folder/'l2_field/native_result.py'))
    for name in ('live_policy.py','risk_field.py','planning.py','single_source.py'):
        shutil.copyfile(str(POLICY/name),str(folder/name))
    # Both methods share the same public-route nominal navigation. Only the
    # field arm installs the certified selected-trajectory controller.
    if method=='M2':
        shutil.copyfile(str(FREEZE/'navigation_control.py'),str(folder/'navigation_control.py'))
    for name in ('hud_output.py','nominal_servo.py','level_persistence.py'):
        shutil.copyfile(str(HERE/name),str(folder/name))
    roadmap=carla.Map('Town05',(folder/'Town05_geometry.xodr').read_text())
    route=ET.parse(str(cfg.parent/'route.xml')).getroot().find('route')
    points=[carla.Location(**{k:float(row.get(k,'0')) for k in ('x','y','z')})
        for row in route.findall('waypoint')]
    gps,dense=interpolate_trajectory(SimpleNamespace(get_map=lambda:roadmap),points)
    public=dict(accepted=True,gps_scope='native_interpolation_public_route',
        map_sha256=hashlib.sha256((folder/'Town05_geometry.xodr').read_bytes()).hexdigest(),
        route=[dict(x=p.location.x,y=p.location.y,z=p.location.z,yaw=p.rotation.yaw)
            for p,_ in dense],
        gps_route=[dict(lat=p['lat'],lon=p['lon'],command=int(command.value)) for p,command in gps])
    (folder/'navigation_route.json').write_text(json.dumps(public,indent=2)+'\n')
    events=json.loads((cfg.parent/'scenarios.json').read_text())
    event=events['available_scenarios'][0]['Town05'][0]['available_event_configurations'][0]['transform']
    # Fixed roadside sensor position is derived from the public event location,
    # identical for the two arms, independent of runtime target actor state.
    rsu={k:float(event[k]) for k in ('x','y','z')};rsu['z']+=7.5;rsu['x']+=4.
    (folder/'native_rsu.json').write_text(json.dumps(rsu,indent=2)+'\n')
    source=(TEMPLATE/'risk_field_agent.py').read_text()
    first=source.index('    def spawn_rsu(self):')
    end=source.index('    @torch.no_grad()',first)
    source=source[:first]+'''    def spawn_rsu(self):
        if getattr(self,'_fixed_rsu_ready',False):
            return
        pose=json.loads((Path(__file__).parent/'native_rsu.json').read_text())
        unit=RoadSideUnit(save_path=None,id=1000,is_None=False,use_semantic=self.use_semantic)
        self.rsu.append(unit)
        unit.setup_sensors(parent=None,spawn_point=carla.Location(**pose))
        self._fixed_rsu_ready=True

'''+source[end:]
    first=source.index("        if not hasattr(self, '_gho_scene'):")
    end=source.index('        # spawn the rsu.',first)
    source=source[:first]+source[end:]
    source=replace(source,'        # spawn the rsu.',
        '''        # One fixed sensor bootstrap step; scenario owns every tick.
        if not getattr(self,'_fixed_rsu_ready',False):
            self.spawn_rsu()
            self.infer.prev_control=[carla.VehicleControl(brake=1.)]
            from hud_output import publish
            publish(self)
            return self.infer.prev_control

        # spawn the rsu.''')
    source=replace(source,'        native_visibility.configure(self._gho_scene)','')
    source=replace(source,'        native_visibility.ego(self, input_data)','')
    source=replace(source,'        tensor_diagnostics.install(self, ego_data, rsu_data)','')
    source=replace(source,'        speed_probe.install(self)',
        '        import level_persistence\n        level_persistence.install(self)\n        import nominal_servo\n        nominal_servo.install(self)\n        speed_probe.install(self)')
    source=replace(source,'            return shared_startup.return_controls(self, self.infer.prev_control, "HELD_PREVIOUS")',
        '            from hud_output import publish\n            publish(self)\n            return self.infer.prev_control')
    source=replace(source,'        return shared_startup.return_controls(self, control_all, "METHOD")',
        '        from hud_output import publish\n        publish(self)\n        return control_all')
    if method=='M2':
        source=replace(source,'        import l2_field.online\n        l2_field.online.install(self, ego_data, rsu_data, bridge_now, input_data["lidar_0"][0], CarlaDataProvider.get_world().get_snapshot().frame)\n','')
    source=replace(source,'    def destroy(self):',
        '    def destroy(self):\n        for unit in getattr(self,"rsu",[]):\n            unit.cleanup()')
    source=replace(source,'        self.perception_model.to(device)',
        '''        import resource
        print('PERCEPTION_CUDA_BEGIN', time.time(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            sum(p.numel()*p.element_size() for p in self.perception_model.parameters()),
            sum(p.numel()*p.element_size() for p in self.perception_model.buffers()), flush=True)
        self.perception_model.to(device)
        import ctypes
        ctypes.CDLL(None).malloc_trim(0)
        print('PERCEPTION_CUDA_END', time.time(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)''')
    source=replace(source,"        load_planning_model_checkpoint(self.config['planning']['planner_model_checkpoint'], device, planning_model)",
        "        load_planning_model_checkpoint(self.config['planning']['planner_model_checkpoint'], torch.device('cpu'), planning_model)")
    compile(source,str(folder/'paired_agent.py'),'exec')
    (folder/'paired_agent.py').write_text(source)
    bridge=(folder/'bridge_runtime.py').read_text()
    bridge=replace(bridge,'    native_visibility.rsu(unit, raw)','')
    bridge=replace(bridge,"    scene=agent._gho_scene\n    elapsed=scene.last_row['elapsed']",'    elapsed=now')
    bridge=replace(bridge,"scene.case.get('recovery_schedule',{}).get('drop_window_s')",'None')
    (folder/'bridge_runtime.py').write_text(bridge)
    policy_hashes={str(p.relative_to(POLICY)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in POLICY.rglob('*.py')}
    identity=dict(method=method,policy_label=method+'-native-route-adapter',
        policy_source=str(POLICY),policy_hashes=policy_hashes,
        route_sha256=hashlib.sha256((cfg.parent/'route.xml').read_bytes()).hexdigest(),
        scenario_sha256=hashlib.sha256((cfg.parent/'scenarios.json').read_bytes()).hexdigest(),
        parameters_sha256=hashlib.sha256(cfg.read_bytes()).hexdigest(),
        navigation_sha256=hashlib.sha256((folder/'navigation_route.json').read_bytes()).hexdigest(),
        rsu=rsu,condition='C0',seed=2000,
        scope='Native registered scenarios; no historical actor staging; newly derived adapter',
        adapter_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (folder/'paired_agent.py',folder/'bridge_runtime.py',folder/'navigation_control.py',folder/'agent.yaml')})
    (folder/'pair_identity.json').write_text(json.dumps(identity,indent=2)+'\n')
    return folder/'paired_agent.py'
