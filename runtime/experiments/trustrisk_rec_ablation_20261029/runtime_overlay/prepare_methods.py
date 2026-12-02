import argparse
import hashlib
import json
import py_compile
import shutil
from pathlib import Path
from check_full import check

HERE = Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True);p.add_argument('--out',required=True);p.add_argument('--site',required=True)
    p.add_argument('--m1-id',choices=['T0'],default='T0')
    a=p.parse_args();root=Path(a.root).resolve();out=Path(a.out).resolve()
    identity=check(root)
    if identity['mismatches']: raise RuntimeError(identity)
    out.mkdir(parents=True,exist_ok=False)
    agent=root/'simulation/leaderboard/team_code/pnp_agent_e2e.py'
    s=agent.read_text(encoding='utf8')
    s='import torch\ntorch.backends.cuda.matmul.allow_tf32 = False\ntorch.backends.cudnn.allow_tf32 = False\nimport sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path(__file__).resolve().parent))\nimport model_load_audit\nimport bridge_runtime as tr_rsu_bridge\nimport tensor_diagnostics\nimport common_input\nimport speed_probe\nimport recovery_candidate\nimport physical_baseline\nimport m1_baseline\nimport native_visibility\nimport perception_observer\nimport gho_scene\nimport route_observer\nimport navigation_control\nimport shared_startup\nimport json\n'+s
    start=s.index('    def spawn_rsu(self):')
    end=s.index('    @torch.no_grad()',start)
    s=s[:start]+"""    def spawn_rsu(self):
        if getattr(self, '_fixed_rsu_ready', False):
            return
        pose = self._gho_scene.case['rsu_camera']
        for vehicle_num in range(self.ego_vehicles_num):
            unit = RoadSideUnit(save_path=None, id=1000+vehicle_num, is_None=False, use_semantic=self.use_semantic)
            self.rsu.append(unit)
            unit.setup_sensors(parent=None, spawn_point=carla.Location(x=pose['x'], y=pose['y'], z=pose['z']))
        self._fixed_rsu_ready = True
        info = dict(source_ids=[u.id for u in self.rsu], fixed_position=pose,
                    orientation_note='Native RoadSideUnit orientation; calibration probe pitch/yaw are NOT applied',
                    sensors=[dict(id=actor.id,type=actor.type_id,transform=str(actor.get_transform()),attributes=dict(actor.attributes)) for u in self.rsu for actor in u._sensors_list])
        (self._gho_scene.folder/(self._gho_scene.prefix+'_fixed_rsu.json')).write_text(json.dumps(info,indent=2))

"""+s[end:]
    marker='        self.step += 1'
    assert s.count(marker)==1
    s=s.replace(marker,marker+"""
        if not hasattr(self, '_gho_scene'):
            self._gho_scene = gho_scene.Scene(CarlaDataProvider.get_world(), CarlaDataProvider.get_hero_actor(hero_id=0))
            self.infer.prev_control = [carla.VehicleControl(brake=1.0)]
            self.spawn_rsu()
            return shared_startup.return_controls(self, self.infer.prev_control, "STAGING")
        self._gho_scene.tick()
        # Start native input/queue warm-up during the remaining fixed settling
        # window. The independent driver still brakes for every staging frame.
        if self._gho_scene.ticks <= 8:
            self.infer.prev_control = [carla.VehicleControl(brake=1.0)]
            return shared_startup.return_controls(self, self.infer.prev_control, "STAGING")
""")
    s=s.replace("        if self.step % self.config['RSU']['change_rsu_frame'] != 0:","        if self._fixed_rsu_ready:")
    marker='    def destroy(self):'
    assert s.count(marker)==1
    s=s.replace(marker,marker+"\n        if hasattr(self, '_gho_scene'):\n            self._gho_scene.external_cleanup_errors = []\n            for unit in getattr(self, 'rsu', []):\n                try:\n                    unit.cleanup()\n                except Exception as exc:\n                    self._gho_scene.external_cleanup_errors.append('RSU cleanup: '+repr(exc))\n            self._gho_scene.close()")
    old='        rsu_data = []'
    assert s.count(old)==1
    s=s.replace(old,old+"\n        native_visibility.configure(self._gho_scene)\n        rsu_meta = []\n        bridge_now = float(timestamp.elapsed_seconds) if hasattr(timestamp, 'elapsed_seconds') else float(timestamp)")
    old="""                    rsu_data.append(
                        self.rsu[vehicle_num].process(self.rsu[vehicle_num].tick(),is_train=True)
                    )"""
    assert s.count(old)==1
    s=s.replace(old,"""                    packet, metadata = tr_rsu_bridge.capture(self.rsu[vehicle_num], CarlaDataProvider.get_world(), bridge_now)
                    rsu_data.append(packet)
                    rsu_meta.append(metadata)""")
    old='        # capture a list of sensor data from ego vehicles '
    assert s.count(old)==1
    s=s.replace(old,"        rsu_data = tr_rsu_bridge.deliver(self, bridge_now, rsu_data, rsu_meta)\n\n"+old)
    marker='        # Benchmark sidecar: it observes finalized inputs/controls only.'
    assert s.count(marker)==1
    s=s.replace(marker,'        tr_rsu_bridge.completed(self, bridge_now)\n\n'+marker)
    marker="        if self.config['planning']['core_method'] == 'MotionNet':\n            control_all = self.infer.get_action_from_list_inter"
    assert s.count(marker)==1
    s=s.replace(marker,'        navigation_control.install(self, CarlaDataProvider.get_hero_actor(hero_id=0))\n        native_visibility.ego(self, input_data)\n        physical_baseline.install(self)\n        m1_baseline.install(self)\n        recovery_candidate.install(self)\n        speed_probe.install(self)\n        if self.infer.trust_risk_enabled and self.infer.trust_risk_mode == "perception":\n            perception_observer.install(self)\n        common_input.install(self)\n        tensor_diagnostics.install(self, ego_data, rsu_data)\n\n'+marker)
    skip_marker='            # return the previous control signal.   \n            return self.infer.prev_control'
    assert s.count(skip_marker)==1
    s=s.replace(skip_marker,'            # Preserve the native hold-last-control cadence.\n            return shared_startup.return_controls(self, self.infer.prev_control, "HELD_PREVIOUS")')
    assert s.count('        return control_all')==1
    s=s.replace('        return control_all','        return shared_startup.return_controls(self, control_all, "METHOD")')
    route_marker='        R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])'
    assert s.count(route_marker)==1
    s=s.replace(route_marker,route_marker+'\n        route_observer.record(self, pos, R, next_wp, next_cmd, vehicle_num)\n        navigation_control.observe(self, pos, R, vehicle_num)')
    target=out/'tr_rsu_agent.py';target.write_text(s,encoding='utf8');py_compile.compile(str(target),doraise=True)
    for name in ['map_support.py','opendrive_surface.py','crosswalk_geometry.py','Town05_geometry.xodr','initial_encounter.py','shared_startup.py','ego_tracking.py','online_contract.py','recovery_scene.py','common_input.py','arrival_trigger.py','recovery_candidate.py','recovery_cause.py','event_protocol.py','navigation_control.py','route_observer.py','road_occupancy.py','motion.py','speed_control.py','model_load_audit.py','development_events.py','prediction_dropout.py','m1_baseline.py','M1_CONFIG.json','rsu_delay.py','bridge_runtime.py','tensor_diagnostics.py','speed_probe.py','physical_baseline.py','native_visibility.py','perception_observer.py','placement_guard.py','sensor_frames.py','gho_scene.py','scene_geometry.py','scene_core.py']: shutil.copyfile(str(HERE/name),str(out/name))
    from search_protocol import config_file
    shutil.copyfile(str(config_file(HERE,a.m1_id)),str(out/'M1_CONFIG.json'))
    shutil.copyfile(a.site,str(out/'site.json'))
    parser_source=root/'simulation/leaderboard/leaderboard/envs/sensor_interface.py'
    shutil.copyfile(str(parser_source),str(out/'sensor_interface_source.txt'))
    source_script=(root/'scripts/eval_driving_e2e.sh').read_text(encoding='utf8')
    old='export TEAM_AGENT=simulation/leaderboard/team_code/pnp_agent_e2e.py'
    assert source_script.count(old)==1
    import shlex
    script=source_script.replace(old,'export TEAM_AGENT='+shlex.quote(str(target)))
    import re
    import yaml
    cfgpath=root/'simulation/leaderboard/team_code/agent_config/pnp_config_codriving_local_8_10.yaml'
    cfg=yaml.safe_load(cfgpath.read_text())
    if cfg['simulation']['ego_num'] != 1 or 'comm_latency' in cfg['simulation']:
        raise RuntimeError('Single ego and no legacy comm_latency required')
    (out/'agent.yaml').write_text(yaml.safe_dump(cfg),encoding='utf8')
    params=yaml.safe_load((root/'simulation/leaderboard/leaderboard/scenarios/scenario_parameter.yaml').read_text())
    params['Background']['vehicle_amount']=0
    params['Background']['pedestrian_amount']=0
    (out/'scenario.yaml').write_text(yaml.safe_dump(params),encoding='utf8')
    (out/'empty_scenarios.json').write_text(json.dumps({'available_scenarios':[{'Town05':[]}]}),encoding='utf8')
    import xml.etree.ElementTree as ET
    case=json.loads(Path(a.site).read_text())
    routes=ET.Element('routes');route=ET.SubElement(routes,'route',id='0',town='Town05')
    for point in case['ego_route']:
        ET.SubElement(route,'waypoint',**{key:str(point.get(key,0)) for key in ['x','y','z','yaw','pitch','roll']})
    ET.ElementTree(routes).write(str(out/'gho_route.xml'),encoding='utf-8',xml_declaration=True)
    for key, value in [('ROUTES',out/'gho_route.xml'),('TEAM_CONFIG',out/'agent.yaml'),('SCENARIOS',out/'empty_scenarios.json'),('SCENARIOS_PARAMETER',out/'scenario.yaml')]:
        script,count=re.subn(r'^export '+key+r'=.*$',lambda m:'export '+key+'='+shlex.quote(str(value)),script,flags=re.M)
        assert count==1
    from native_terminal import stage_launcher
    script = stage_launcher(root, out, script, HERE)
    shutil.copyfile(HERE/'ablation_exec.py', out/'ablation_exec.py')
    shutil.copyfile(HERE/'ABLATION_VARIANT.json', out/'ABLATION_VARIANT.json')
    original_launcher = 'python -u '+shlex.quote(str(out/'native_terminal.py'))
    if script.count(original_launcher)!=1:raise ValueError('Native evaluator launcher changed')
    script = script.replace(original_launcher, 'python -u '+shlex.quote(str(out/'ablation_exec.py')))
    (out/'eval_bridge.sh').write_text(script,encoding='utf8')
    report=dict(source_identity=identity, staged_agent_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                original_agent_modified=False, stage=str(out), scope='Shared method adapter with fixed staging; generated only, no CARLA/model execution or formal approval')
    (out/'prepare_report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()
