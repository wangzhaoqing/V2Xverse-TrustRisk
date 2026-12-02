"""Stage a separate development agent and run one native CARLA evaluation."""
import argparse
from contextlib import contextmanager, ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FREEZE = ROOT / 'results/trustrisk_main_completion_r4_20261028_021930/freeze'
sys.path.insert(0, str(FREEZE / 'runtime'))

COMMAND_POSTPROCESS_SOURCE = 'simulation/leaderboard/team_code/pnp_infer_action_e2e.py'
COMMAND_POSTPROCESS_SHA256 = 'de1b2c313aceed81d4f2c0c1fd3994cbbba00539077776395191bfeb83878af8'
COMMAND_POSTPROCESS = dict(contract='pnp_final_command_normalization_v1',
    source_relative_path=COMMAND_POSTPROCESS_SOURCE, source_sha256=COMMAND_POSTPROCESS_SHA256,
    brake_deadband=.05, throttle_cutoff=.1, strict=True)
COMMAND_POSTPROCESS_SNAPSHOT = 'actual_command_postprocess_source.py'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def replace_once(text, needle, replacement):
    if text.count(needle) != 1:
        raise ValueError('Incompatible staging template: ' + needle)
    return text.replace(needle, replacement)


def stage_command_postprocess_evidence(directory, manifest):
    """Pin the unchanged outer actuator adapter; copy evidence, never import it."""
    declared = manifest.get('native_command_postprocess')
    if declared is None:
        return None
    if declared != COMMAND_POSTPROCESS:
        raise ValueError('Unsupported native command postprocess identity')
    source = ROOT / COMMAND_POSTPROCESS_SOURCE
    if digest(source) != COMMAND_POSTPROCESS_SHA256:
        raise ValueError('Native command postprocess source identity mismatch')
    target = Path(directory) / COMMAND_POSTPROCESS_SNAPSHOT
    if target.exists():
        raise ValueError('Preserve existing command postprocess evidence')
    shutil.copyfile(str(source), str(target))
    return dict(COMMAND_POSTPROCESS, staged_source=COMMAND_POSTPROCESS_SNAPSHOT)


def stage_command_context_observations(directory):
    """Record exact decision/route flags without changing the delegated call."""
    observer = Path(directory) / 'speed_probe.py'
    source = replace_once(observer.read_text(),
        '                                  level=int(result.level),state=str(result.state),',
        '                                  level=int(result.level),state=str(result.state),\n'
        '                                  control_mode=str(result.control_mode),\n'
        "                                  physical_execution=bool(getattr(result,'physical_execution',False)),")
    source = replace_once(source,
        '                            physical_execution=physical,decision=decision,',
        '                            physical_execution=physical,decision=decision,\n'
        "                            trust_risk_enabled=bool(route_info.get('trust_risk_enabled',False)),\n"
        "                            trust_risk_control_mode=str(route_info.get('trust_risk_control_mode','off')),")
    compile(source, str(observer), 'exec')
    observer.write_text(source)


def stage_prefix_observations(directory):
    """Add independent exact-frame own-motion fields to the staged logger."""
    observer=Path(directory)/'scene_geometry.py'
    source=observer.read_text()
    if 'angular_velocity_degrees_per_s' in source:
        raise ValueError('Incompatible staging template: prefix observations already staged')
    source=replace_once(source,
        '    tf, v, bb = item.get_transform(), item.get_velocity(), actor.bounding_box',
        '    tf, v, bb = item.get_transform(), item.get_velocity(), actor.bounding_box\n'
        '    angular = item.get_angular_velocity()')
    source=replace_once(source,
        '                speed=math.sqrt(v.x*v.x + v.y*v.y + v.z*v.z), vx=v.x, vy=v.y,',
        '                speed=math.sqrt(v.x*v.x + v.y*v.y + v.z*v.z), vx=v.x, vy=v.y, vz=v.z,\n'
        '                velocity_world=dict(x=v.x,y=v.y,z=v.z),\n'
        '                angular_velocity_degrees_per_s=dict(x=angular.x,y=angular.y,z=angular.z),')
    compile(source,str(observer),'exec')
    observer.write_text(source)


def scene_preflight(world, carla, case, route, case_sha256, surface_check):
    """Use the frozen runner's route contract for recovery schedule cases."""
    if (not route.get('accepted') or route.get('case_sha256') != case_sha256
            or route.get('map_sha256') != case['opendrive_sha256']):
        raise ValueError('Invalid published navigation route identity')
    if 'recovery_schedule' in case:
        return dict(applicable=True, accepted=True, contract='FROZEN_RECOVERY_PUBLISHED_ROUTE',
                    case_sha256=case_sha256, map_sha256=route['map_sha256'],
                    scope='Frozen recovery runner uses the accepted native interpolation route; '
                          'the ordinary RTV mapped-crosswalk contract does not apply.')
    result = surface_check(world, carla, case)
    if result.get('applicable') and not result.get('accepted'):
        raise ValueError('Route surface preflight failed')
    return result


@contextmanager
def live_view(directory, port):
    if port is None:
        yield
        return
    viewer = subprocess.Popen([sys.executable, str(HERE/'l2_field/viewer.py'), str(directory),
                               '--port', str(port)], stdout=subprocess.PIPE, universal_newlines=True)
    try:
        url = viewer.stdout.readline().strip()
        if not url:
            raise RuntimeError('L2 viewer failed to bind the requested loopback port')
        print('L2 live view ' + url, flush=True)
        yield
    finally:
        viewer.terminate()
        viewer.wait()
        viewer.stdout.close()


def main():
    import carla
    from evaluator_capture import launch
    from alignment import surface_preflight
    p = argparse.ArgumentParser()
    p.add_argument('--case', default='GHO_Q03')
    p.add_argument('--condition', choices=['C0', 'C1'], default='C0')
    p.add_argument('--port', type=int, default=41000)
    p.add_argument('--out', required=True, type=Path)
    variant = p.add_mutually_exclusive_group()
    variant.add_argument('--l2-field', action='store_true', help='Cooperative field with the time-indexed L2 planner by default')
    variant.add_argument('--optimize', action='store_true', help='Enable checked public-route progress')
    p.add_argument('--policy-dir', type=Path, default=None,
                   help='Select an explicit policy directory for this evaluation')
    p.add_argument('--view-port', type=int, help='Serve the live L2 view during evaluation (0 chooses a free port)')
    p.add_argument('--show-bev',action='store_true',help='Draw the ego-up Pygame scene on each CARLA step')
    p.add_argument('--no-field-window', action='store_true', help='Run without the live desktop window')
    p.add_argument('--keep-field-window', action='store_true', help='Keep the desktop field visible after evaluation')
    field_mode = p.add_mutually_exclusive_group()
    field_mode.add_argument('--field-planner',action='store_true',help='Compatibility flag: --l2-field already enables the time-indexed planner')
    field_mode.add_argument('--legacy-field-planner',action='store_true',help='Opt out of the default lattice and use the previous L2 field planner')
    p.add_argument('--adaptive-bypass',action='store_true',help='Search checked smooth low-speed legal lane candidates')
    p.add_argument('--measure-field', action='store_true',
                   help='Write the full field campaign measurement after the native run')
    a = p.parse_args()
    if a.measure_field and not a.l2_field:
        p.error('--measure-field requires --l2-field')
    if a.field_planner and not a.l2_field:
        p.error('--field-planner requires --l2-field')
    if a.legacy_field_planner and not a.l2_field:
        p.error('--legacy-field-planner requires --l2-field')
    if a.adaptive_bypass and not a.l2_field:
        p.error('--adaptive-bypass requires --l2-field')
    if a.view_port is not None and (not a.l2_field or not 0 <= a.view_port <= 65535):
        p.error('--view-port requires --l2-field and a port between 0 and 65535')
    a.field_planner = bool(a.l2_field and not a.legacy_field_planner)
    if a.policy_dir is None:
        a.policy_dir = HERE/'variants/progressive_l2' if a.field_planner else HERE
    a.policy_dir = a.policy_dir.resolve()
    policy_manifest=read(a.policy_dir/'policy_manifest.json') if (a.policy_dir/'policy_manifest.json').exists() else {}
    if policy_manifest and (not a.field_planner or policy_manifest.get('contract')!='field_continuous_collision_v1'):
        p.error('This policy manifest requires the progressive --l2-field planner')
    d = FREEZE / 'runtime'
    manifest = read(d / 'CASE_MANIFEST.json')
    if a.case not in manifest:
        p.error('Unknown frozen case')
    out = a.out.resolve()
    site = FREEZE / 'cases' / (a.case + '.json')
    if digest(site) != manifest[a.case]:
        raise ValueError('Case identity mismatch')
    c = carla.Client('127.0.0.1', a.port)
    c.set_timeout(60)
    if c.get_client_version() != '784d9b9f' or c.get_server_version() != c.get_client_version():
        raise ValueError('CARLA build mismatch')
    world = c.get_world()
    if any(x.type_id.startswith(('vehicle.', 'walker.', 'sensor.')) for x in world.get_actors()):
        raise RuntimeError('Test needs an empty, dedicated CARLA world')
    case = read(site)
    if hashlib.sha256(world.get_map().to_opendrive().encode()).hexdigest() != case['opendrive_sha256']:
        raise ValueError('Load the case map before evaluation')
    route = d / 'PUBLISHED_ROUTES' / (a.case + '.json')
    screen = scene_preflight(world, carla, case, read(route), digest(site), surface_preflight)
    for script, args in [('verify_package.py', []), ('prepare_methods.py',
            ['--root', str(ROOT), '--out', str(out), '--site', str(site)])]:
        subprocess.check_call([sys.executable, str(d / script)] + args)
    (out/'scene_preflight.json').write_text(json.dumps(screen, indent=2))
    shutil.copyfile(str(route), str(out / 'navigation_route.json'))
    original = out / 'tr_rsu_agent.py'
    if digest(original) != read(d / 'CHECK_PLAN.json')['staged_agent_sha256']:
        raise ValueError('Parent M2 agent identity mismatch')
    for filename in ('risk_field.py', 'live_policy.py', 'planning.py'):
        shutil.copyfile(str(a.policy_dir / filename), str(out / filename))
    if (a.policy_dir/'single_source.py').exists():
        shutil.copyfile(str(a.policy_dir/'single_source.py'), str(out/'single_source.py'))
    agent = out / 'risk_field_agent.py'
    marker = '        recovery_candidate.install(self)'
    adapter = 'live_policy'
    if a.l2_field:
        adapter = 'l2_field.online'
        dest = out / 'l2_field'
        dest.mkdir()
        from l2_field.staging import stage
        if policy_manifest:
            import importlib.util
            staging=a.policy_dir/policy_manifest['staging']
            spec=importlib.util.spec_from_file_location('progressive_policy_staging',str(staging))
            derived=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(derived)
            stage=derived.stage
        stage(ROOT, dest)
        if policy_manifest.get('execution_controller'):
            if policy_manifest['execution_controller'] not in ('L2_GEOMETRIC_ACCEL_V1','L2_GEOMETRIC_ACCEL_V2'):
                raise ValueError('Unsupported progressive execution controller')
            derived.stage_navigation(out)
        if policy_manifest.get('native_command_postprocess') is not None:
            stage_command_context_observations(out)
        if 'execution_prefix.py' in policy_manifest.get('extra_modules',[]):
            # Independent exact-frame observations for prefix verification.
            # This changes the staged logger only, never the frozen scenario
            # source or the policy's delivered perception/prediction inputs.
            stage_prefix_observations(out)
        for name in ('__init__.py', 'online.py', 'field.py', 'planner.py', 'bypass.py', 'stationary_blocker.py') + (('risk_planner.py',) if a.field_planner else ()):
            shutil.copyfile(str(a.policy_dir/'l2_field'/name), str(dest/name))
        if a.field_planner and (a.policy_dir/'l2_field/corridor.py').exists():
            shutil.copyfile(str(a.policy_dir/'l2_field/corridor.py'),str(dest/'corridor.py'))
        if a.field_planner and (a.policy_dir/'l2_field/handoff.py').exists():
            shutil.copyfile(str(a.policy_dir/'l2_field/handoff.py'),str(dest/'handoff.py'))
        for name in policy_manifest.get('extra_modules',[]):
            if Path(name).name!=name or not name.endswith('.py'):
                raise ValueError('Invalid progressive module name')
            shutil.copyfile(str(a.policy_dir/'l2_field'/name),str(dest/name))
    agent.write_text(replace_once(original.read_text(), marker,
        f'        import {adapter}\n        {adapter}.install(self, ego_data, rsu_data, bridge_now, input_data["lidar_0"][0], CarlaDataProvider.get_world().get_snapshot().frame)\n' + marker))
    if a.optimize:
        shutil.copyfile(str(a.policy_dir/'route_progress.py'), str(out/'route_progress.py'))
        agent.write_text(replace_once(agent.read_text(), marker,
                         '        import route_progress\n        route_progress.install(self)\n' + marker))
    script = out / 'eval_research.sh'
    script.write_text(replace_once((out / 'eval_bridge.sh').read_text(), str(original), str(agent)))
    tag = 'risk_field_' + a.case + '_' + a.condition + '_' + uuid.uuid4().hex[:10]
    env = {k: v for k, v in os.environ.items() if not k.startswith(('TRUSTRISK_', 'JUNE_', 'MONTH3_'))}
    env.pop('LD_LIBRARY_PATH', None)
    env.update(TRUSTRISK_ENABLED='1', TRUSTRISK_MODE='perception', TRUSTRISK_METHOD_LABEL='M2',
               CUDA_LAUNCH_BLOCKING=os.environ.get('CUDA_LAUNCH_BLOCKING','1'), TRUSTRISK_RECOVERY_CANDIDATE='1',
               TRUSTRISK_NAV_ROUTE=str(out / 'navigation_route.json'),
               TRUSTRISK_RSU_DELAY_S='0' if a.condition == 'C0' else '0.4',
               TRUSTRISK_RSU_TRACE=str(out / ('M2_' + a.condition + '_timing.jsonl')))
    if a.field_planner:
        env['TRUSTRISK_FIELD_PLANNER']='1'
    if a.adaptive_bypass:
        env['TRUSTRISK_ADAPTIVE_BYPASS'] = '1'
    if a.l2_field:
        recording = out/'carla_recording'
        recording.mkdir()
        env['RECORD_PATH'] = str(recording)
        launcher = out/'native_terminal.py'
        # Derive the display-only spectator update in the staged evaluator.
        # The scenario manager still owns every simulation tick and vehicle control.
        camera_hook = """    import inspect
    import re
    from textwrap import dedent
    import leaderboard.scenarios.scenario_manager as scene_module
    source = dedent(inspect.getsource(ScenarioManager._tick_scenario))
    old_camera = r'ego_trans\\.location \\+ carla\\.Location\\(z=50\\),\\s*carla\\.Rotation\\(pitch=-90\\)'
    new_camera = ('ego_trans.location - ego_trans.get_forward_vector()*8 + carla.Location(z=5),'
                  'carla.Rotation(pitch=-20, yaw=ego_trans.rotation.yaw)')
    source, replacements = re.subn(old_camera,new_camera,source)
    if replacements != 1:
        raise RuntimeError('Unexpected spectator update in scenario manager')
    namespace = dict(vars(scene_module))
    exec(compile(source, '<live_spectator>', 'exec'),namespace)
    ScenarioManager._tick_scenario = namespace['_tick_scenario']
"""
        launcher.write_text(replace_once(launcher.read_text(),
            '    ScenarioManager._tick_scenario = make_tick(',
            camera_hook+'    ScenarioManager._tick_scenario = make_tick('))
        hook = """    original_load = ScenarioManager.load_scenario
    def record_clock(manager, *args, **kwargs):
        snap = CarlaDataProvider.get_world().get_snapshot()
        path = Path(os.environ['RECORD_PATH'])/'clock.json'
        path.write_text(json.dumps(dict(world_frame=snap.frame, dt=snap.timestamp.delta_seconds)))
        return original_load(manager, *args, **kwargs)
    ScenarioManager.load_scenario = record_clock
"""
        launcher.write_text(replace_once(launcher.read_text(), '    original_stdout = sys.stdout',
                                         hook+'    original_stdout = sys.stdout'))
    if a.show_bev:
        shutil.copytree(HERE/'bev',out/'bev',ignore=shutil.ignore_patterns('__pycache__','test_*.py'))
        shutil.copyfile(ROOT/'carla/PythonAPI/examples/no_rendering_mode.py',out/'bev/official_painter.py')
        launcher = out/'native_terminal.py'
        anchor = '    ScenarioManager._tick_scenario = make_tick('
        hook = ('    from bev.leaderboard_view import install as install_bev\n'
                '    from leaderboard.autoagents.agent_wrapper import AgentWrapper\n'
                '    install_bev(ScenarioManager, AgentWrapper, CarlaDataProvider)\n')
        launcher.write_text(replace_once(launcher.read_text(),anchor,hook+anchor))
        probe = out/'speed_probe.py'
        source = replace_once(probe.read_text(),'                return result',
            "                if index==0:\n                    save_selection(agent,kwargs.get('ego_actor'),result)\n                return result")
        source = replace_once(source,'                output=original(route_info)',
            "                output=original(route_info)\n                if index==0:\n                    save_controller_plan(agent,plain(route_info['waypoints']))")
        probe.write_text('from bev.leaderboard_view import save_selection, save_controller_plan\n'+source)
    identity = {x.name: digest(x) for x in [agent, original, script, out/'site.json',
                out/'navigation_route.json', out/'live_policy.py', out/'risk_field.py', out/'planning.py']}
    if a.show_bev:
        for file in list((out/'bev').glob('*.py'))+[out/'speed_probe.py',out/'native_terminal.py']:
            identity[str(file.relative_to(out))] = digest(file)
    if a.optimize:
        identity['route_progress.py'] = digest(out/'route_progress.py')
    if (out/'single_source.py').exists():
        identity['single_source.py'] = digest(out/'single_source.py')
    if a.l2_field:
        identity['native_terminal.py'] = digest(out/'native_terminal.py')
        identity.update({str(f.relative_to(out)): digest(f) for f in (out/'l2_field').glob('*.py')})
    if policy_manifest:
        if 'route_corridor.py' in policy_manifest.get('extra_modules',[]):
            if digest(out/'Town05_geometry.xodr') != case['opendrive_sha256']:
                raise ValueError('Published route corridor map identity mismatch')
            identity['Town05_geometry.xodr'] = digest(out/'Town05_geometry.xodr')
        if 'execution_prefix.py' in policy_manifest.get('extra_modules',[]):
            identity['scene_geometry.py']=digest(out/'scene_geometry.py')
        if policy_manifest.get('execution_controller'):
            identity['navigation_control.py']=digest(out/'navigation_control.py')
            identity['agent.yaml']=digest(out/'agent.yaml')
        shutil.copyfile(str(a.policy_dir/'policy_manifest.json'),str(out/'policy_manifest.json'))
        identity['policy_manifest.json']=digest(out/'policy_manifest.json')
    command_postprocess = stage_command_postprocess_evidence(out, policy_manifest)
    if command_postprocess is not None:
        identity[COMMAND_POSTPROCESS_SNAPSHOT] = digest(out / COMMAND_POSTPROCESS_SNAPSHOT)
        identity['speed_probe.py'] = digest(out / 'speed_probe.py')
    variant_name = 'M2+L2CooperativeField' if a.l2_field else ('M2+RiskField+Progress' if a.optimize else 'M2+RiskField')
    (out/'development_identity.json').write_text(json.dumps(dict(variant=variant_name, policy_directory=str(a.policy_dir),
                    contract=policy_manifest.get('contract'),
                    braking_source=policy_manifest.get('braking_source'),
                    execution_tube_model=policy_manifest.get('execution_tube_model'),
                    execution_controller=policy_manifest.get('execution_controller'),
                    native_command_postprocess=command_postprocess,
                    native_parent_sha256=digest(ROOT/'simulation/leaderboard/team_code/trustrisk/multilevel_decision.py'),
                    native_geometry_sha256=digest(ROOT/'simulation/leaderboard/team_code/trustrisk/physical_geometry.py'),
                    runner_sha256=digest(Path(__file__)), adaptive_bypass=a.adaptive_bypass, field_planner=a.field_planner,
                    case=a.case, condition=a.condition, sha256=identity), indent=2))
    with ExitStack() as stack:
        stack.enter_context(live_view(out, a.view_port))
        if a.l2_field and not a.no_field_window and os.environ.get('DISPLAY'):
            window = subprocess.Popen([sys.executable, str(HERE/'l2_field/desktop.py'), str(out),
                                       '--follow-camera'],start_new_session=a.keep_field_window)
            if not a.keep_field_window:
                stack.callback(window.wait)
                stack.callback(window.terminate)
        proc, _ = launch(ROOT, out, ROOT / 'results' / ('results_driving_' + tag),
                         ['bash', str(script), '0', str(a.port), tag, '0', 'codriving_local_8_10', ''], env)
    if proc.returncode:
        raise SystemExit(proc.returncode)
    from compare import summarize
    report = summarize(out)
    if a.l2_field:
        if not any(p.stat().st_size for p in recording.glob('*.log')):
            raise RuntimeError('CARLA recording missing')
        (out/'field_audit.json').write_text(json.dumps(report, indent=2))
    if a.measure_field:
        from field_campaign import measure, save
        measurement = measure(out, world.get_map(), summary=report)
        measurement['field_audit_sha256'] = digest(out/'field_audit.json')
        save(out/'measurement.json', measurement)
    print(json.dumps(report, indent=2))
    if not all(report['checks'].values()):
        raise SystemExit(2)
    if report['native_status'] != 'Completed' or any(report['collisions'].values()):
        raise SystemExit(3)


if __name__ == '__main__':
    main()
