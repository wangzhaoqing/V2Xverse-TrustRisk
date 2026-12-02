"""One declared recovery instance, physical reference only, no neural method."""
import argparse
import hashlib
import json
import traceback
from pathlib import Path
from run_physics import probe, MAP_SHA

def main():
    p=argparse.ArgumentParser();p.add_argument('--site',required=True);p.add_argument('--out',required=True)
    p.add_argument('--port',type=int,default=41000);a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    case=json.loads(Path(a.site).read_text(encoding='utf8'));errors=[];report=None;world=None;settings=None;weather=None;lights=[]
    try:
        import carla
        client=carla.Client('127.0.0.1',a.port);client.set_timeout(60.)
        world=client.get_world()
        if client.get_server_version()!='784d9b9f' or client.get_client_version()!=client.get_server_version():
            raise RuntimeError('CARLA identity mismatch')
        if hashlib.sha256(world.get_map().to_opendrive().encode()).hexdigest()!=MAP_SHA:
            raise RuntimeError('Town05 identity mismatch')
        if any(x.type_id.startswith(('vehicle.','walker.','sensor.','controller.')) for x in world.get_actors()):
            raise RuntimeError('World occupied; no actor deletion')
        settings=world.get_settings();weather=world.get_weather()
        if settings.synchronous_mode:raise RuntimeError('Existing synchronous tick owner')
        active=world.get_settings();active.synchronous_mode=True;active.fixed_delta_seconds=.05
        world.apply_settings(active);world.set_weather(carla.WeatherParameters.ClearNoon)
        for light in world.get_actors().filter('traffic.traffic_light*'):
            lights.append((light,light.get_state(),light.is_frozen()));light.set_state(carla.TrafficLightState.Green);light.freeze(True)
        ref=case['physical_reference_case']
        if ref['target_blueprint']!=case['target_blueprint'] or ref['target_speed_mps']!=case['target_speed_mps']:
            raise RuntimeError('Reference/runtime target blueprint or speed mismatch')
        if ref['declared_schedule']!=case['recovery_schedule']:raise RuntimeError('Reference/runtime schedule mismatch')
        if ref['target_path']!=case['target_path']:raise RuntimeError('Reference/runtime target path mismatch')
        route=ref['hold_path'] if case['recovery_case']=='R3B' else ref['ego_path']
        if route[0]!=case['ego_path'][0]:raise RuntimeError('Reference/runtime start mismatch')
        report=probe(world,carla,ref,case['recovery_case'],out/'probe')
        if not report['execution_complete'] or report['cleanup_errors']:errors.append('PHYSICAL_EXECUTION_FAILED')
    except Exception as exc:
        errors.append(repr(exc));(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
    finally:
        for light,st,fr in lights:
            try:light.set_state(st);light.freeze(fr)
            except Exception as exc:errors.append('RESTORE_LIGHT:'+repr(exc))
        if world is not None and weather is not None:
            try:world.set_weather(weather)
            except Exception as exc:errors.append('RESTORE_WEATHER:'+repr(exc))
        if world is not None and settings is not None and not settings.synchronous_mode:
            try:
                world.apply_settings(settings)
                actual=world.get_settings()
                if actual.synchronous_mode!=settings.synchronous_mode or actual.fixed_delta_seconds!=settings.fixed_delta_seconds:
                    raise RuntimeError('Settings restoration mismatch')
                if any(x.type_id.startswith(('vehicle.','walker.','sensor.','controller.')) for x in world.get_actors()):
                    raise RuntimeError('Residual actors after cleanup')
            except Exception as exc:errors.append('RESTORE_WORLD:'+repr(exc))
        checks={}
        if report:
            checks['initial_occupancy']=report['initial_occupancy_observed']
            checks['no_contact']=not report['collision_events'] and not report['sampled_overlap_frames']
            checks['sampled_driving_surface']=not report['outside_driving_frames']
            if case['recovery_case'] in ('R1A','R2B'):
                checks['release_and_progress']=report['release_command_observed'] and report['clear_time'] is not None and report['resume_time'] is not None
            elif case['recovery_case']=='R3A':
                checks['alternative_progress']=report['terminal']=='ROUTE_END'
            else:
                checks['held_occupied']=report['clear_time'] is None and report['stopped_while_occupied_frames']>=10 and report['terminal']=='HOLD_OBSERVATION_END'
        result=dict(candidate_id=case['candidate_id'],state=case['recovery_case'],errors=errors,
                    checks=checks,physical_reference_passed=bool(checks) and all(checks.values()) and not errors,
                    report=report,input_dropout_executed=False,formal_qualified=False,
                    scope='Physical substrate only; packet loss is tested at the shared input interface during method execution')
        (out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    if errors:raise SystemExit(2)

if __name__=='__main__':main()
