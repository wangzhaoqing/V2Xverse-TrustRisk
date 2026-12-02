"""Physical delayed reference; no torch/model or tested method is imported."""
import argparse,hashlib,json,math,os,time,traceback
from pathlib import Path
from motion import Follower
from ego_tracking import EgoFollower
from qualification import reference_action
from cut_reference import tail_anchor,continued_progress
from scene_geometry import trans
from startup import commit_spawned_actors
from reference_surface import capture
from protocol import phase,compare

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,v):Path(p).write_text(json.dumps(v,indent=2),encoding='utf8')

def main():
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=41000);a=p.parse_args()
    here=Path(__file__).resolve().parent;job=read(here/'PHYSICS_JOB.json');case=read(here/'site.json');clock=None;mode=job['mode']
    import carla
    from gho_scene import Scene,PilotEnd
    c=carla.Client('127.0.0.1',a.port);c.set_timeout(60.);world=c.get_world()
    if c.get_server_version()!='784d9b9f' or c.get_client_version()!=c.get_server_version():raise RuntimeError('CARLA identity mismatch')
    if any(x.type_id.startswith(('vehicle.','walker.','sensor.','controller.')) for x in world.get_actors()):raise RuntimeError('Occupied world')
    if hashlib.sha256(world.get_map().to_opendrive().encode()).hexdigest()!=case['opendrive_sha256']:raise RuntimeError('Map identity mismatch')
    settings=world.get_settings()
    if settings.synchronous_mode:raise RuntimeError('Existing tick owner')
    ego=None;scene=None;errors=[];restore=[];rows=[];terminal='TIME_LIMIT';prefix=[];applied=None;tail=None
    os.environ['TRUSTRISK_RSU_TRACE']=str(here/'PHY_timing.jsonl');os.environ['TRUSTRISK_METHOD_LABEL']='INDEPENDENT_RESPONSE_DELAY_REFERENCE'
    try:
        active=world.get_settings();active.synchronous_mode=True;active.fixed_delta_seconds=.05;world.apply_settings(active)
        ego=world.try_spawn_actor(world.get_blueprint_library().find(case['ego_blueprint']),trans(carla,case['ego_path'][0],.35))
        if ego is None:raise RuntimeError('Ego spawn failed')
        ego.apply_control(carla.VehicleControl(brake=1.));scene=Scene(world,ego)
        commit=commit_spawned_actors(world,[ego,scene.target,scene.occluder]);write(here/'startup_commit.json',commit)
        if not commit['success']:raise RuntimeError('Actor commit failed')
        driver=(EgoFollower if case['family']=='RTV' else Follower)(case['ego_path'])
        projector=Follower(case['ego_path']);anchor=tail_anchor(case) if case['family']=='CUT' else None
        with (here/'frames.jsonl').open('x') as stream:
            for i in range(3000):
                scene.tick();r=dict(scene.last_row);staging=r['staging']
                station=None
                if not staging and mode!='coast':
                    projector.index=min(range(len(case['ego_path'])-1),key=lambda k:(case['ego_path'][k]['x']-r['target']['x'])**2+(case['ego_path'][k]['y']-r['target']['y'])**2)
                    station,_=projector.locate(r['target'])
                    if anchor:station=continued_progress(anchor,r['target_s'],station)
                from physics_policy import action
                speed,brake,rule,use,clock=action(case,r,mode,clock,station)
                if use and applied is None:applied=dict(frame=r['frame'],elapsed=r['elapsed'])
                command,_,_,_=driver.command(r['ego'],speed,brake)
                ego.apply_control(carla.VehicleControl(**command))
                if scene.ticks%4==0:capture(scene,r)
                r.update(issued_control=command,delayed_reference_released=use,reference_rule=rule)
                rows.append(r);stream.write(json.dumps(r)+'\n')
                if r['sampled_obb_overlap']:time.sleep(.1)  # Drain async callbacks; no world tick or control change.
                if not staging:
                    clearance=r['ego']['ey']+1. if case['family']=='GHO' else 6.
                    target_passed=r['target_s']>=case['conflict_target_s']+(0. if case['family']=='CUT' else r['target']['ex']+clearance)
                    clear=target_passed and r['ego_s']>=case['post_turn_gate_ego_s']
                    if clear:
                        if tail is None:tail=(r['t'],r['ego_s'])
                        if r['t']-tail[0]>=10.-1e-6 or r['ego_s']-tail[1]>=20.-1e-6:terminal='EVENT_AND_TAIL_COMPLETE';break
                    else:tail=None
                if world.get_snapshot().frame!=r['frame']:raise RuntimeError('Concurrent tick owner')
                world.tick()
    except PilotEnd:
        terminal=scene.terminal['reason']
    except Exception as exc:
        errors.append(repr(exc));terminal='EXECUTION_FAILURE';(here/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
    finally:
        time.sleep(.1)
        if scene:
            try:scene.close();restore.extend(read(here/'PHY_scene_end.json').get('cleanup_errors',[]))
            except Exception as exc:restore.append(repr(exc))
        if ego:
            try:ego.destroy()
            except Exception as exc:restore.append(repr(exc))
        try:
            world.tick()
            if any(x.type_id.startswith(('vehicle.','walker.','sensor.','controller.')) for x in world.get_actors()):restore.append('Residual actors')
            world.apply_settings(settings)
        except Exception as exc:restore.append(repr(exc))
        from physical_review import evaluate
        def records(name):
            path=here/name
            return [json.loads(x) for x in path.read_text(encoding='utf8').splitlines()] if path.exists() else []
        receipt=here/'PHY_initial_velocity_setup.json'
        report=evaluate(case,rows,records('PHY_road_occupancy.jsonl'),records('PHY_reference_surface.jsonl'),
            scene.events if scene else [],terminal,scene.terminal if scene else None,errors,restore,mode,
            read(receipt) if receipt.exists() else {},clock,applied)
        write(here/'report.json',report);errors=report['errors']
    if errors or restore:raise SystemExit(2)

if __name__=='__main__':main()
