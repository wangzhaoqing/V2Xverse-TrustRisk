"""No neural model. Owns one 20Hz physical probe and only its spawned actors."""
import argparse,hashlib,os,time,traceback
from pathlib import Path
from calibration_rules import read,write,rows,review,reference_action,speed_command,visibility,MAP_SHA

def main():
 p=argparse.ArgumentParser();p.add_argument('--port',type=int,required=True)
 p.add_argument('--mode',choices=['ego_solo','target_solo','coast','reference'],required=True);a=p.parse_args()
 here=Path(__file__).resolve().parent;case=read(here/'site.json')
 import carla
 from gho_scene import Scene,PilotEnd
 from motion import Follower,lengths
 from ego_tracking import EgoFollower
 from scene_geometry import trans,state
 from startup import commit_spawned_actors
 from reference_surface import capture
 import placement_guard
 client=carla.Client('127.0.0.1',a.port);client.set_timeout(60.)
 world=client.get_world()
 if any(x.type_id.startswith(('vehicle.','walker.','sensor.','controller.')) for x in world.get_actors()):raise RuntimeError('Occupied world; no unknown actor deletion')
 if hashlib.sha256(world.get_map().to_opendrive().encode()).hexdigest()!=MAP_SHA:raise RuntimeError('Map identity mismatch; no reload')
 if client.get_client_version()!=client.get_server_version():raise RuntimeError('CARLA version mismatch')
 original=world.get_settings();weather=world.get_weather();scene=None;ego=None;terminal='TIME_LIMIT'
 errors=[];restore=[];tail=None;solo_stopped=0
 os.environ['TRUSTRISK_RSU_TRACE']=str(here/'PHY_timing.jsonl')
 os.environ['TRUSTRISK_METHOD_LABEL']='INDEPENDENT_LAYOUT_CALIBRATION'
 placement_guard.configure(world)
 try:
  active=world.get_settings();active.synchronous_mode=True;active.fixed_delta_seconds=.05;world.apply_settings(active)
  ego=world.try_spawn_actor(world.get_blueprint_library().find(case['ego_blueprint']),trans(carla,case['ego_path'][0],.35))
  if ego is None:raise RuntimeError('Ego spawn failed')
  ego.apply_control(carla.VehicleControl(brake=1.));scene=Scene(world,ego)
  commit=commit_spawned_actors(world,[ego,scene.target,scene.occluder]);write(here/'startup_commit.json',commit)
  if not commit['success']:raise RuntimeError('Spawn commit failed')
  follower=(EgoFollower if case['family']=='RTV' else Follower)(case['ego_path'])
  projection=Follower(case['ego_path']);last_target_command=False
  metadata={}
  for role,actor in [('ego',ego),('target',scene.target),('occluder',scene.occluder)]:
   if actor is None:continue
   bb=actor.bounding_box
   metadata[role]=dict(id=actor.id,type_id=actor.type_id,
    extent={k:getattr(bb.extent,k) for k in ['x','y','z']},
    location={k:getattr(bb.location,k) for k in ['x','y','z']},
    rotation={k:getattr(bb.rotation,k) for k in ['pitch','yaw','roll']})
  write(here/'body_metadata.json',metadata)
  with (here/'diagnostics.jsonl').open('w') as stream:
   import json
   for _ in range(2400):
    staging=scene.tick();row=dict(scene.last_row);settling=scene.ticks<=40
    row['target_on_ego_s'],_=projection.locate(row['target'])
    if scene.ticks==40:
     from spawn_validation import settled
     target=row['target'];pose=target['transform']
     surface=world.get_map().get_waypoint(carla.Location(x=pose['x'],y=pose['y'],z=case['target_path'][0]['z']),project_to_road=False,lane_type=carla.LaneType.Any)
     audit=settled(case,target,surface.transform.location.z if surface is not None else None)
     write(here/'settled_target.json',audit)
     if not audit['settled']:raise RuntimeError('Walker did not settle at declared initial XY')
    speed=speed_command(case,row);brake=staging or a.mode=='target_solo';rule='NO_HAZARD_AVOIDANCE'
    if a.mode=='reference':
     speed,hold,rule=reference_action(case,row);brake=brake or hold
    command,_,_,done=follower.command(row['ego'],speed,brake)
    ego.apply_control(carla.VehicleControl(**command))
    sampled=scene.ticks%4==0 or (not settling and row['target_motion_commanded'] and not last_target_command)
    if sampled:capture(scene,dict(row,staging=settling))
    last_target_command=row['target_motion_commanded']
    occluded=None
    if scene.occluder is not None:
     occluded=visibility(row['ego'],row['target'],state(scene.occluder,world.get_snapshot()))
    row.update(settling=settling,sampled_surface=sampled,issued_control=command,
     speed_command=speed,rule=rule,mode=a.mode,centre_ray_occluded=occluded)
    stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
    if world.get_snapshot().frame!=row['frame']:raise RuntimeError('Concurrent tick owner detected')
    if not settling:
     if a.mode in ['ego_solo','target_solo']:
      role='ego' if a.mode=='ego_solo' else 'target'
      path=case[role+'_path'];goal=lengths(path)[-1]-1.5
      stopped=row[role+'_s']>=goal and row[role]['speed']<.15
      solo_stopped=solo_stopped+1 if stopped else 0
      if solo_stopped>=10:terminal='SOLO_PATH_COMPLETE';break
     else:
      cleared=row['target_s']>=case['target_exit_s'] and row['ego_s']>=case['post_turn_gate_ego_s']
      if cleared:
       if tail is None:tail=(row['t'],row['ego_s'])
       if row['t']-tail[0]>=10.-1e-6 or row['ego_s']-tail[1]>=20.-1e-6:
        terminal='EXIT_AND_TAIL_COMPLETE';break
      else:tail=None
    world.tick()
 except PilotEnd:
  terminal=scene.terminal['reason']
 except Exception as exc:
  terminal='EXECUTION_FAILURE';errors.append(repr(exc));(here/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
 finally:
  time.sleep(.1)
  if scene:
   try:scene.close();restore.extend(read(here/'PHY_scene_end.json').get('cleanup_errors',[]))
   except Exception as exc:restore.append('Scene cleanup: '+repr(exc))
  if ego:
   try:ego.destroy()
   except Exception as exc:restore.append('Ego cleanup: '+repr(exc))
  try:
   world.tick()
   remaining=[dict(id=x.id,type=x.type_id) for x in world.get_actors() if x.type_id.startswith(('vehicle.','walker.','sensor.','controller.'))]
   if remaining:restore.append('Residual actors; no unknown deletion: '+str(remaining))
   world.set_weather(weather);world.apply_settings(original)
   actual=world.get_settings()
   if actual.synchronous_mode!=original.synchronous_mode or actual.fixed_delta_seconds!=original.fixed_delta_seconds:restore.append('World settings mismatch')
  except Exception as exc:restore.append('World restoration: '+repr(exc))
  report=review(here,case,a.mode,terminal,errors,restore)
  report.update(server_version=client.get_server_version(),client_version=client.get_client_version())
  write(here/'report.json',report)
 if errors or restore:raise SystemExit(2)

if __name__=='__main__':main()
