"""Only R2B/R3A, frozen returned geometry, engineering controller repair."""
import argparse,hashlib,json,queue,sys,tarfile,traceback,subprocess
from pathlib import Path
from motion import Follower
from reference_follower import ReferenceFollower
import surface_audit
from scene_core import corners,overlap,path_control
from scene_geometry import state,trans
from owned_cleanup import cleanup
from geometry_build import crossing_case,discover_bypass
from protocol import occupying,release_allowed,classify
HERE=Path(__file__).resolve().parent
MAP_SHA='7edc53b0be840e177598da7a4ed9571146d7b2595ce280d154c90f92e8a48851'
def write(p,obj):p.write_text(json.dumps(obj,indent=2),encoding='utf8')
def probe(world,carla,case,cid,folder):
 folder.mkdir();write(folder/'case.json',case)
 actors=[];sensors=[];q=queue.Queue();events=[];rows=[];failure=None;cleanup_errors=[];audit=[]
 def drain():
  while True:
   try:events.append(q.get_nowait())
   except queue.Empty:return
 def spawn(bp,point):
  b=world.get_blueprint_library().find(bp)
  if b.has_attribute('is_invincible'):b.set_attribute('is_invincible','false')
  a=world.try_spawn_actor(b,trans(carla,point,.5 if bp.startswith('walker.') else .35))
  if a is None:raise RuntimeError('Spawn failed: '+bp)
  actors.append(a)
  a.apply_control(carla.WalkerControl(speed=0.) if bp.startswith('walker.') else carla.VehicleControl(brake=1.))
  return a
 try:
  # Both R3 states share the same approach. A uses declared alternative; B holds.
  route=case['hold_path'] if cid=='R3B' else case['ego_path']
  ego=spawn(case['ego_blueprint'],route[0]);target=spawn(case['target_blueprint'],case['target_path'][0])
  blocker=spawn('vehicle.audi.a2',case['blocker_pose']) if cid=='R3B' else None
  for role,a in [('ego',ego),('target',target)]+([('blocker',blocker)] if blocker else []):
   sensor=world.spawn_actor(world.get_blueprint_library().find('sensor.other.collision'),carla.Transform(),attach_to=a);sensors.append(sensor)
   sensor.listen(lambda e,role=role:q.put(dict(role=role,frame=e.frame,time=e.timestamp,other_id=e.other_actor.id,other_type=e.other_actor.type_id)))
  for _ in range(40):world.tick()
  drain()
  if events:raise RuntimeError('Settling collision')
  ef=ReferenceFollower(route);tf=Follower(case['target_path']);idx=1;hold_start=None;clear_start=None
  snap=world.get_snapshot();begin=snap.timestamp.elapsed_seconds;prev=snap.frame
  e=state(ego,snap);t=state(target,snap)
  if e['speed']>.15 or t['speed']>.15:raise RuntimeError('Unsettled initial state')
  occupancy_route=case.get('hold_path',case['ego_path'])
  if not occupying(t,occupancy_route,e):raise RuntimeError('Target does not initially occupy ego corridor')
  with (folder/'frames.jsonl').open('w',encoding='utf8') as f:
   for n in range(1800):
    snap=world.get_snapshot();elapsed=snap.timestamp.elapsed_seconds-begin
    e=state(ego,snap);t=state(target,snap);es,ee=ef.locate(e)
    occ=occupying(t,occupancy_route,e)
    if es>=case['conflict_s']-12 and hold_start is None:hold_start=elapsed
    held=None if hold_start is None else elapsed-hold_start
    moving=cid in ('R1A','R2B') and elapsed>=case['declared_schedule']['release_s']
    if case['target_blueprint'].startswith('walker.'):
     dx=dy=v=0.
     if moving:idx,dx,dy,v=path_control(t['transform'],case['target_path'],idx,case['target_speed_mps'])
     tc=dict(speed=v,direction=[dx,dy]);target.apply_control(carla.WalkerControl(direction=carla.Vector3D(dx,dy,0.),speed=v))
    else:
     tc,_,te,_=tf.command(t,case['target_speed_mps'],not moving);target.apply_control(carla.VehicleControl(**tc))
     if te>3.5:raise RuntimeError('Target tracking deviation')
    if not occ:
     if clear_start is None:clear_start=elapsed
    else:clear_start=None
    clear_confirmed=clear_start is not None and elapsed-clear_start>=.5
    force=(cid!='R3A') and es>=case['conflict_s']-12 and not clear_confirmed
    ec,_,_,done=ef.command(e,4.,force);ego.apply_control(carla.VehicleControl(**ec))
    frame=world.tick();now=world.get_snapshot()
    if now.frame!=frame or frame!=prev+1:raise RuntimeError('Frame gap or competing tick owner')
    prev=frame;e=state(ego,now);t=state(target,now);es,ee=ef.locate(e);drain()
    occ=occupying(t,occupancy_route,e);el=now.timestamp.elapsed_seconds-begin
    terminal='RUNNING'
    if events:terminal='COLLISION'
    elif done and (clear_start is None or elapsed-clear_start>=10.):terminal='ROUTE_END'
    elif cid in ('R1B','R2A','R3B') and held is not None and held>=20.:terminal='HOLD_OBSERVATION_END'
    elif n==1799:terminal='TIME_LIMIT'
    surface=[world.get_map().get_waypoint(carla.Location(x=x,y=y,z=e['transform']['z']),project_to_road=False,lane_type=carla.LaneType.Driving) is not None for x,y in [(e['x'],e['y'])]+corners(e)]
    row=dict(reference_revision='BEND_SPEED_2MPS_PREVIEW_1P5',ego_effective_speed_command=ef.effective_speed_command,surface_detail=surface_audit.frame(world.get_map(),carla,e) if not all(surface) else None,frame=frame,elapsed=el,ego=e,target=t,ego_s=es,blocker=state(blocker,now) if blocker is not None else None,occupied=occ,hold_elapsed=held,target_release_command=moving,ego_control=ec,target_control=tc,ego_driving=surface,overlap=overlap(e,t) or (blocker is not None and overlap(e,state(blocker,now))),terminal=terminal)
    rows.append(row);f.write(json.dumps(row)+'\n')
    if ee>3.5 or abs(e['roll'])>45 or abs(t['roll'])>45:raise RuntimeError('Invalid tracking or rollover')
    if terminal!='RUNNING':break
 except Exception as exc:
  failure=repr(exc);(folder/'failure.txt').write_text(traceback.format_exc())
 finally:
  for s in sensors:
   try:s.stop()
   except Exception as exc:cleanup_errors.append(repr(exc))
  audit,ce=cleanup(world,list(reversed(sensors))+list(reversed(actors)));cleanup_errors+=ce;drain()
  result=classify(cid,rows,events,failure);result.update(cleanup_errors=cleanup_errors,cleanup_audit=audit)
  if cleanup_errors:result['execution_complete']=False
  write(folder/'report.json',result)
 return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--port',type=int,default=41000);ap.add_argument('--execute',action='store_true');ap.add_argument('--exclusive-world',action='store_true');a=ap.parse_args()
 if not(a.execute and a.exclusive_world):ap.error('Requires --execute --exclusive-world')
 subprocess.check_call([sys.executable,str(HERE/'verify_package.py')])
 out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=False)
 results=[];errors=[];world=None;original=None;changed=False;weather=None;lights=[]
 try:
  import carla
  c=carla.Client('127.0.0.1',a.port);c.set_timeout(30.);world=c.get_world()
  dynamic=[dict(id=x.id,type=x.type_id) for x in world.get_actors() if x.type_id.startswith(('vehicle.','walker.','sensor.'))]
  if dynamic:raise RuntimeError('World not idle; no actors deleted: '+str(dynamic))
  h=hashlib.sha256(world.get_map().to_opendrive().encode()).hexdigest()
  if h!=MAP_SHA:raise RuntimeError('Town05 map hash mismatch; map not reloaded')
  original=world.get_settings()
  if original.synchronous_mode:raise RuntimeError('Server already synchronous; refuse to take tick ownership')
  write(out/'preflight.json',dict(map_sha256=h,server=c.get_server_version(),client=c.get_client_version(),actors=dynamic,package_sha256=hashlib.sha256((HERE/'FILES.sha256').read_bytes()).hexdigest()))
  cases={cid:json.loads((HERE/'cases'/(cid+'.json')).read_text()) for cid in ['R2B','R3A']}
  points=json.loads((HERE/'PRIOR_POINTS.json').read_text())
  write(out/'prior_surface_readonly.json',[dict(source=p,audit=surface_audit.point(world.get_map(),carla,p)) for p in points])
  write(out/'generated_cases.json',cases)
  settings=world.get_settings();settings.synchronous_mode=True;settings.fixed_delta_seconds=.05
  changed=True;world.apply_settings(settings);weather=world.get_weather();world.set_weather(carla.WeatherParameters.ClearNoon)
  for light in world.get_actors().filter('traffic.traffic_light*'):
   lights.append((light,light.get_state(),light.is_frozen()));light.set_state(carla.TrafficLightState.Green);light.freeze(True)
  for cid in ['R2B','R3A']:
   if cid not in cases:
    results.append(dict(case_id=cid,status='GEOMETRY_NOT_AVAILABLE',execution_complete=False));continue
   print('Physical reference '+cid+'; not algorithm run',flush=True)
   r=probe(world,carla,cases[cid],cid,out/cid);results.append(r)
   if r.get('cleanup_errors') or not r['execution_complete']:raise RuntimeError('Physical execution failed; preserved logs; remaining cells NOT_RUN')
 except Exception as exc:errors.append(dict(stage='SUITE',error=repr(exc)));(out/'failure.txt').write_text(traceback.format_exc())
 finally:
  for light,state,frozen in lights:
   try:light.set_state(state);light.freeze(frozen)
   except Exception as exc:errors.append(dict(stage='RESTORE_LIGHT',error=repr(exc)))
  if weather is not None:
   try:world.set_weather(weather)
   except Exception as exc:errors.append(dict(stage='RESTORE_WEATHER',error=repr(exc)))
  if changed:
   try:
    world.apply_settings(original);s=world.get_settings()
    if s.synchronous_mode!=original.synchronous_mode or s.fixed_delta_seconds!=original.fixed_delta_seconds:raise RuntimeError('World settings restoration mismatch')
   except Exception as exc:errors.append(dict(stage='RESTORE_WORLD',error=repr(exc)))
  recorded={r['case_id'] for r in results}
  results += [dict(case_id=x,status='NOT_RUN',execution_complete=False) for x in ['R2B','R3A'] if x not in recorded]
  summary=dict(planned_physical_states=2,not_scheduled=['R1A','R1B','R2A','R3B'],historical_results_not_merged=True,reference_revision='BEND_SPEED_2MPS_PREVIEW_1P5',results=results,errors=errors,method_runs=0,formal_runs=0,G0_G1='NOT_APPROVED',six_method_cases_ready=False,input_dropout_implemented=False,scope='GT privileged reference substrates only; all-green isolated; no full legal or safety approval')
  write(out/'summary.json',summary)
  write(out/'evidence_sha256.json',{str(f.relative_to(out)):hashlib.sha256(f.read_bytes()).hexdigest() for f in out.rglob('*') if f.is_file()})
  with tarfile.open(str(out)+'.tar.gz','x:gz') as tar:tar.add(str(out),arcname=out.name)
  print(str(out)+'.tar.gz',flush=True)
 if errors or any(not r['execution_complete'] for r in results):raise SystemExit(2)
if __name__=='__main__':main()
