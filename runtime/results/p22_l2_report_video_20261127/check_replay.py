import json, math, pathlib, queue
import carla

d=pathlib.Path('results/progressive_l2_20261117/trials/p22/GHO_Q09/C1/run').resolve()
rec=d/'carla_recording/RouteScenario_0_rep0.log'
base=json.loads((d/'carla_recording/clock.json').read_text())['world_frame']
rows=[json.loads(x) for x in (d/'M2_C1_scene.jsonl').open()]
old={x['frame']-base:x for x in rows}
c=carla.Client('127.0.0.1',41880)
c.set_timeout(60)
if c.get_world().get_map().name.split('/')[-1]!='Town05':
 world=c.load_world('Town05')
else:
 world=c.get_world()
cfg=world.get_settings()
cfg.synchronous_mode=True;cfg.fixed_delta_seconds=.05;cfg.no_rendering_mode=False
world.apply_settings(cfg)
print(c.replay_file(str(rec),0.,0.,0),flush=True)
cam=None
im=queue.Queue()
try:
 for tick in range(1,425):
  value=world.tick()
  if tick in (1,2,3,50,100,250,398,404,405,410,420):
   actors=world.get_actors().filter('vehicle.*')
   e=next((x for x in actors if x.attributes.get('role_name','').startswith('hero')),None)
   if e:
    t=world.get_snapshot().find(e.id).get_transform()
    near=[(j,math.hypot(t.location.x-old[j]['ego']['transform']['x'],t.location.y-old[j]['ego']['transform']['y'])) for j in range(tick-4,tick+5) if j in old]
    print(tick,value,e.id,str(t.location),sorted(near,key=lambda x:x[1])[:3],flush=True)
    if tick==398:
     bp=world.get_blueprint_library().find('sensor.camera.rgb')
     bp.set_attribute('image_size_x','1000');bp.set_attribute('image_size_y','562')
     bp.set_attribute('fov','88')
     cam=world.spawn_actor(bp,carla.Transform(carla.Location(x=-8.5,y=-.7,z=5.9),carla.Rotation(pitch=-23)),attach_to=e)
     cam.listen(im.put)
  if cam is not None:
   while not im.empty():
    img=im.get()
    if tick in (410,420):
     print('image relative frame',value-img.frame,flush=True)
     img.save_to_disk('results/p22_l2_report_video_20261127/test-camera.png')
finally:
 if cam is not None:
  cam.stop();cam.destroy()
 c.stop_replayer(False)
 world.tick()
