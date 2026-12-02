"""Validate the actual native interpolation before any actor is spawned."""
import sys,importlib.util,math,hashlib
from pathlib import Path
from motion import lengths

def validate(root,world,carla,case):
 root=Path(root)
 for d in [root/'external_paths/carla_root/PythonAPI/carla',root/'simulation/leaderboard']:
  if d.exists():sys.path.insert(0,str(d))
 source=root/'simulation/leaderboard/leaderboard/utils/route_manipulation.py'
 spec=importlib.util.spec_from_file_location('tr_native_route_manipulation',str(source));module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 gps,route=module.interpolate_trajectory(world,[carla.Location(x=p['x'],y=p['y'],z=p['z']) for p in case['ego_route']])
 path=case['ego_path'];arc=lengths(path);records=[]
 for transform,command in route:
  q=transform.location;best=None
  for i,(a,b) in enumerate(zip(path,path[1:])):
   dx=b['x']-a['x'];dy=b['y']-a['y'];den=dx*dx+dy*dy
   if den<1e-8:continue
   u=max(0.,min(1.,((q.x-a['x'])*dx+(q.y-a['y'])*dy)/den));err=math.hypot(q.x-a['x']-u*dx,q.y-a['y']-u*dy)
   item=(err,arc[i]+u*math.sqrt(den))
   if best is None or item<best:best=item
  wp=world.get_map().get_waypoint(q,project_to_road=False,lane_type=carla.LaneType.Driving)
  records.append(dict(x=q.x,y=q.y,z=q.z,command=int(command.value),path_error=best[0],progress=best[1],driving=wp is not None))
 bad=[i for i,r in enumerate(records) if r['path_error']>1.0 or not r['driving'] or (i and r['progress']<records[i-1]['progress']-1.0)]
 complete=bool(records) and records[-1]['progress']>=arc[-1]-3.
 result=dict(gps_scope='native_interpolation_public_route',gps_route=[dict(lat=float(g['lat']),lon=float(g['lon']),command=int(cmd.value)) for g,cmd in gps],accepted=bool(records) and not bad and complete,invalid_indices=bad,route=records,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),scope='Native interpolation corridor/progress screen only; no controller or physics approval')

 result.update(route_origin='ORIGINAL_NATIVE_INTERPOLATION',map_sha256=case['opendrive_sha256'],sparse_endpoints=[case['ego_route'][0],case['ego_route'][-1]])
 if not result['accepted']:
  from public_route import published
  corrected=published(case,module,carla,world);corrected['rejected_native_route']=result
  return corrected
 return result
