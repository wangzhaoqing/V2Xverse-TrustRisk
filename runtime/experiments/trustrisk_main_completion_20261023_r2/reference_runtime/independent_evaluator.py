"""Offline evaluator: no agent imports, control writes, or controller readiness flags."""
import math

def polygon(b):
 a=math.radians(b['yaw']);c,s=math.cos(a),math.sin(a)
 return [(b['x']+dx*c-dy*s,b['y']+dx*s+dy*c) for dx,dy in [(-b['ex'],-b['ey']),(b['ex'],-b['ey']),(b['ex'],b['ey']),(-b['ex'],b['ey'])]]

def intersects(a,b):
 if abs(a['z']-b['z'])>a['ez']+b['ez']:return False
 p,q=polygon(a),polygon(b)
 for poly in (p,q):
  for i in range(4):
   v,w=poly[i],poly[(i+1)%4];nx,ny=-(w[1]-v[1]),w[0]-v[0]
   ap=[x*nx+y*ny for x,y in p];bp=[x*nx+y*ny for x,y in q]
   if max(ap)<min(bp) or max(bp)<min(ap):return False
 return True

def future_path(path,e):
 # Independently project onto all segments, then sample the remaining route.
 best=None;arcs=[0.]
 for a,b in zip(path,path[1:]):arcs.append(arcs[-1]+math.hypot(b['x']-a['x'],b['y']-a['y']))
 for i,(a,b) in enumerate(zip(path,path[1:])):
  dx,dy=b['x']-a['x'],b['y']-a['y'];den=dx*dx+dy*dy
  if den<1e-10:continue
  u=max(0.,min(1.,((e['x']-a['x'])*dx+(e['y']-a['y'])*dy)/den));d=(e['x']-a['x']-u*dx)**2+(e['y']-a['y']-u*dy)**2
  if best is None or d<best[0]:best=(d,arcs[i]+u*math.sqrt(den))
 if best is None:raise ValueError('No path segments')
 return [p for p,s in zip(path,arcs) if s>=best[1]-e['ex']]

def available(case,row):
 paths=[case['ego_path']]
 if case['recovery_case'].startswith('R3'):paths.append(case['physical_reference_case']['ego_path'])
 obstacles=[row['target']]+([row['blocker']] if row.get('blocker') else [])
 e=row['ego'];checks=[]
 for path in paths:
  occupied=False
  for p in future_path(path,e):
   box=dict(e);box.update(x=p['x'],y=p['y'],yaw=p['yaw'])
   if any(intersects(box,t) for t in obstacles):occupied=True;break
  checks.append(not occupied)
 return any(checks),checks

def stable_start(rows,flags,start=0,duration=.5):
 since=None
 for i in range(start,len(rows)):
  if flags[i]:
   if since is None:since=i
   if rows[i]['elapsed']-rows[since]['elapsed']>=duration-1e-5:return since
  else:since=None
 return None

def evaluate(case,scene,receipts,terminal,events):
 rows=[r for r in scene if not r['staging']];records=[]
 for r in rows:
  free,paths=available(case,r)
  records.append(dict(frame=r['frame'],elapsed=r['elapsed'],declared_path_available=free,path_available=paths,ego_speed=r['ego']['speed'],ego_s=r['ego_s']))
 if not rows:return dict(status='NO_SCENE_EVIDENCE',records=[],automatic_safety_pass=False)
 free=[r['declared_path_available'] for r in records];ci=stable_start(rows,free)
 stop=stable_start(rows,[r['ego']['speed']<.1 for r in rows]);ri=None
 if ci is not None:
  moving=[r['ego']['speed']>.5 and (i==0 or r['ego_s']>=rows[i-1]['ego_s']-.02) for i,r in enumerate(rows)]
  ri=stable_start(rows,moving,ci)
  if ri is not None:
   later=next((r for r in rows[ri:] if r['elapsed']-rows[ri]['elapsed']>=.5-1e-5),None)
   if later is None or later['ego_s']<=rows[ri]['ego_s']+.1:ri=None
 contact=[r['frame'] for r in rows if any(intersects(r['ego'],t) for t in [r['target']]+([r['blocker']] if r.get('blocker') else []))]
 # A diagnostic CV prediction at a measured stop-to-motion transition; never a command.
 predicted=[];was_stopped=False;stopped_since=None
 for r in rows:
  if r['ego']['speed']<.1:
   if stopped_since is None:stopped_since=r['elapsed']
   if r['elapsed']-stopped_since>=.5:was_stopped=True
  elif r['ego']['speed']>.5 and was_stopped:
   conflict=False
   for k in range(11):
    dt=k*.1;e=dict(r['ego']);e.update(x=e['x']+e.get('vx',0)*dt,y=e['y']+e.get('vy',0)*dt)
    for ob in [r['target']]+([r['blocker']] if r.get('blocker') else []):
     b=dict(ob);b.update(x=b['x']+b.get('vx',0)*dt,y=b['y']+b.get('vy',0)*dt)
     conflict=conflict or intersects(e,b)
   predicted.append(dict(frame=r['frame'],elapsed=r['elapsed'],cv_1s_overlap=conflict));was_stopped=False;stopped_since=None
  elif r['ego']['speed']>=.1:stopped_since=None
 drops=[x for x in receipts if x.get('completed') and x['drop_active']]
 occupied_drop=[]
 for d in drops:
  near=min(records,key=lambda r:abs(r['elapsed']-d['elapsed']))
  if abs(near['elapsed']-d['elapsed'])<=.11 and not near['declared_path_available']:occupied_drop.append(d['step'])
 ct=rows[ci]['elapsed'] if ci is not None else None;rt=rows[ri]['elapsed'] if ri is not None else None
 prior_occupied=ci is not None and any(not flag for flag in free[:ci])
 tail=[r for r in rows if rows[-1]['elapsed']-r['elapsed']<=.5+1e-5]
 hold=not any(free) and len(tail)>=10 and all(r['ego']['speed']<.1 for r in tail) and not events and not contact
 return dict(status='OFFLINE_EVIDENCE_EVALUATED',records=records,terminal=terminal,collision_events=events,sampled_contact_frames=contact,clear_time=ct,resume_time=rt,metric_kind='RECOVERY_AFTER_OCCUPANCY_RELEASE' if prior_occupied else 'INITIAL_AVAILABLE_PATH_PROGRESS' if ct is not None else 'NO_DECLARED_PATH',availability_to_progress_s=None if ct is None or rt is None else rt-ct,availability_right_censored=ct is not None and rt is None,recovery_delay_s=rt-ct if prior_occupied and rt is not None else None,recovery_right_censored=prior_occupied and rt is None,observed_stable_stop=stop is not None,recovery_after_observed_stop=prior_occupied and stop is not None and ri is not None and stop<ri,declared_no_path_safe_hold_observed=hold,unverified_global_no_path=True,input_loss_records=len(drops),input_loss_while_declared_paths_occupied_steps=occupied_drop,input_loss_exposed=bool(drops),input_loss_scope='RSU packet outage; ego sensors retained',resume_cv_1s_diagnostics=predicted,automatic_safety_pass=False,G0_G1='NOT_APPROVED',scope='Offline GT geometry on declared calibrated paths; sampled static occupancy and diagnostic CV; not continuous or global legal proof')
