"""Independent physical-only qualification. No method score or neural input."""
import copy,json,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'runtime'))
from motion import lengths

FAMILIES=['GHO']
MAP_SHA='7edc53b0be840e177598da7a4ed9571146d7b2595ce280d154c90f92e8a48851'

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,x):
 p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf8');tmp.replace(p)
def rows(p):return [json.loads(s) for s in Path(p).read_text(encoding='utf8').splitlines() if s.strip()] if Path(p).exists() else []

def aligned_case(case,ego_solo,target_solo):
 """One deterministic alignment from measured solo centre crossings; no search."""
 e=ego_solo.get('ego_crossing_elapsed_s');t=target_solo.get('target_crossing_elapsed_s')
 if not (ego_solo['solo_path_screen'] and target_solo['solo_path_screen']) or e is None or t is None:
  raise ValueError('Both solo traversal screens and actual conflict crossings required')
 if not all(math.isfinite(x) and x>0 for x in [e,t]):raise ValueError('Invalid measured arrival')
 result=copy.deepcopy(case);ed=max(0.,t-e);td=max(0.,e-t)
 if max(ed,td)>25:raise ValueError('Arrival offset exceeds fixed 25s development budget')
 result['ego_start_delay_s']=ed
 result['target_start_delay_s']=td if case['family']!='GHO' else 0.
 result['start_delay_s']=td if case['family']=='GHO' else 0.
 result['alignment']=dict(version='MEASURED_SOLO_CENTRE_ALIGNMENT_V1',ego_arrival_s=e,target_arrival_s=t,
  ego_delay_s=ed,target_delay_s=td,desired_centre_time_difference_s=0.,
  rule='Delays derived once from solo paths; identical fixed environment in coast/reference and repeats; no method outcomes')
 return result

def timing_variant(case,mode):
 result=copy.deepcopy(case)
 if mode in ['ego_solo','target_solo']:
  result.update(ego_start_delay_s=0.,target_start_delay_s=0.,start_delay_s=0.)
  result['target_hold']=mode=='ego_solo'
 return result

def speed_command(case,row):
 turn=case.get('turn_range_s')
 return case['turn_speed_mps'] if turn and turn[0]<=row['ego_s']<=turn[1] else case['ego_speed_mps']

def reference_action(case,row):
 speed=speed_command(case,row);e,t=row['ego'],row['target']
 if case['family']=='CUT':
  gap=row['target_on_ego_s']-row['ego_s']-e['ex']-t['ex']
  if row['target_s']>=case['cut']['nominal_approach_m']:
   return min(speed,max(0.,t['speed']+.35*(gap-8.))),gap<4.,'GT_FOLLOW'
  return speed,False,'GT_APPROACH'
 # A declared legal-action candidate, not a deployable perception controller.
 occupied=row['target_s']<case['target_exit_s']
 return speed,row['ego_s']>=case['reference_hold_ego_s'] and occupied,'GT_WAIT_CLEAR'

def visibility(ego,target,occluder):
 """Upright OBB segment test, centre ray only; not actual sensor visibility."""
 start=dict(x=ego['transform']['x'],y=ego['transform']['y'],z=ego['transform']['z']+1.5)
 angle=math.radians(occluder['yaw']);c,s=math.cos(angle),math.sin(angle)
 def local(p):
  x,y=p['x']-occluder['x'],p['y']-occluder['y']
  return [c*x+s*y,-s*x+c*y,p['z']-occluder['z']]
 a,b=local(start),local(target);lo,hi=0.,1.
 for i,extent in enumerate([occluder['ex'],occluder['ey'],occluder['ez']]):
  d=b[i]-a[i]
  if abs(d)<1e-9:
   if abs(a[i])>extent:return False
  else:
   u,v=(-extent-a[i])/d,(extent-a[i])/d
   lo=max(lo,min(u,v));hi=min(hi,max(u,v))
   if lo>hi:return False
 return hi>0 and lo<1

def review(folder,case,mode,terminal,errors,restore_errors):
 folder=Path(folder);scene=rows(folder/'diagnostics.jsonl');surface=rows(folder/'PHY_reference_surface.jsonl')
 end=read(folder/'PHY_scene_end.json') if (folder/'PHY_scene_end.json').exists() else {}
 events=end.get('collision_events',[])
 raw_terminal=read(folder/'PHY_terminal.json') if (folder/'PHY_terminal.json').exists() else None
 active=[r for r in scene if not r['settling']]
 gaps=[b['frame'] for a,b in zip(scene,scene[1:]) if b['frame']!=a['frame']+1 or abs(b['t']-a['t']-.05)>.001]
 egoid=scene[0]['ego']['id'] if scene else None;targetid=scene[0]['target']['id'] if scene else None
 pairs=[e for e in events if (e['role']=='ego' and e['other_id']==targetid) or (e['role']=='target' and e['other_id']==egoid)]
 contact=min((e['frame'] for e in pairs),default=None)
 pre=[r for r in surface if not r['staging'] and (contact is None or r['frame']<contact)]
 body={role:dict(frames=len(pre),outside_driving=[r['frame'] for r in pre if not r['roles'][role]['all_samples_driving']]) for role in ['ego','target']}
 activeframes={r['frame'] for r in active};frameids={r['frame'] for r in scene}
 if raw_terminal:frameids.add(raw_terminal['frame'])
 cutoff=raw_terminal['frame'] if raw_terminal else (scene[-1]['frame'] if scene else None)
 post_terminal=[e for e in events if cutoff is not None and e['frame']>cutoff]
 scored_events=[e for e in events if e not in post_terminal]
 unmatched=[e['frame'] for e in scored_events if e['frame'] not in frameids]
 def crossing(role):
  key=role+'_s';goal=case['conflict_'+role+'_s']
  return next((r['elapsed'] for r in active if r[key]>=goal),None)
 expected={r['frame'] for r in scene if r['sampled_surface']}
 observed={r['frame'] for r in surface}
 sampling_ok=bool(active) and expected==observed and len(surface)==len(observed)
 # Independently replay actual controls from retained states and the fixed rule.
 from motion import Follower
 from ego_tracking import EgoFollower
 follower=(EgoFollower if case['family']=='RTV' else Follower)(case['ego_path'])
 projection=Follower(case['ego_path']);replay_errors=[]
 last_motion=False
 for i,r in enumerate(scene,1):
  sampled=i%4==0 or (not r['settling'] and r['target_motion_commanded'] and not last_motion)
  if sampled!=r['sampled_surface']:replay_errors.append(r['frame'])
  last_motion=r['target_motion_commanded']
  target_s,_=projection.locate(r['target'])
  if abs(target_s-r['target_on_ego_s'])>1e-6:replay_errors.append(r['frame'])
  speed=speed_command(case,r);brake=r['staging'] or mode=='target_solo';rule='NO_HAZARD_AVOIDANCE'
  if mode=='reference':
   speed,hold,rule=reference_action(case,r);brake=brake or hold
  expected_command,_,_,_=follower.command(r['ego'],speed,brake)
  if rule!=r['rule'] or abs(speed-r['speed_command'])>1e-6 or any(abs(v-r['issued_control'][k])>1e-6 for k,v in expected_command.items()):replay_errors.append(r['frame'])
 startup=read(folder/'startup_commit.json') if (folder/'startup_commit.json').exists() else {}
 startup_ok=bool(startup.get('success') and startup.get('bootstrap_ticks')==1 and
  {egoid,targetid}<=set(startup.get('actor_ids',[])) and sum(r['settling'] for r in scene)==40)
 invalid=bool(errors or restore_errors or gaps or unmatched or replay_errors or not sampling_ok or not startup_ok or terminal.startswith('INVALID_'))
 clear=None
 for r in active:
  if r['target_s']>=case['target_exit_s'] and r['ego_s']>=case['post_turn_gate_ego_s']:
   if clear is None:clear=r
  else:clear=None
 tail_s=active[-1]['t']-clear['t'] if clear and active else 0.
 tail_m=active[-1]['ego_s']-clear['ego_s'] if clear and active else 0.
 tail_ok=bool(clear and (tail_s>=10.-1e-6 or tail_m>=20.-1e-6))
 motion=any(r['target']['speed']>.2 and r.get('target_motion_commanded') for r in active)
 ego_ok=bool(body['ego']['frames'] and not body['ego']['outside_driving'])
 target_ok=bool(body['target']['frames'] and not body['target']['outside_driving']) if case['family'] in ['ULT','IVI','CUT'] else True
 overlaps=[r['frame'] for r in active if r['sampled_obb_overlap']]
 clean=not invalid and not scored_events and not overlaps and ego_ok and target_ok and tail_ok and terminal=='EXIT_AND_TAIL_COMPLETE'
 solo_role='ego' if mode=='ego_solo' else 'target'
 solo_surface_ok=ego_ok if solo_role=='ego' else target_ok
 solo_ok=mode in ['ego_solo','target_solo'] and terminal=='SOLO_PATH_COMPLETE' and not invalid and not scored_events and not overlaps and solo_surface_ok
 centre_rays=[r for r in active if r.get('centre_ray_occluded') is not None]
 return dict(family=case['family'],mode=mode,terminal=terminal,frames=len(scene),active_frames=len(active),errors=errors,
  restoration_errors=restore_errors,frame_gaps=gaps,invalid_execution=invalid,surface_records_complete=sampling_ok,
  ego_crossing_elapsed_s=crossing('ego'),target_crossing_elapsed_s=crossing('target'),
  control_replay_errors=sorted(set(replay_errors)),startup_screen=startup_ok,
  solo_path_screen=solo_ok,clean_reference=clean,target_motion_observed=motion,target_driving_surface_screen=target_ok,
  pair_collision_callbacks=[e for e in pairs if e in scored_events],collision_callbacks=scored_events,all_collision_callbacks=events,post_terminal_cleanup_callbacks=post_terminal,unmatched_collision_frames=unmatched,
  sampled_overlap_frames=overlaps,body_surface_before_pair_contact=body,
  target_exit_observed=any(r['target_s']>=case['target_exit_s'] for r in active),
  target_script_completed=any(r['target_path_completed'] for r in active),
  ego_post_gate_observed=any(r['ego_s']>=case['post_turn_gate_ego_s'] for r in active),
  post_clear_tail_s=tail_s,post_clear_tail_m=tail_m,tail_complete=tail_ok,
  centre_ray_geometry=dict(samples=len(centre_rays),blocked=sum(r['centre_ray_occluded'] for r in centre_rays),
    scope='Single centre ray through upright GT occluder OBB; not actual camera/LiDAR or deployment information'),
  legal_approval=False,information_constrained_feasibility='NOT_MEASURED',risk_level=None,formal_qualified=False)

def pair_label(coast,ref):
 if coast['invalid_execution'] or ref['invalid_execution']:return 'PHYSICS_OR_INITIALIZATION_REVIEW'
 if not ref['clean_reference']:return 'REFERENCE_OR_SURFACE_REVIEW'
 if not coast['target_motion_observed']:return 'TARGET_MOTION_REVIEW'
 body=coast['body_surface_before_pair_contact']
 if not body['ego']['frames'] or body['ego']['outside_driving']:return 'COAST_EGO_SURFACE_REVIEW'
 if not coast['target_driving_surface_screen']:return 'COAST_TARGET_SURFACE_REVIEW'
 if coast['family']=='GHO':
  v=coast['centre_ray_geometry']
  if not 0<v['blocked']<v['samples']:return 'GHO_GEOMETRIC_OCCLUSION_REVIEW'
 first=min((e['frame'] for e in coast['pair_collision_callbacks']),default=None)
 if any((first is None or e['frame']<=first) and e not in coast['pair_collision_callbacks'] for e in coast['collision_callbacks']):return 'UNRELATED_FIRST_CONTACT_REVIEW'
 if coast['pair_collision_callbacks']:return 'COAST_CONTACT_AND_CLEAN_PRIVILEGED_REFERENCE'
 return 'NO_COAST_CONTACT_OBSERVED'
