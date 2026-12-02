"""Independent post-run closeout. Never fed to scene or risk controller."""
import math
from geometry import conflict_zone,occupied,separation,corners

POLICY=dict(clear_confirm_s=.5,resume_confirm_s=.5,resume_speed_mps=.5,resume_progress_m=.1,stop_speed_mps=.1,max_sample_gap_s=.075,scope='Development metric revision; not pre-registered formal thresholds')

def intervals(rows,flags):
 out=[];start=None;prev=None
 for r,flag in zip(rows,flags):
  if prev is not None and (r['t']-prev['t']>POLICY['max_sample_gap_s'] or r['frame']!=prev['frame']+1):
   if start is not None:out.append((start,prev));start=None
  if flag and start is None:start=r
  if not flag and start is not None:out.append((start,prev));start=None
  prev=r
 if start is not None:out.append((start,prev))
 return out

def review(case,rows,road,outcome):
 rows=[r for r in rows if not r.get('startup') and not r.get('staging')]
 if not rows:return dict(status='EVIDENCE_INCOMPLETE',errors=['no scene rows'])
 errors=[]
 for a,b in zip(rows,rows[1:]):
  if b['frame']!=a['frame']+1 or not 0<b['t']-a['t']<=POLICY['max_sample_gap_s']:errors.append(b['frame'])
 negative=bool(case.get('negative_control'));family=case['family'];end=sum(math.hypot(b['x']-a['x'],b['y']-a['y']) for a,b in zip(case['ego_path'],case['ego_path'][1:]))
 moved=False;stops=[];stationary=0.;last=None
 for r in rows:
  moved=moved or r['ego']['speed']>.5
  r['_stop']=moved and r['ego_s']<end-5 and r['ego']['speed']<POLICY['stop_speed_mps']
  if r['_stop']:stops.append(r)
  if last and r['_stop'] and last['_stop'] and 0<r['t']-last['t']<=POLICY['max_sample_gap_s']:stationary+=r['t']-last['t']
  last=r
 result=dict(status='SAMPLED_EVIDENCE_REVIEW',family=family,negative_control=negative,method_outcome=outcome,frame_gap_count=len(errors),frame_gap_examples=errors[:10],total_post_motion_stop_s=stationary,first_post_motion_stop_time=stops[0]['t'] if stops else None,minimum_sampled_bev_body_separation_m=min(separation(r['ego'],r['target']) for r in rows),legal_clear_time=None,legal_recovery_delay_s=None,legal_recovery_status='UNKNOWN_LEGAL_PATH_NOT_CERTIFIED',automatic_safety_pass=False,G0_G1='NOT_APPROVED',formal_runs=0,policy=POLICY)
 valid_frames={r['frame'] for r in rows};roads=[r for r in road if r['frame'] in valid_frames];outside=[r for r in roads if not r['all_sampled_points_driving']]
 result['road']=dict(records=len(roads),missing_frames=len(valid_frames-{r['frame'] for r in roads}),outside_frames=[r['frame'] for r in outside],outside_center_frames=[r['frame'] for r in outside if not r['center']['driving']],status='REVIEW_REQUIRED' if outside else ('NO_SAMPLED_ANOMALY' if len(roads)==len(rows) else 'EVIDENCE_INCOMPLETE'),scope='Driving union centre/corner samples; no legal lane-direction or continuous containment proof')
 if family=='CUT':
  gaps=[]
  for r in rows:
   a=math.radians(r['ego']['yaw']);u=(math.cos(a),math.sin(a));v=(-u[1],u[0]);ep=corners(r['ego']);tp=corners(r['target']);lat1=[x*v[0]+y*v[1] for x,y in ep];lat2=[x*v[0]+y*v[1] for x,y in tp]
   lat=min(max(lat1),max(lat2))-max(min(lat1),min(lat2));gap=min(x*u[0]+y*u[1] for x,y in tp)-max(x*u[0]+y*u[1] for x,y in ep)
   ahead=(r['target']['x']-r['ego']['x'])*u[0]+(r['target']['y']-r['ego']['y'])*u[1]>0
   if lat>=0 and ahead:gaps.append(dict(frame=r['frame'],t=r['t'],gap_m=gap,ego_speed=r['ego']['speed'],target_speed=r['target']['speed']))
  result.update(recovery_applicability='FOLLOWING_NOT_EMPTY_CORRIDOR',cut=dict(lateral_overlap_ahead_samples=len(gaps),min_projected_body_gap_m=min((r['gap_m'] for r in gaps),default=None),first_overlap=gaps[0] if gaps else None,last_overlap=gaps[-1] if gaps else None),geometric_clear_time=None,geometric_resume_time=None,geometric_resume_censored=None)
  return result
 zone=conflict_zone(case,rows[0]['ego'],rows[0]['target'])
 if not zone:
  result.update(conflict_zone_status='NO_NOMINAL_SWEPT_INTERSECTION',geometric_resume_censored=None);return result
 eo=[occupied(r['ego'],zone) for r in rows];to=[occupied(r['target'],zone) for r in rows]
 def serial(flags):return [dict(start_time=a['t'],end_time=b['t'],start_frame=a['frame'],end_frame=b['frame']) for a,b in intervals(rows,flags)]
 result.update(conflict_zone_status='NOMINAL_SWEPT_BEV_INTERSECTION',zone_patches=len(zone),ego_occupancy=serial(eo),target_occupancy=serial(to),joint_occupancy=serial([a and b for a,b in zip(eo,to)]),zone_scope='Union of intersections of consecutive nominal OBB hulls; actual same-frame OBB membership. 2D sampled screening; no continuous swept proof, road priority, or all-obstacle clearance.')
 visited=False;clear_flags=[]
 for hit in to:
  visited=visited or hit;clear_flags.append(visited and not hit)
 clear_runs=[(a,b) for a,b in intervals(rows,clear_flags) if b['t']-a['t']>=POLICY['clear_confirm_s']-1e-8]
 resumes=[]
 for a,b in clear_runs:
  part=[r for r in rows if a['t']<=r['t']<=b['t']]
  prior_stops=[r for r in stops if r['t']<=b['t']]
  if not prior_stops:continue
  first_stop=prior_stops[0]['t']
  for x,y in intervals(part,[r['ego']['speed']>POLICY['resume_speed_mps'] and r['t']>first_stop for r in part]):
   if y['t']-x['t']>=POLICY['resume_confirm_s']-1e-8 and y['ego_s']-x['ego_s']>POLICY['resume_progress_m']:
    resumes.append((a,x));break
 clear=clear_runs[0][0]['t'] if clear_runs else None
 resume=resumes[0][1]['t'] if resumes else None
 applicable=not negative and bool(stops) and clear is not None
 result.update(recovery_applicability='NEGATIVE_CONTROL' if negative else ('NO_POST_MOTION_STOP' if not stops else ('GEOMETRIC_CLEAR_ONLY' if clear is not None else 'CLEAR_NOT_OBSERVED')),geometric_clear_time=clear,geometric_resume_time=resume if applicable else None,geometric_resume_delay_s=resume-resumes[0][0]['t'] if applicable and resume is not None else None,geometric_resume_censored=(resume is None) if applicable else None,geometric_censor_followup_s=rows[-1]['t']-clear if applicable and resume is None else None,target_reentry_after_clear=bool(clear is not None and any(r['t']>clear and hit for r,hit in zip(rows,to))))
 return result
