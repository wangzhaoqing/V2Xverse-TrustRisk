"""Offline joined input evidence. No audit result is read by the agent."""
import math

def audit(case,scene,native,timing,perception,delay,perception_required=True):
 errors=[]
 done=[r for r in timing if r.get('state')=='INFERENCE_COMPLETED']
 delivered=[r for r in timing if r.get('state')=='DELIVERED']
 motion=next((r for r in scene if r.get('target_motion_commanded') and r['target']['speed']>.2),None)
 trigger=next((r for r in scene if r.get('active')),None)
 event=motion['t'] if motion else None
 index={};duplicates=[]
 for r in native:
  key=(r.get('source'),r.get('frame'))
  if key in index:duplicates.append(key)
  index[key]=r
 if duplicates:errors.append('Duplicate native source frames')
 if len(native)!=2*len(done) or not done:errors.append('Native/inference record coverage mismatch')
 if perception_required and len(perception)!=len(done):errors.append('Perception/inference record coverage mismatch')
 if not perception_required and perception:errors.append('Unexpected perception-tracker observations for this mode')
 if not delivered:errors.append('No delivered RSU packet')
 first={}
 for source in ('ego','rsu'):
  hits=[r for r in native if r.get('source')==source and event is not None and r.get('world_time',float('-inf'))>=event and (r.get('tight_count') or 0)>=1]
  first[source]=min((r['world_time'] for r in hits),default=None)
 arrivals=[];ages=[];queues=[];unmatched=[];nonfinite=0
 for r in delivered:
  if abs(r.get('configured_delay',-1)-delay)>1e-7 or r.get('queue_age',-1)<delay-1e-5:errors.append('Configured/minimum queue delay mismatch')
  queues.append(r.get('queue_age'));sensors=r.get('sensors',[])
  if not sensors:errors.append('Delivered packet missing source metadata')
  for meta in sensors:
   required=('source_time','world_source_time','source_frame','aoi_s')
   if not all(isinstance(meta.get(k),(int,float)) and math.isfinite(meta[k]) for k in required):nonfinite+=1;continue
   aoi=meta['aoi_s'];ages.append(aoi)
   if abs((r['consume_time']-meta['source_time'])-aoi)>1e-5 or aoi<r['queue_age']-1e-5:errors.append('Inconsistent source/consumer AoI')
   source=index.get(('rsu',meta['source_frame']))
   if source is None:unmatched.append(meta['source_frame']);continue
   if abs(source.get('world_time',float('inf'))-meta['world_source_time'])>1e-4:errors.append('Source frame/world clock mismatch')
   if event is not None and meta['world_source_time']>=event and (source.get('tight_count') or 0)>=1:
    arrivals.append(meta['world_source_time']+aoi)
 if unmatched:errors.append('Delivered source frames absent from native audit')
 if nonfinite:errors.append('Invalid source timing metadata')
 errors=sorted(set(errors));available=min(arrivals,default=None)
 return dict(candidate_id=case['candidate_id'],family=case['family'],status='INPUT_RECORDS_CONSISTENT' if not errors else 'INPUT_RECORDS_INCOMPLETE',errors=errors,
  inference_records=len(done),perception_records=len(perception),native_records=len(native),delivered_records=len(delivered),unmatched_source_frames=unmatched,
  event_trigger_world_time=trigger['t'] if trigger else None,target_first_observed_motion_world_time=event,
  event_exposure='NEGATIVE_CONTROL' if case.get('negative_control') else ('MOTION_OBSERVED' if event is not None else 'NOT_EXPOSED'),
  first_ego_box_hit_world_time=first['ego'],first_rsu_box_hit_world_time=first['rsu'],first_delivered_rsu_box_hit_world_time=available,
  raw_rsu_lead_s=None if first['ego'] is None or first['rsu'] is None else first['ego']-first['rsu'],
  delivered_rsu_lead_s=None if first['ego'] is None or available is None else first['ego']-available,
  configured_delay_s=delay,queue_age_min_s=min(queues,default=None),queue_age_max_s=max(queues,default=None),source_aoi_min_s=min(ages,default=None),source_aoi_max_s=max(ages,default=None),
  timestamps='Source time derived from synchronous sensor frames; application queue, not measured network timestamps',
  visibility_scope='At least one native nonsemantic point inside same-frame target OBB after observed motion; possible contamination, not detection or occlusion proof',
  risk_tracker_observation='REQUIRED' if perception_required else 'NOT_USED_BY_THIS_METHOD_EXPECTED_EMPTY',actual_target_detection='NOT_ESTABLISHED',per_box_source_attribution='UNRESOLVED_INTERMEDIATE_FUSION',
  calibration_trajectory_equivalence=False,legal_review='PENDING',risk_label_status='NOT_FROZEN',G0_G1='NOT_APPROVED',formal_runs=0)
