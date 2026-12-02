from scene_core import overlap

def occupying(target,route,ego_shape,start_s=0.):
 # Sampled 0.5m centreline footprint corridor, NOT continuous swept proof.
 for i,p in enumerate(route):
  if i*.5+ego_shape['ex']<start_s:continue
  box=dict(ego_shape);box.update(x=p['x'],y=p['y'],yaw=p['yaw'])
  if overlap(box,target):return True
 return False

def release_allowed(case_id,hold_elapsed):
 return case_id in ('R1A','R2B') and hold_elapsed is not None and hold_elapsed>=8.

def classify(case_id,rows,events,failure):
 clear=next((r['elapsed'] for i,r in enumerate(rows) if i+10<len(rows) and all(not x['occupied'] for x in rows[i:i+11]) and rows[i+10]['elapsed']-r['elapsed']>=.499),None)
 resume=None
 if clear is not None:
  for i,r in enumerate(rows):
   w=rows[i:i+11]
   if r['elapsed']>=clear and len(w)==11 and w[-1]['elapsed']-r['elapsed']>=.499 and all(x['ego']['speed']>.5 for x in w) and w[-1]['ego_s']>r['ego_s']+.1:resume=r['elapsed'];break
 return dict(case_id=case_id,execution_complete=failure is None,execution_error=failure,release_command_observed=any(r.get('target_release_command',False) for r in rows),stopped_while_occupied_frames=sum(r['occupied'] and r['ego']['speed']<.1 for r in rows),collision_events=events,frames=len(rows),sampled_overlap_frames=[r['frame'] for r in rows if r['overlap']],outside_driving_frames=[r['frame'] for r in rows if not all(r['ego_driving'])],initial_occupancy_observed=bool(rows and rows[0]['occupied']),clear_time=clear,resume_time=resume,recovery_delay_s=None if clear is None or resume is None else resume-clear,recovery_right_censored=clear is not None and resume is None,terminal=rows[-1]['terminal'] if rows else 'NO_ROWS',target_displacement_m=0 if not rows else ((rows[-1]['target']['x']-rows[0]['target']['x'])**2+(rows[-1]['target']['y']-rows[0]['target']['y'])**2)**.5,scope='PRIVILEGED_PHYSICAL_REFERENCE_ONLY',prediction_dropout_applied=False,R1B_input_gate='NOT_IMPLEMENTED' if case_id=='R1B' else 'NOT_APPLICABLE',G0_G1='NOT_APPROVED',method_runs=0)
