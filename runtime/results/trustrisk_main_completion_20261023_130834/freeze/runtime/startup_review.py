"""Replay shared staging authority/timing; never judges a method by its outcome."""
VERSION='SHARED_SENSOR_BOOTSTRAP8_SETTLE40_V1'

def audit(scene,controls,timing,terminal=None):
 terminal=terminal or {};errors=[];by_frame={r['frame']:r for r in controls}
 if len(by_frame)!=len(controls):errors.append('DUPLICATE_CONTROL_FRAME')
 if not scene:errors.append('NO_SCENE')
 if any(b['frame']!=a['frame']+1 or abs(b['t']-a['t']-.05)>.001 for a,b in zip(scene,scene[1:])):errors.append('SCENE_CLOCK_GAP')
 done=[r for r in timing if r.get('state')=='INFERENCE_COMPLETED']
 computed=[r for r in controls if r.get('computed_provider')=='METHOD']
 if len(computed)!=len(done) or not done:errors.append('COMPUTED_METHOD_INFERENCE_COUNT')
 if {r['step'] for r in computed}!={r['step'] for r in done}:errors.append('COMPUTED_METHOD_STEP_SET')
 warm=[];active=[]
 for i,row in enumerate(scene,1):
  record=by_frame.get(row['frame'])
  if record is None:
   if row is scene[-1] and row['frame']==terminal.get('frame'):continue
   errors.append('MISSING_SCENE_CONTROL');continue
  if record.get('settling_tick')!=i:errors.append('SETTLING_TICK_INDEX')
  if record.get('startup_revision')!=VERSION:errors.append('STARTUP_REVISION')
  if record.get('scenario_risk_override') or record.get('startup_target_input_used'):errors.append('STARTUP_CONTROL_AUTHORITY')
  if record.get('fixed_staging_brake')!=row['staging']:errors.append('STAGING_FLAG_MISMATCH')
  if row['staging']:
   if record['provider']!='STAGING' or record.get('unchanged_method_object'):errors.append('STAGING_PROVIDER_OR_OBJECT_FLAG')
   c=record['returned_controls'][0]
   if abs(c['throttle'])>1e-8 or abs(c['brake']-1)>1e-8 or abs(c['steer'])>1e-8 or c.get('reverse'):errors.append('STAGING_CONTROL_NOT_FIXED_BRAKE')
   if record.get('computed_provider')=='METHOD' and i<=40:warm.append(record['frame'])
  else:
   active.append(record['frame'])
   if record['provider']=='STAGING' or not record.get('unchanged_method_object'):errors.append('ACTIVE_METHOD_CONTROL_REPLACED')
 if len(scene)<41 or not all(r['staging'] for r in scene[:40]) or not active:errors.append('STAGING_OR_ACTIVE_COVERAGE')
 if not warm:errors.append('NO_INFERENCE_DURING_FIXED_SETTLING')
 if any(r.get('computed_provider')=='METHOD' and r.get('settling_tick',0)<=8 for r in controls):errors.append('INFERENCE_BEFORE_SENSOR_BOOTSTRAP')
 return dict(status='SHARED_STARTUP_INTERFACE_VERIFIED' if not errors else 'STARTUP_INTERFACE_REVIEW',
  errors=sorted(set(errors)),scene_frames=len(scene),control_records=len(controls),inferences=len(done),
  fixed_settling_inference_frames=warm,active_control_frames=len(active),
  computed_method_returns=len(computed),startup_version=VERSION,
  fixed_wait_and_actual_method_separated=True,method_performance_criterion_used=False,
  scope='This case and both tested information conditions only; no all-case GT isolation or risk/legal approval')
