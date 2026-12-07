"""One-shot continuation: validate new method execution, then fill same round."""
import json,os,subprocess,sys,time
from pathlib import Path
from round_runner import ROOT,HERE,read,save,now,refresh_catalog
r=Path(sys.argv[1]).resolve()
def active(unit):
 return subprocess.run(['systemctl','--user','is-active','--quiet',unit]).returncode==0
def start(unit,command):
 subprocess.run(['systemctl','--user','reset-failed',unit],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 subprocess.check_call(['systemd-run','--user','--unit='+unit,'--property=WorkingDirectory='+str(ROOT)]+command)
case='Scenario3_DynamicObjectCrossing'
while active('v2xverse-supplement-pilot.service'):time.sleep(3)
f=r/case/'V2X_ORIGINAL/attempt_1';result=read(f/'result.json',{})
if not result.get('native_records') or result.get('stage_error') or 'Agent crashed' in result.get('native_status',''):
 save(r/'supplement_sequence_state.json',dict(stage='BASELINE_RUNTIME_FAILED',at=now(),result=result));sys.exit(1)
env=dict(os.environ,V2X_ROUND_SERVER_UNIT='v2xverse-round-carla-43600.service',V2X_ROUND_PORT='43600',V2X_ROUND_LANE='43600',V2X_VIDEO_NATIVE_HQ='1')
save(r/'supplement_sequence_state.json',dict(stage='MPPI_NO_FIELD_NATIVE_PILOT',at=now()))
cmd=[sys.executable,'-u',str(HERE/'run_pairs.py'),'--port','43600','--campaign-dir',str(r),'--complete-interaction','--smooth-l0','--level-persistence','--common-policy',str(r/'policy'),'--fixture-policy',str(r/'fixture_policy'),'--cell',case,'MPPI_NO_FIELD']
with (r/'supplement_pilot.log').open('a') as log:subprocess.check_call(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,cwd=str(ROOT))
f=r/case/'MPPI_NO_FIELD/attempt_1';result=read(f/'result.json',{})
if not result.get('native_records') or result.get('stage_error') or 'Agent crashed' in result.get('native_status',''):
 save(r/'supplement_sequence_state.json',dict(stage='NO_FIELD_RUNTIME_FAILED',at=now(),result=result));sys.exit(1)
fields=[json.loads(line) for line in (f/'field_frames.jsonl').open()]
hud=[json.loads(line) for line in (f/'decision_hud.jsonl').open()]
baseline=[json.loads(line) for line in (r/case/'V2X_ORIGINAL/attempt_1/decision_hud.jsonl').open()]
checks=dict(original_has_frames=bool(baseline),original_trustrisk_off=all(row.get('trustrisk_enabled') is False for row in baseline),
 original_field_off=all(not row.get('riskfield_enabled') and not row.get('riskfield_active') for row in baseline),
 no_field_cost=bool(fields) and all(not row.get('field_built') and not row.get('tracks') for row in fields),
 no_field_hud=bool(hud) and all(not row.get('riskfield_enabled') and not row.get('riskfield_active') for row in hud),
 trustrisk_on=all(row.get('trustrisk_enabled') is True for row in hud),
 mppi_selected=sum(row.get('gate')=='selected' for row in fields),
 selected_only_L2=all(row.get('level')==2 for row in fields if row.get('gate')=='selected'))
save(r/'supplement_native_method_checks.json',dict(at=now(),checks=checks,scope='Method execution audit, not a claim of successful scene passage'))
if not all(checks.values()):
 save(r/'supplement_sequence_state.json',dict(stage='METHOD_RUNTIME_CHECK_FAILED',at=now(),checks=checks));sys.exit(1)
subprocess.run(['systemctl','--user','stop','v2xverse-round-carla-43600.service'])
while active('v2xverse-unattended-all-types.service'):time.sleep(3)
# Preserve parent time; this is an explicitly requested extension, not a new round.
meta=read(r/'round.json');meta.update(status='SUPPLEMENT_RUNNING',finished_at=None);save(r/'round.json',meta)
save(r/'state.json',dict(stage='SUPPLEMENT_RUNNING',fixed_denominator=63,updated_at=now()))
start('v2xverse-unattended-all-types',[sys.executable,'-u',str(HERE/'round_runner.py'),'--campaign',str(r),'--workers','3'])
if not active('v2xverse-round-video-pipeline.service'):
 start('v2xverse-round-video-pipeline',[sys.executable,'-u',str(HERE/'round_video_queue.py'),str(r)])
if not active('v2xverse-round-analysis.service'):
 start('v2xverse-round-analysis',[sys.executable,'-u',str(HERE/'round_analysis.py'),str(r),'--watch'])
save(r/'supplement_sequence_state.json',dict(stage='FULL_SUPPLEMENT_RUNNING',at=now(),methods=['P26','MPPI_NO_FIELD','V2X_ORIGINAL'],fixed_cells=63,additional_trials=42,blocked_retests=4))
refresh_catalog()
