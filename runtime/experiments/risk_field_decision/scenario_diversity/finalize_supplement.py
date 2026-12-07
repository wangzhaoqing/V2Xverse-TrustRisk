"""Finish this requested append-only comparison; no recurring automation."""
import sys,time,subprocess,hashlib
from pathlib import Path
from round_runner import read,save,now,methods,planned_folder,selected_folder,passing,summarize,refresh_catalog,HERE,ROOT,CATALOG
from round_analysis import analyze
r=Path(sys.argv[1]).resolve()
def active(unit):return subprocess.run(['systemctl','--user','is-active','--quiet',unit]).returncode==0
while True:
 seq=read(r/'supplement_sequence_state.json',{})
 if seq.get('stage') in ('METHOD_RUNTIME_CHECK_FAILED','NO_FIELD_RUNTIME_FAILED','BASELINE_RUNTIME_FAILED'):
  save(r/'supplement_delivery.json',dict(status='BLOCKED_METHOD_SETUP',at=now(),detail=seq));sys.exit(1)
 if seq.get('stage')=='FULL_SUPPLEMENT_RUNNING':break
 time.sleep(10)
while active('v2xverse-unattended-all-types.service') or active('v2xverse-round-video-pipeline.service'):time.sleep(10)
state=read(r/'state.json',{})
if state.get('stage') in ('PAUSED','GPU_FAULT_STOPPED','CRITICAL_STOPPED'):
 save(r/'supplement_delivery.json',dict(status=state['stage'],at=now(),detail=state));sys.exit(1)
# If any export failed, one fresh serial replay pass uses the fixed renderer.
missing=[planned_folder(r,j['case'],m) for j in read(r/'plan.json') for m in methods(r)
 if not read(planned_folder(r,j['case'],m)/'video_quality.json',{}).get('ok')]
if missing:
 with (r/'supplement_video_retry.log').open('a') as log:
  subprocess.run([sys.executable,'-u',str(HERE/'round_video_queue.py'),str(r)],cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT)
refresh_catalog();report=summarize(r);analyze(r)
manifest=read(CATALOG/'manifest.json',{});entries=manifest.get('entries',{})
missing=[]
for j in read(r/'plan.json'):
 for m in methods(r):
  f=selected_folder(r,j['case'],m);entry=entries.get(j['case']+'/'+m,{})
  video=Path(entry.get('video','/nonexistent'))
  if not read(f/'result.json',{}).get('native_records') or not read(f/'video_quality.json',{}).get('ok') or not video.is_file() or entry.get('source_trial')!=str(f):missing.append(j['case']+'/'+m)
removed=[]
for row in report.get('retests',[]):
 f=r/row['case']/row['method']/row['attempt']
 if f != selected_folder(r,row['case'],row['method']) and read(f/'video_quality.json',{}).get('ok'):
  p=f/(row['method']+'_CARLA和BEV.mp4')
  if p.is_file():
   removed.append(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),reason='Unsuccessful retry is not selected for display; original public video retained'))
   p.unlink()
save(r/'unselected_retry_video_cleanup.json',dict(at=now(),removed=removed))
status='COMPLETE' if report['finished']==63 and not missing else 'INCOMPLETE'
save(r/'supplement_delivery.json',dict(status=status,at=now(),totals=report['totals'],first_attempt_totals=report['first_attempt_totals'],retests=report['retests'],fixed_cells=63,requested_retests=4,missing_native_or_video=missing,
 video_index=read(r/'round.json')['video_directory']+'/'+Path(read(r/'round.json')['video_directory']).name+'_录像入口.md'))
meta=read(r/'round.json');meta.update(supplement_status=status,supplement_finished_at=now());save(r/'round.json',meta)
current=read(r.parent/'CURRENT_WORK.json',{})
if current.get('active_campaign')==str(r):
 current.update(status='SUPPLEMENT_'+status,supplement_delivery=str(r/'supplement_delivery.json'));save(r.parent/'CURRENT_WORK.json',current)
refresh_catalog()
