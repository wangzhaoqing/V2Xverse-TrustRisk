"""Bounded repeats of existing collision cells; retain all outcomes and first-pass counts."""
import fcntl,json,os,signal,subprocess,sys,threading,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from round_runner import ROOT,HERE,CATALOG,read,save,now,digest,passing,summarize,refresh_catalog,write_units,gpu_fault
from run_pairs import reset_project_server
from round_analysis import analyze
r=Path(sys.argv[1]).resolve()
request=read(r/'collision_retest_plan.json')
stop=threading.Event();lock=threading.RLock();active={}
for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,lambda *_:stop.set())
guard=(CATALOG/'round_queue.lock').open('w');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
ports=[43000,43200];units=write_units(ports)
def snapshot(stage,**extra):
 results=[]
 for row in request['cells']:
  for attempt in row['attempts']:
   f=r/row['case']/'P26'/attempt;d=read(f/'result.json')
   results.append(dict(case=row['case'],attempt=attempt,finished=bool(d and d.get('native_records')),
       status=d.get('native_status') if d else None,passed=passing(d),
       collisions=d.get('collision_count') if d else None,video_ok=read(f/'video_quality.json',{}).get('ok',False)))
 value=dict(stage=stage,at=now(),planned=6,native_finished=sum(x['finished'] for x in results),
     passed_attempts=sum(x['passed'] for x in results),active=dict(active),attempts=results,**extra)
 save(r/'collision_retest_state.json',value)
 save(r/'state.json',dict(stage=stage,fixed_denominator=63,finished=63,collision_retest=value,updated_at=now()))
 return value

def lane(row,port,unit):
 for attempt in row['attempts']:
  if stop.is_set():break
  folder=r/row['case']/'P26'/attempt
  if (folder/'result.json').exists():continue
  faults=gpu_fault()
  if faults:
   save(r/'collision_retest_gpu_fault.json',dict(at=now(),evidence=faults));stop.set();break
  with lock:active[str(port)]=dict(case=row['case'],attempt=attempt,started_at=now())
  env=dict(os.environ,V2X_ROUND_SERVER_UNIT=unit,V2X_ROUND_PORT=str(port),V2X_ROUND_LANE=str(port),V2X_VIDEO_NATIVE_HQ='1')
  cmd=[sys.executable,'-u',str(HERE/'run_pairs.py'),'--port',str(port),'--campaign-dir',str(r),
       '--complete-interaction','--smooth-l0','--level-persistence','--common-policy',str(r/'policy'),
       '--fixture-policy',str(r/'fixture_policy'),'--cell',row['case'],'P26','--attempt',attempt]
  with (r/'logs'/(row['case']+'_P26_'+attempt+'.log')).open('a') as log:
   p=subprocess.Popen(cmd,cwd=str(ROOT),env=env,stdout=log,stderr=subprocess.STDOUT)
   while p.poll() is None:
    if stop.wait(3):p.terminate();break
   try:p.wait(timeout=30)
   except subprocess.TimeoutExpired:p.kill();p.wait()
  result=read(folder/'result.json',{})
  if not result.get('native_records') or result.get('stage_error'):
   save(r/'collision_retest_infrastructure_failure.json',dict(case=row['case'],attempt=attempt,result=result,at=now()))
   stop.set();break
  with lock:active.pop(str(port),None)
 subprocess.run(['systemctl','--user','stop',unit])

try:
 with ThreadPoolExecutor(max_workers=2) as pool:
  futures=[pool.submit(lane,row,p,u) for row,p,u in zip(request['cells'],ports,units)]
  while not all(f.done() for f in futures):
   with lock:snapshot('COLLISION_RETEST_NATIVE');refresh_catalog()
   time.sleep(5)
  for f in futures:f.result()
finally:
 for u in units:subprocess.run(['systemctl','--user','stop',u])
if stop.is_set():snapshot('PAUSED_OR_INFRASTRUCTURE_STOPPED');sys.exit(1)
replay_guard=(CATALOG/'round_replay.lock').open('w');fcntl.flock(replay_guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
replay=write_units([41880])[0]
os.environ.update(V2X_ROUND_SERVER_UNIT=replay,V2X_ROUND_PORT='41880',SDL_VIDEODRIVER='dummy',SDL_AUDIODRIVER='dummy')
errors=[];removed=[]
for row in request['cells']:
 for attempt in row['attempts']:
  if stop.is_set():break
  folder=r/row['case']/'P26'/attempt
  snapshot('COLLISION_RETEST_VIDEO',rendering=str(folder))
  try:
   if gpu_fault():raise RuntimeError('GPU fault detected before replay')
   reset_project_server(41880)
   with (folder/'hq_pipeline.log').open('a') as log:
    subprocess.run([sys.executable,'-u',str(HERE/'repair_native_video.py'),str(folder)],env=os.environ.copy(),
      stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1800)
   quality=read(folder/'video_quality.json',{});receipt=read(folder/'video_receipt.json',{})
   ok=bool(quality.get('passed') and quality.get('coverage_verified') and not receipt.get('black_frames') and not receipt.get('white_frames'))
   video=folder/'P26_CARLA和BEV.mp4'
   quality.update(ok=ok,round=r.name,checked_at=now(),sha256=digest(video));save(folder/'video_quality.json',quality)
   if not ok:raise RuntimeError('Video completeness check failed')
   cfg=read(r/'supplement.json');cell=cfg['reruns'][row['case']+'/P26']
   if passing(read(folder/'result.json')) and cell.get('selected_attempt','attempt_1')=='attempt_1':
    cell['selected_attempt']=attempt;cell['selected_at']=now();save(r/'supplement.json',cfg)
    refresh_catalog()  # atomically replaces the old public MP4 only after complete verification
   if video.exists():
    removed.append(dict(path=str(video),sha256=digest(video),reason='Non-selected repeat video; complete raw result and video receipt retained'))
    video.unlink()
  except Exception as error:
   errors.append(dict(case=row['case'],attempt=attempt,error=repr(error),at=now()))
   save(folder/'collision_retest_video_failure.json',errors[-1])
  finally:subprocess.run(['systemctl','--user','stop',replay])
 if stop.is_set():break
final=snapshot('ROUND_FINISHED' if not errors and not stop.is_set() else 'COLLISION_RETEST_NEEDS_ATTENTION',video_errors=errors)
report=summarize(r);analyze(r);refresh_catalog()
save(r/'collision_retest_report.json',dict(completed_at=now(),status=final['stage'],first_attempt_totals=report['first_attempt_totals'],
 selected_totals=report['totals'],retest=final,deleted_nonselected_videos=removed,
 interpretation='Display may select a successful repeat. Original first-pass outcomes and every repeat remain; selected success rate is not a first-pass reliability estimate.'))
meta=read(r/'round.json');meta.update(finished_at=now(),status=final['stage'],collision_retest_status=final['stage']);save(r/'round.json',meta)
current=read(r.parent/'CURRENT_WORK.json');current.update(status=final['stage'],collision_retest_report=str(r/'collision_retest_report.json'));save(r.parent/'CURRENT_WORK.json',current)
refresh_catalog()
