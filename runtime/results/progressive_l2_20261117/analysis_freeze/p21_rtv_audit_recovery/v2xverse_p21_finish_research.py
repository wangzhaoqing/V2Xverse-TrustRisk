import json, pathlib, shutil, subprocess, sys, time
r=pathlib.Path.cwd(); rev='p21'
def save_state(**changes):
 p=r/'CURRENT_WORK.json'; state=json.loads(p.read_text())
 if state.get('order')!='P21_ORDER.json':return
 state.update(changes)
 tmp=r/'CURRENT_WORK.next.json';tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(p)
prior=None
while True:
 data=json.loads((r/'progress.json').read_text())
 if data.get('revision')!=rev:break
 signature=(data.get('status'),len(data.get('passed',[])))
 if signature!=prior:
  print(data,flush=True);save_state(native_conditions_completed=signature[1],status=signature[0],remaining=data.get('remaining',[]))
  prior=signature
 if data['status']=='STOPPED_FOR_DIAGNOSIS':
  stop=r/'progress_p21_stopped.json'
  if not stop.exists():shutil.copyfile(r/'progress.json',stop)
  save_state(current_revision='P21 stopped; inspect failed comparison or native driver',failed=data.get('failed'));break
 if data['status']=='TRIALS_COMPLETE':
  metrics=r/'trajectory_metrics_p21.json';summary=json.loads(metrics.read_text())['summary'] if metrics.exists() else {}
  if summary.get('paired_safe_full_route_conditions')!=6:
   time.sleep(10);continue
  subprocess.run([sys.executable,str(r/'report_trials.py'),'--revision',rev],check=True)
  for suffix in ('json','md'):
   source=r/('report.'+suffix);out=r/('report_p21.'+suffix)
   if out.exists():assert out.read_bytes()==source.read_bytes()
   else:shutil.copyfile(source,out)
  subprocess.run([sys.executable,str(r/'compare_p21_p12.py'),'--revision',rev],check=True)
  save_state(current_revision='P21 seven native checks and three efficiency comparisons passed; release smoke pending',comparison='p21_vs_p12.json')
  break
 time.sleep(10)
