"""Wait for the counterexample retest, then finish every declared P21 condition."""
from pathlib import Path
import hashlib,json,subprocess,sys,time,os
HERE=Path(__file__).resolve().parent
revision='p21'
plan=json.loads((HERE/'plan.json').read_text())
all_cells=plan['development']+plan['regressions']
cells=json.loads((HERE/'P21_ORDER.json').read_text())['cells']
first=cells[0]
progress=dict(status='COUNTEREXAMPLE_RETEST_RUNNING',revision=revision,passed=[],remaining=cells)
def save():
 f=HERE/'progress.tmp';f.write_text(json.dumps(progress,indent=2));f.replace(HERE/'progress.json')
first_trial=HERE/'trials'/revision/first[0]/first[1]
start=time.monotonic()
while not (first_trial/'comparison.json').exists():
 if (first_trial/'failure.json').exists() or time.monotonic()-start>3600:
  progress.update(status='STOPPED_FOR_DIAGNOSIS',failed=first);save();raise SystemExit(4)
 time.sleep(5)
for case,condition in cells:
 receipt=HERE/'trials'/revision/case/condition/'comparison.json'
 recovery=receipt.parent/'audit_recovery.json'
 if recovery.is_file():
  # A completed native evaluation can be audited again without respawning its world.
  # Do not allow a partially written comparison to advance the queue.
  while True:
   attempt=json.loads(recovery.read_text())
   if attempt['status']=='PASSED' and receipt.is_file():
    if hashlib.sha256(receipt.read_bytes()).hexdigest()!=attempt['comparison_sha256']:
     raise RuntimeError('Recovered comparison identity changed')
    media=json.loads((receipt.parent/'recovery_media_identity.json').read_text())
    if not all(hashlib.sha256((receipt.parent/'run'/name).read_bytes()).hexdigest()==h for name,h in media.items()):
     progress.update(status='STOPPED_FOR_DIAGNOSIS',failed=[case,condition],reason='native media identity changed');save();raise SystemExit(4)
    break
   launch=json.loads((HERE/'P21_RTV_RECOVERY_LAUNCH.json').read_text())
   pidfile=Path('/proc')/str(launch['pid'])/'cmdline'
   if attempt['status']=='FAILED' or not pidfile.exists() or b'recover_finished_audit.py' not in pidfile.read_bytes():
    progress.update(status='STOPPED_FOR_DIAGNOSIS',failed=[case,condition],reason='post-run audit did not pass');save();raise SystemExit(4)
   if progress['status']!='RECOVERING_POST_AUDIT':
    progress['status']='RECOVERING_POST_AUDIT';save()
   time.sleep(5)
 if not receipt.exists():
  if receipt.parent.exists():raise RuntimeError('Preserve incomplete trial for diagnosis: '+str(receipt.parent))
  progress['status']='RUNNING';save()
  code=subprocess.call([sys.executable,'-u',str(HERE/'trial.py'),revision,case,condition,'--show-bev'])
  if code:
   progress.update(status='STOPPED_FOR_DIAGNOSIS',failed=[case,condition],returncode=code);save();raise SystemExit(code)
 comparison=json.loads(receipt.read_text())
 if not all(comparison['checks'].values()):
  progress.update(status='STOPPED_FOR_DIAGNOSIS',failed=[case,condition]);save();raise SystemExit(4)
 progress['passed'].append([case,condition]);progress['remaining']=[c for c in cells if c not in progress['passed']];save()
progress.update(status='TRIALS_COMPLETE');save()
print('All declared P21 native conditions passed',flush=True)
