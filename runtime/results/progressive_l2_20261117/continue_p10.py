"""Wait for the counterexample retest, then finish every declared P10 condition."""
from pathlib import Path
import json,subprocess,sys,time,os
HERE=Path(__file__).resolve().parent
revision='p10'
plan=json.loads((HERE/'plan.json').read_text())
all_cells=plan['development']+plan['regressions']
first=['RTV_Q08','C0'];cells=json.loads((HERE/'P10_ORDER.json').read_text())['cells']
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
print('All declared P10 native conditions passed',flush=True)
