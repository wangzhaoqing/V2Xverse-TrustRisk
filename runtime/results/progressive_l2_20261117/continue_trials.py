"""Resume the declared sequence; one original CARLA world, immutable policy."""
from pathlib import Path
import json,subprocess,sys
HERE=Path(__file__).resolve().parent
plan=json.loads((HERE/'plan.json').read_text());revision='p2'
cells=plan['development']+plan['regressions']
progress=dict(status='RUNNING',revision=revision,passed=[],remaining=cells)
def save():
 f=HERE/'progress.tmp';f.write_text(json.dumps(progress,indent=2));f.replace(HERE/'progress.json')
for case,condition in cells:
 receipt=HERE/'trials'/revision/case/condition/'comparison.json'
 if not receipt.exists():
  if receipt.parent.exists():raise RuntimeError('Preserve incomplete attempt for diagnosis: '+str(receipt.parent))
  code=subprocess.call([sys.executable,'-u',str(HERE/'trial.py'),revision,case,condition,'--show-bev'])
  if code:
   progress.update(status='STOPPED_FOR_DIAGNOSIS',failed=[case,condition],returncode=code);save();raise SystemExit(code)
 comparison=json.loads(receipt.read_text())
 if not all(comparison['checks'].values()):
  progress.update(status='STOPPED_FOR_DIAGNOSIS',failed=[case,condition]);save();raise SystemExit(4)
 progress['passed'].append([case,condition]);progress['remaining']=[item for item in cells if item not in progress['passed']];save()
progress.update(status='TRIALS_COMPLETE');save()
print('All declared native conditions passed',flush=True)
