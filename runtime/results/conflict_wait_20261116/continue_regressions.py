"""Finish every predeclared regression sequentially on the original server."""
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
plan=json.loads((HERE/'plan.json').read_text())
target=json.loads((HERE/'trials/r20a/GHO_Q09/C1/comparison.json').read_text())
assert all(target['checks'].values())
progress=dict(status='REGRESSIONS_RUNNING',revision='r20a',passed=[],remaining=plan['regressions'])
def save():
    temp=HERE/'progress.tmp'
    temp.write_text(json.dumps(progress,indent=2))
    temp.replace(HERE/'progress.json')
save()
for item in plan['regressions']:
    trial=HERE/'trials/r20a'/item['case']/item['condition']
    receipt=trial/'comparison.json'
    if receipt.exists():
        assert all(json.loads(receipt.read_text())['checks'].values()),'Previous failed attempt must be diagnosed'
    else:
        assert not trial.exists(),'Preserve incomplete attempt for diagnosis'
        argv=[sys.executable,'-u',str(HERE/'run_trial.py'),'r20a',item['case'],item['condition']]
        if item['case']=='RTV_Q08':argv.append('--show-bev')
        code=subprocess.call(argv)
        if code:
            progress.update(status='STOPPED_FOR_DIAGNOSIS',failed=item,returncode=code)
            save()
            raise SystemExit(code)
    progress['passed'].append(item)
    progress['remaining']=[r for r in plan['regressions'] if r not in progress['passed']]
    save()
progress.update(status='REGRESSIONS_COMPLETE')
save()
print('All predeclared native regressions passed',flush=True)
