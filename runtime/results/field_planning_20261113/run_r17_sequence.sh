#!/usr/bin/env bash
set -eo pipefail
cd /home/wangzhaoqing/V2Xverse/runtime
source /home/wangzhaoqing/miniconda3/etc/profile.d/conda.sh
conda activate v2xverse
pilot=results/field_planning_20261112/R3A_F02/C1/r17/measurement.json
while [ ! -f "$pilot" ]; do sleep 15; done
python - <<'PY'
import json,pathlib,shutil,hashlib
old=pathlib.Path('results/field_planning_20261112');new=pathlib.Path('results/field_planning_20261113')
s=old/'R3A_F02/C1/r17';m=json.loads((s/'measurement.json').read_text())
assert m['task_complete'] and m['safe'] and m['evidence_ok'], 'Pilot rejected; diagnose before expansion'
assert m['native_status']=='Completed' and not m['physical_offroad']
shutil.copytree(str(old/'policies/r17'),str(new/'policies/r17'))
d=new/'R3A_F02/C1/r17';shutil.copytree(str(s),str(d),ignore=shutil.ignore_patterns('__pycache__'))
files={str(p.relative_to(d)):hashlib.sha256(p.read_bytes()).hexdigest() for p in d.rglob('*') if p.is_file()}
(d/'EVIDENCE_REUSE.json').write_text(json.dumps(dict(source=str(s.resolve()),kind='same_frozen_revision_completed_pilot',files_sha256=files),indent=2))
print('Pilot completed safely; exact frozen evidence adopted, expanding predeclared matrix.',flush=True)
PY
bash experiments/risk_field_decision/run_field_campaign.sh 20261113 41000 r17
