#!/usr/bin/env bash
set -eo pipefail
cd /home/wangzhaoqing/V2Xverse/runtime
source /home/wangzhaoqing/miniconda3/etc/profile.d/conda.sh
conda activate v2xverse
python - <<'PY'
import json,pathlib,time
root=pathlib.Path('results/field_planning_20261113')
while True:
    state=json.loads((root/'state.json').read_text())
    if state['status']=='STOPPED_FOR_DIAGNOSIS':break
    if state['status'] in ('WALL_TIMEOUT',):raise RuntimeError(state)
    time.sleep(15)
marker=root/'stop_after_current.json'
assert json.loads(marker.read_text())['revision']=='r17'
marker.unlink()
PY
python -u experiments/risk_field_decision/field_campaign.py --root results/field_planning_20261113 \
  --revision r17 --cases R3A_F01 --conditions C0
bash experiments/risk_field_decision/run_field_campaign.sh 20261113 41000 r17
