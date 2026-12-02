#!/usr/bin/env bash
set -eo pipefail
cd /home/wangzhaoqing/V2Xverse/runtime
source /home/wangzhaoqing/miniconda3/etc/profile.d/conda.sh
conda activate v2xverse
python -u experiments/risk_field_decision/field_campaign.py \
  --root results/field_planning_20261112 --revision r16 --split development \
  --cases GHO_Q09 --conditions C0 \
  >results/field_planning_20261112/r16_pilot.log 2>&1
python experiments/risk_field_decision/field_analysis.py \
  --root results/field_planning_20261112 --revision r16
python - <<'PY'
import json
from pathlib import Path
p=Path('results/field_planning_20261112/GHO_Q09/C0')
a=json.loads((p/'baseline/measurement.json').read_text())
b=json.loads((p/'r16/measurement.json').read_text())
d=json.loads((p/'r16/diagnostics.json').read_text())
assert b['task_complete'] and b['safe'] and b['evidence_ok']
assert b['game_s']<=a['game_s'], 'Pilot still slower: diagnose before expansion'
assert all(d[k] for k in ('accepted_native_safe','continuation_confirmation','continuation_native_safety','continuation_exact_fused_forecasts','continuation_clock','stationary_corridor_evidence','stationary_corridor_confirmation'))
PY
bash experiments/risk_field_decision/run_field_campaign.sh 20261112 41000 r16
