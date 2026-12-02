#!/usr/bin/env bash
# Requires a dedicated, empty CARLA 41000 instance and the v2xverse conda env.
set -eu
cd "$(dirname "$0")/../.."
tag="${1:-$(date +%Y%m%d_%H%M%S)}"
port="${2:-41000}"
candidate="${3:-p4}"
exp=experiments/risk_field_decision
out="$PWD/results/decision_campaign_$tag"
mkdir "$out"
(cd "$exp" && python -m unittest -q test_decision test_progress test_campaign test_sweep)
python "$exp/campaign.py" --out "$out" --revision p1 --port "$port" --policy-dir "$exp/baselines/p1"
python "$exp/campaign.py" --out "$out" --revision "$candidate" --port "$port"
python "$exp/campaign_report.py" --out "$out" --candidate "$candidate" --split development --require-pass
bash "$exp/run_optimization.sh" "${tag}_previous" "$port" "$out/policies/$candidate"
python - "$out" "$PWD/results/decision_opt_${tag}_previous" "$candidate" <<'PY'
import json,sys
from pathlib import Path
root,previous=map(Path,sys.argv[1:3])
cells={p.parent.name:json.loads(p.read_text()) for p in previous.glob('*/acceptance.json')}
(root/'previous_regression.json').write_text(json.dumps(dict(root=str(previous),candidate=sys.argv[3],cells=cells),indent=2))
PY
python "$exp/campaign.py" --out "$out" --revision p1 --port "$port" --split validation
python "$exp/campaign.py" --out "$out" --revision "$candidate" --port "$port" --split validation
python "$exp/campaign_report.py" --out "$out" --candidate "$candidate" --split validation --require-pass
python "$exp/historical_p1.py" --out "$out" --candidate "$candidate" --regression "$PWD/results/decision_opt_${tag}_previous"
python "$exp/historical_m0.py" --out "$out" --candidate "$candidate" --regression "$PWD/results/decision_opt_${tag}_previous"
python "$exp/verify_campaign.py" --out "$out" --candidate "$candidate" --require-pass
python "$exp/render_campaign.py" --out "$out" --candidate "$candidate"
