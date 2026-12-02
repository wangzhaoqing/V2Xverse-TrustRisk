#!/usr/bin/env bash
# Run with an activated v2xverse environment and an empty, dedicated native world.
set -eo pipefail
cd "$(dirname "$0")/../.."
tag=${1:-$(date +%Y%m%d_%H%M%S)}
port=${2:-41000}
revision=${3:-field_v1}
result_dir="$PWD/results/field_planning_$tag"
experiment_dir=experiments/risk_field_decision
if [ -n "${4:-}" ]; then
  mkdir -p "$result_dir"
  python - "$4" "$result_dir/evaluation_plan.json" <<'PY'
import pathlib,sys,shutil
source,dest=map(pathlib.Path,sys.argv[1:])
if dest.exists():
    assert dest.read_bytes()==source.read_bytes(), 'Declared evaluation plan cannot change on resume'
else:
    shutil.copyfile(str(source),str(dest))
PY
fi
python "$experiment_dir/field_campaign.py" --root "$result_dir" --port "$port" \
  --revision "$revision" --split development
python "$experiment_dir/field_analysis.py" --root "$result_dir" --revision "$revision"
PYTHONPATH="$experiment_dir${PYTHONPATH:+:$PYTHONPATH}" python -m bev.audit_campaign \
  --root "$result_dir" --revision "$revision"
python "$experiment_dir/field_report.py" --root "$result_dir" --revision "$revision" \
  --split development --require-pass
python "$experiment_dir/field_campaign.py" --root "$result_dir" --port "$port" \
  --revision "$revision" --split validation
python "$experiment_dir/field_analysis.py" --root "$result_dir" --revision "$revision"
python "$experiment_dir/field_report.py" --root "$result_dir" --revision "$revision" \
  --split all --require-pass
python "$experiment_dir/field_plot.py" "$result_dir/report_${revision}_all.json" \
  --out "$result_dir/comparison_$revision"
