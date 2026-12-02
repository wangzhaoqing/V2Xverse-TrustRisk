#!/usr/bin/env bash
# Use an already running, dedicated CARLA instance. Never resume/overwrite a run.
set -eu
cd "$(dirname "$0")/../.."
tag="${1:-$(date +%Y%m%d_%H%M%S)}"
port="${2:-41000}"
exp=experiments/risk_field_decision
policy="${3:-$exp}"
batch="$PWD/results/decision_opt_$tag"
mkdir "$batch"
(cd "$exp" && python -m unittest -q test_decision test_progress)
for case_id in GHO_Q03 GHO_Q05; do
  for cond in C0 C1; do
    cell="$batch/${case_id}_$cond"
    base="results/trustrisk_main_completion_r4_20261028_021930/formal_main/${case_id}_M2_$cond"
    if [[ "$case_id/$cond" == GHO_Q03/C0 ]]; then base=results/local_m2_20261105_224754; fi
    python - "$port" <<'PY'
import sys,carla
c=carla.Client('127.0.0.1',int(sys.argv[1])); c.set_timeout(60)
if any(a.type_id.startswith(('vehicle.','walker.','sensor.')) for a in c.get_world().get_actors()):
    raise SystemExit('CARLA instance is occupied')
c.load_world('Town05')
PY
    rc=0
    bash scripts/with_legacy_paths.sh python "$exp/run_cell.py" --optimize --policy-dir "$policy" --case "$case_id" --condition "$cond" --port "$port" --out "$cell" > "$cell.log" 2>&1 || rc=$?
    echo "$case_id $cond runner_exit=$rc"
    python "$exp/compare.py" "$base" "$cell" > "$cell/comparison.json"
    python "$exp/check_optimization.py" "$cell"
    if (( rc != 0 )); then exit "$rc"; fi
  done
done
