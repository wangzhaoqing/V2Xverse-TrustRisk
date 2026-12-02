#!/usr/bin/env bash
# Run the revised fixed 21-condition paired campaign in a detached user service.
set -euo pipefail
script=$(realpath "$0")
root=$(dirname "$(dirname "$script")")
cd "$root"
unit=v2xverse-unattended-all-types
base="$root/results/scenario_diversity_20261128/fixture_regression_v3"
src="$root/experiments/risk_field_decision/scenario_diversity"
py="$HOME/miniconda3/envs/v2xverse/bin/python"
worker=0
if [[ ${1:-} == --worker ]]; then worker=1; shift; fi
campaign_args=()
trial_args=()
methods=(M2 P26)
if [[ ${1:-} == --research ]]; then
    base=$(realpath "${2:?missing research directory}")
    [[ "$base" == "$root/results/decision_research_20261202/"* && -s "$base/plan.json" && -s "$base/policy/level_persistence.py" ]] || exit 2
    campaign_args=(--research "$base")
    trial_args=(--methods P26 --level-persistence --level-policy "$base/policy/level_persistence.py")
    if [[ -f "$base/policy/stage_candidate.py" ]]; then trial_args+=(--research-policy "$base/policy"); fi
    methods=(P26)
fi
if (( ! worker )); then
    if systemctl --user is-active --quiet "$unit"; then echo '评测队列已在运行'; exit 1; fi
    if ! timeout 8 nvidia-smi -L >/dev/null || [[ -n $(journalctl -k -b -o cat --no-pager | grep -E 'NVRM: Xid|Error while waiting for GPU progress' || true) ]]; then
        echo '检测到本次启动的 GPU 故障，停机排查'; exit 1
    fi
    systemd-run --user --collect -p MemoryHigh=11G -p MemoryMax=14G -p CPUQuota=600% -p Nice=8 -p IOWeight=30 --unit="$unit" --working-directory="$root" "$script" --worker "${campaign_args[@]}"
    exit
fi
exec 9>"$base/unattended.lock"
flock -n 9 || exit 1
exec >>"$base/unattended.log" 2>&1
for other in v2xverse-fixture-regression-v3 v2xverse-diversity-video-repairs-20261128; do
    if systemctl --user is-active --quiet "$other"; then echo "资源已由 $other 使用"; exit 1; fi
done
export PYTHONPATH="$src:$src/.."
trap 'systemctl --user stop v2xverse-paired-carla-20261126 v2xverse-trial-video-replay || true' EXIT
cases=$("$py" - "$base/plan.json" <<'PY'
import json,sys
plan=json.load(open(sys.argv[1]))
assert 0 < len(plan)==len({r['kind'] for r in plan})==len({r['case'] for r in plan}) <= 21
if '/decision_research_20261202/' not in sys.argv[1]:
    assert len(plan)==21
print('\n'.join(r['case'] for r in plan))
PY
)
terminal() {
    "$py" - "$folder/result.json" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
r=json.loads(p.read_text()) if p.is_file() else {}
sys.exit(0 if r.get('native_records') and r.get('native_status') not in (None,'NO_NATIVE_TERMINAL') else 1)
PY
}
video_ok() {
    "$py" - "$folder/video_receipt.json" "$folder/${method}_CARLA和BEV.mp4" <<'PY'
import json,sys
from pathlib import Path
p,v=map(Path,sys.argv[1:])
r=json.loads(p.read_text()) if p.exists() else {}
sys.exit(0 if v.is_file() and v.stat().st_size and r.get('presentation_quality')=='HIGH_720P_V1'
         and r.get('coverage_verified') and r.get('frames',0)>0 and not any(r.get(x) for x in ('error','black_frames','white_frames')) else 1)
PY
}
# Stop this campaign on a new kernel GPU fault, even during a long trial.
watch_gpu_faults() {
    journalctl -k -b -f -n 0 -o cat | while IFS= read -r event; do
        case "$event" in
            *"NVRM: Xid"*|*"Error while waiting for GPU progress"*)
                echo "$(date -Is) GPU异常，暂停本批次：$event"
                systemctl --user stop --no-block "$unit" v2xverse-paired-carla-20261126 v2xverse-trial-video-replay
                break ;;
        esac
    done
}
watch_gpu_faults &
wait_for_resources() {
    local available gpu_free
    while true; do
        available=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
        gpu_free=$(timeout -k 2 6 nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits) || {
            echo "$(date -Is) GPU查询失败，暂停本批次"; exit 1;
        }
        if ((available >= 12*1024*1024 && gpu_free >= 8192)); then return; fi
        echo "$(date -Is) 等待资源：可用内存 ${available} KiB，空闲显存 ${gpu_free} MiB"
        sleep 60
    done
}
missing=0
mapfile -t planned_cases <<< "$cases"
for name in "${planned_cases[@]}"; do
    for method in "${methods[@]}"; do
        folder="$base/$name/$method/attempt_1"
        for attempt in 1 2; do
            if terminal; then break; fi
            systemctl --user stop v2xverse-trial-video-replay
            wait_for_resources
            if [[ -f "$folder/result.json" ]]; then
                mv -- "$folder" "${folder}_infra_$(date +%s%N)"
            fi
            echo "$(date -Is) $name $method 开始 第$attempt次"
            timeout -k 30s 8h "$py" -u "$src/run_pairs.py" --port 41000 --campaign-dir "$base" --complete-interaction --smooth-l0 --cache-contact-geometry "${trial_args[@]}" --cell "$name" "$method" || echo "评测进程退出 $?"
        done
        if ! terminal; then echo "$(date -Is) $name $method 缺少原生终态，继续下一项"; missing=$((missing+1)); fi
        for attempt in 1 2; do
            if video_ok; then break; fi
            if [[ ! -s "$folder/decision_hud.jsonl" ]]; then break; fi
            systemctl --user stop v2xverse-paired-carla-20261126
            wait_for_resources
            systemctl --user restart v2xverse-trial-video-replay &&
                timeout -k 15s 30m "$py" -u "$src/repair_native_video.py" "$folder" >>"$folder/unattended_video.log" 2>&1 || echo "录像导出退出 $?"
        done
        if ! video_ok; then echo "$(date -Is) $name $method 缺少经核验的完整录像"; missing=$((missing+1)); fi
        "$py" -c 'from bev.watch_trial_videos import index; index([])' || echo '录像索引更新失败'
        if [[ -f "$base/pilot_gate.json" ]]; then
            "$py" "$src/research_comparison.py" "$base"
            "$py" "$src/research_gate.py" "$base"
        fi
    done
done
actual=$("$py" - "$base" "${methods[@]}" <<'PYCOUNT'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
count=0
for job in json.loads((root/'plan.json').read_text()):
    for method in sys.argv[2:]:
        result=root/job['case']/method/'attempt_1/result.json'
        if result.is_file():
            row=json.loads(result.read_text())
            count+=bool(row.get('native_records') and row.get('native_status') not in (None,'NO_NATIVE_TERMINAL'))
print(count)
PYCOUNT
)
total=$(( ${#planned_cases[@]} * ${#methods[@]} ))
echo "$(date -Is) 实际取得原生终态 $actual/$total"
((actual == total)) || exit 1
echo "$(date -Is) 全部 $total 项已遍历，缺失结果或录像数量 $missing"
((missing == 0))
