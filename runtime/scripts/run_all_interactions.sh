#!/usr/bin/env bash
# Run the revised fixed 21-condition paired campaign in a detached user service.
set -euo pipefail
script=$(realpath "$0")
if [[ ${1:-} == --worker && -n ${V2XVERSE_RUNNER_ROOT:-} ]]; then
    root=$(realpath "$V2XVERSE_RUNNER_ROOT")
else
    root=$(dirname "$(dirname "$script")")
fi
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
protocol=LEGACY
if [[ ${1:-} == --research ]]; then
    base=$(realpath "${2:?missing research directory}")
    [[ "$base" == "$root/results/decision_research_20261202/"* && -s "$base/plan.json" && -s "$base/policy/level_persistence.py" ]] || exit 2
    campaign_args=(--research "$base")
    trial_args=(--methods P26 --level-persistence --level-policy "$base/policy/level_persistence.py")
    if [[ -f "$base/pilot_gate.json" && ! -s "$base/policy/stage_candidate.py" ]]; then
        echo '综合候选缺少已冻结的接入脚本'
        exit 2
    fi
    if [[ -f "$base/policy/stage_candidate.py" ]]; then trial_args+=(--research-policy "$base/policy"); fi
    methods=(P26)
    if [[ -s "$base/campaign_protocol.json" ]]; then
        protocol=$("$py" - "$base/campaign_protocol.json" <<'PYPROTOCOL'
import json,sys
p=json.load(open(sys.argv[1]))
assert (p['protocol']=='SHARED_ACTIVATION_PAIRED_V1' and p['methods']==['M2','P26']
        or p['protocol']=='COMMON_METHOD_NATIVE21_V1' and p['methods']==['P26'])
print(p['protocol'])
PYPROTOCOL
)
        if [[ "$protocol" == SHARED_ACTIVATION_PAIRED_V1 ]]; then methods=(M2 P26); fi
    fi
fi
if (( ! worker )); then
    if systemctl --user is-active --quiet "$unit"; then echo '评测队列已在运行'; exit 1; fi
    if ! timeout 8 nvidia-smi -L >/dev/null || [[ -n $(journalctl -k -b -o cat --no-pager | grep -E 'NVRM: Xid|Error while waiting for GPU progress' || true) ]]; then
        echo '检测到本次启动的 GPU 故障，停机排查'; exit 1
    fi
    # Bash may read the loop and the trailer at different times. Seal the
    # worker entry point so subsequent edits cannot corrupt a running trial.
    digest=$(sha256sum "$script" | cut -d ' ' -f 1)
    worker_copy="$base/workers/$digest.sh"
    mkdir -p "$base/workers"
    if [[ ! -f "$worker_copy" ]]; then
        install -m 755 "$script" "$worker_copy.tmp.$$"
        mv "$worker_copy.tmp.$$" "$worker_copy"
    fi
    actual_digest=$(sha256sum "$worker_copy" | cut -d ' ' -f 1)
    [[ "$actual_digest" == "$digest" ]] || exit 2
    systemd-run --user --collect --setenv="V2XVERSE_RUNNER_ROOT=$root" -p MemoryHigh=infinity -p MemoryMax=infinity -p CPUQuota=600% -p Nice=8 -p IOWeight=30 --unit="$unit" --working-directory="$root" "$worker_copy" --worker "${campaign_args[@]}"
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
cases=$("$py" - "$base/plan.json" "$protocol" <<'PY'
import json,sys
plan=json.load(open(sys.argv[1]))
assert 0 < len(plan)==len({r['kind'] for r in plan})==len({r['case'] for r in plan}) <= 21
if '/decision_research_20261202/' not in sys.argv[1] or sys.argv[2]=='COMMON_METHOD_NATIVE21_V1':
    assert len(plan)==21
print('\n'.join(r['case'] for r in plan))
PY
)
if [[ "$protocol" == COMMON_METHOD_NATIVE21_V1 ]]; then
    "$py" "$src/native_suite_gate.py" "$base" --validate
fi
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
from video_catalog import resolve_video
v=resolve_video(p.parent,v.name.split('_',1)[0])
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
        # The user authorized unrestricted host RAM on 2026-12-03. Keep the
        # GPU admission check; host RAM is observed, not a fixed 12 GiB gate.
        if ((gpu_free >= 8192)); then return; fi
        echo "$(date -Is) 等待显存：空闲显存 ${gpu_free} MiB；可用内存 ${available} KiB（未设内存门槛）"
        sleep 60
    done
}
# A bounded passive sensor diagnostic uses this same exclusive queue and its
# resource/GPU guards. It never enters the paired benchmark loop or earns a
# scenario success. The marker and frozen source identity must be explicit.
if [[ -e "$base/sensor_pipeline_diagnostic.json" ]]; then
    diagnostic_case=$("$py" - "$base" "$script" "${methods[@]}" <<'PYDIAGVALIDATE'
import hashlib,json,re,sys
from pathlib import Path
base,runner=map(Path,sys.argv[1:3])
assert '/results/decision_research_20261202/' in str(base.resolve()), 'Diagnostic requires isolated research directory'
marker=json.loads((base/'sensor_pipeline_diagnostic.json').read_text())
assert marker.get('mode')=='PASSIVE_SENSOR_PIPELINE_DIAGNOSTIC_V1', 'Unknown diagnostic mode'
assert type(marker.get('planned_pairs_contribute')) is int and marker['planned_pairs_contribute']==0, 'Diagnostic cannot contribute benchmark pairs'
assert type(marker.get('expected_decision_count')) is int and marker['expected_decision_count']==96, 'Diagnostic is bounded to 96 completed decisions'
assert sys.argv[3:]==['P26'] and not (base/'campaign_protocol.json').exists(), 'Diagnostic must be P26 only'
plan=json.loads((base/'plan.json').read_text())
assert isinstance(plan,list) and len(plan)==1, 'Diagnostic needs exactly one plan row'
case=plan[0]['case']
assert isinstance(case,str) and re.fullmatch(r'[A-Za-z0-9_]+',case), 'Unsafe diagnostic case path'
policy=base/'policy'
required={'stage_candidate.py','level_persistence.py','capture_agent_audit.py','measurement_pose.py','capture_pose_contract.py'}
actual={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in policy.glob('*.py')}
assert required.issubset(actual), 'Diagnostic passive policy is incomplete'
frozen=json.loads((policy/'hashes.json').read_text())
assert actual==frozen, 'Frozen diagnostic policy hash mismatch'
folder=base/case/'P26'/'attempt_1'
assert not folder.exists() or not any(folder.iterdir()), 'Diagnostic is one-shot; prior attempt evidence must be preserved'
assert not (base/'diagnostic_outcome.json').exists(), 'Diagnostic outcome already exists; do not retry'
identity=dict(mode=marker['mode'],planned_pairs_contribute=0,expected_decision_count=96,
              case=case,method='P26',policy_hashes=actual,
              marker_sha256=hashlib.sha256((base/'sensor_pipeline_diagnostic.json').read_bytes()).hexdigest(),
              plan_sha256=hashlib.sha256((base/'plan.json').read_bytes()).hexdigest(),
              worker_source=str(runner.resolve()),worker_sha256=hashlib.sha256(runner.read_bytes()).hexdigest())
(base/'diagnostic_launch.identity.json').write_text(json.dumps(identity,indent=2)+'\n')
print(case)
PYDIAGVALIDATE
)
    systemctl --user stop v2xverse-trial-video-replay
    wait_for_resources
    diagnostic_exit=0
    echo "$(date -Is) $diagnostic_case P26 被动传感器管线诊断开始，96个实际决策，不计入42次配对"
    CAPTURE_AGENT_AUDIT_MAX_DECISIONS=96 timeout -k 30s 8h "$py" -u "$src/run_pairs.py" --port 41000 --campaign-dir "$base" --complete-interaction --smooth-l0 --cache-contact-geometry "${trial_args[@]}" --cell "$diagnostic_case" P26 || diagnostic_exit=$?
    "$py" - "$base" "$diagnostic_case" "$diagnostic_exit" <<'PYDIAGOUTCOME'
import hashlib,json,math,sys,time
from pathlib import Path
base=Path(sys.argv[1]);case=sys.argv[2];exit_code=int(sys.argv[3])
folder=base/case/'P26'/'attempt_1';audit=folder/'capture_agent_audit'
paths={name:audit/name for name in ('complete.json','intentional_limit.json','completed.jsonl')}
errors=[];complete={};limit={};rows=[]
for name,path in paths.items():
    if not path.is_file():errors.append('missing_'+name)
    else:
        try:
            value=[json.loads(line) for line in path.read_text().splitlines()] if name.endswith('.jsonl') else json.loads(path.read_text())
            if name.endswith('.json') and not isinstance(value,dict):
                errors.append('invalid_object_'+name)
            elif name=='complete.json':complete=value
            elif name=='intentional_limit.json':limit=value
            elif all(isinstance(r,dict) for r in value):rows=value
            else:errors.append('invalid_rows_'+name)
        except (ValueError,TypeError) as error:errors.append('invalid_'+name+':'+str(error))
if exit_code!=0:errors.append('run_pairs_exit_'+str(exit_code))
if complete.get('mode')!='PASSIVE_SENSOR_PIPELINE_DIAGNOSTIC_V1':errors.append('completion_mode_mismatch')
if complete.get('status')!='COMPLETE_BOUNDED_PASSIVE_DIAGNOSTIC':errors.append('completion_status_mismatch')
if complete.get('expected_decision_count')!=96 or complete.get('completed_decisions')!=96:errors.append('completion_count_mismatch')
if complete.get('native_benchmark_credit') is not False or complete.get('policy_inputs_mutated') is not False:errors.append('completion_not_passive')
if complete.get('terminal_marker_kind')!='intentional_diagnostic_limit_on_next_call':errors.append('termination_contract_mismatch')
if len(rows)!=96:errors.append('completed_jsonl_count_'+str(len(rows)))
if [r.get('decision_ordinal') for r in rows]!=list(range(1,97)):errors.append('completed_decision_ordinals_mismatch')
if any(r.get('stage')!='actual_model_and_control_completed' or r.get('native_benchmark_credit') is not False
       or r.get('policy_inputs_mutated') is not False for r in rows):errors.append('completed_rows_not_passive_model_decisions')
for key in ('agent_step','world_frame'):
    values=[r.get(key) for r in rows]
    if any(type(v) is not int for v in values) or any(a>=b for a,b in zip(values,values[1:])):
        errors.append('completed_'+key+'_not_strictly_increasing')
for row in rows:
    controls=row.get('controls')
    if not isinstance(controls,list) or len(controls)!=1 or not isinstance(controls[0],dict):
        errors.append('missing_actual_ego_control');break
    if any(type(controls[0].get(key)) not in (int,float) or not math.isfinite(controls[0][key])
           for key in ('throttle','brake','steer')):
        errors.append('invalid_actual_ego_control');break
if limit.get('status')!='INTENTIONAL_DIAGNOSTIC_LIMIT_NOT_SCENARIO_RESULT':errors.append('intentional_limit_status_mismatch')
if limit.get('mode')!='PASSIVE_SENSOR_PIPELINE_DIAGNOSTIC_V1' or limit.get('expected_decision_count')!=96 or limit.get('completed_decisions')!=96:
    errors.append('intentional_limit_contract_mismatch')
if limit.get('native_benchmark_credit') is not False or limit.get('policy_inputs_mutated') is not False:
    errors.append('intentional_limit_not_passive')
result_path=folder/'result.json';native={}
if result_path.is_file():
    try:native=json.loads(result_path.read_text())
    except ValueError:errors.append('invalid_native_result')
else:errors.append('missing_returned_native_result')
if native.get('stage_error'):errors.append('native_staging_or_wrapper_error')
identity=json.loads((base/'diagnostic_launch.identity.json').read_text())
for name,expected in identity['policy_hashes'].items():
    path=base/'policy'/name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        errors.append('frozen_policy_changed_'+name)
for name,key in (('plan.json','plan_sha256'),('sensor_pipeline_diagnostic.json','marker_sha256')):
    if hashlib.sha256((base/name).read_bytes()).hexdigest()!=identity[key]:errors.append('launch_input_changed_'+name)
out=dict(mode='PASSIVE_SENSOR_PIPELINE_DIAGNOSTIC_V1',
         status='PASSIVE_AUDIT_COMPLETE_NO_BENCHMARK_CREDIT' if not errors else 'PASSIVE_AUDIT_INCOMPLETE_NO_BENCHMARK_CREDIT',
         planned_pairs_contribute=0,safe_scenario_credit=0,native_benchmark_credit=False,
         expected_decision_count=96,completed_decision_rows=len(rows),process_returned=True,
         run_pairs_exit_code=exit_code,errors=errors,completion=complete,intentional_limit=limit,
         native_record=dict(status=native.get('native_status'),returncode=native.get('returncode'),
                            stage_error=native.get('stage_error'),score_eligible=False),
         evidence_sha256={name:hashlib.sha256(path.read_bytes()).hexdigest()
                          for name,path in paths.items() if path.is_file()},
         worker_source_sha256=identity['worker_sha256'],
         written_at_unix=time.time())
(base/'diagnostic_outcome.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(status=out['status'],completed_decision_rows=len(rows),errors=errors)))
sys.exit(0 if not errors else 1)
PYDIAGOUTCOME
    exit
fi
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
            current_args=("${trial_args[@]}")
            if [[ "$protocol" == SHARED_ACTIVATION_PAIRED_V1 ]]; then
                current_args=(--methods M2 P26 --fixture-policy "$base/fixture_policy")
                if [[ "$method" == P26 ]]; then
                    current_args+=(--level-persistence --level-policy "$base/policy/level_persistence.py" --research-policy "$base/policy")
                fi
            elif [[ "$protocol" == COMMON_METHOD_NATIVE21_V1 ]]; then
                current_args+=(--fixture-policy "$base/fixture_policy")
            fi
            timeout -k 30s 8h "$py" -u "$src/run_pairs.py" --port 41000 --campaign-dir "$base" --complete-interaction --smooth-l0 --cache-contact-geometry "${current_args[@]}" --cell "$name" "$method" || echo "评测进程退出 $?"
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
        if [[ ${#campaign_args[@]} -gt 0 ]]; then
            "$py" "$src/research_gate.py" --videos "$(dirname "$base")"
        fi
        if [[ "$protocol" == SHARED_ACTIVATION_PAIRED_V1 ]]; then
            "$py" "$src/shared_pair_gate.py" "$base"
        elif [[ "$protocol" == COMMON_METHOD_NATIVE21_V1 ]]; then
            "$py" "$src/native_suite_gate.py" "$base"
        elif [[ -f "$base/pilot_gate.json" ]]; then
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
