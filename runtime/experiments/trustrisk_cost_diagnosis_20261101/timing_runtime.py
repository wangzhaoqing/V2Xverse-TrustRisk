"""Read-only step observer for a separate timing batch, never installed in old runs."""
import hashlib
import json
import os
from pathlib import Path
from decision_timing import observe_step
from diagnostic_step import profile_call

IMPORT = 'import timing_runtime\n'
INSTALL = '        timing_runtime.install(self)\n'


def audit_agent(path, expected):
    path = Path(path); text = path.read_text(encoding='utf8')
    if not text.startswith(IMPORT) or text.count(INSTALL) != 1: raise ValueError('Unexpected timing-only agent patch')
    original = text[len(IMPORT):].replace(INSTALL, '')
    normalized = hashlib.sha256(original.encode('utf8')).hexdigest()
    if normalized != expected: raise ValueError('Timing-only normalization does not recover frozen agent')
    receipt = dict(scope='Separate timing batch; formal agent and controllers untouched',
        actual_agent_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), normalized_frozen_agent_sha256=normalized,
        only_added_import_and_observer_install=True, control_objects_replaced=False)
    (path.parent/'TIMING_AGENT_DERIVATION.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf8')
    return receipt


def install(agent):
    if getattr(agent, '_tr_decision_timer_installed', False): return
    agent._tr_decision_timer_installed = True
    if os.environ.get('TRUSTRISK_METHOD_LABEL') not in ['M1', 'M2']: raise ValueError('Timing methods must be M1/M2')
    trace = Path(os.environ['TRUSTRISK_RSU_TRACE'])
    path = trace.with_name(trace.stem.replace('_timing', '')+'_decision_timing.jsonl')
    profile_path=trace.with_name(trace.stem.replace("_timing", "")+"_call_profile.jsonl")
    def profile_sink(record):
        with profile_path.open("a",encoding="utf8") as stream:stream.write(json.dumps(record,allow_nan=False)+"\n")
    def sink(record):
        record["instrumentation"]="CPROFILE_DIAGNOSTIC_NOT_LATENCY_BENCHMARK"
        with path.open('a', encoding='utf8') as stream: stream.write(json.dumps(record, allow_nan=False)+'\n')
    for index, manager in enumerate(agent.infer.trust_risk_decision):
        def context(index=index):
            return dict(step=agent.step, method=os.environ['TRUSTRISK_METHOD_LABEL'], manager_index=index,
                staging=agent._gho_scene.ticks <= 40, cuda_launch_blocking=os.environ.get('CUDA_LAUNCH_BLOCKING'))
        manager.step = observe_step(profile_call(manager.step, profile_sink, context), sink, context, budget_ms=200.)
    (path.parent/'TIMING_INSTALL.json').write_text(json.dumps(dict(method=os.environ['TRUSTRISK_METHOD_LABEL'],
        managers=len(agent.infer.trust_risk_decision), budget_ms=200.,
        basis='Declared200ms decision update budget, not perception/network/whole-stack budget',
        scope='cProfile function diagnosis; perturbed elapsed time is NOT a latency benchmark; original manager.step unchanged'), indent=2)+'\n', encoding='utf8')
