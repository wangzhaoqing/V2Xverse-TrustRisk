"""Audit one frozen decision implementation across a campaign, not its score."""
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def core_files(staged,native_manifest=False):
    return {k:v for k,v in staged.items()
            if k.startswith('l2_field/') or k in ('level_persistence.py','interaction_episode.py',
                'safe_wait.py','level_evidence.py','live_policy.py','nominal_servo.py')
            or native_manifest and (k.startswith('kinodynamic_runtime/') and k.endswith('.py')
                                    or k in ('paired_agent.py','hud_output.py'))}


def _native_method(folder,staged,errors):
    """Audit the new runtime protocol without changing old no-manifest scope."""
    manifest=folder/'kinodynamic_manifest.json'
    if not manifest.exists():
        if any(k.startswith('kinodynamic_runtime/') for k in staged):
            errors.append('native_runtime_manifest_missing')
        return False,None
    data=read(manifest);hashes=data.get('source_hashes')
    if not isinstance(hashes,dict) or not hashes:
        errors.append('native_runtime_source_manifest_missing')
        return True,None
    required=('paired_agent.py','hud_output.py',
              'kinodynamic_runtime/kinodynamic_native/runtime_factory.py',
              'kinodynamic_runtime/kinodynamic_native/planner_hook.py',
              'kinodynamic_runtime/kinodynamic_native/tick_hook.py',
              'kinodynamic_runtime/kinodynamic_native/wire_selection.py')
    if any(name not in hashes or name not in staged for name in required):
        errors.append('missing_native_runtime_core_identity')
    for name,expected in hashes.items():
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            errors.append('unsafe_native_source_path:'+name);continue
        path=folder/relative
        try:path.resolve().relative_to(folder.resolve())
        except ValueError:
            errors.append('unsafe_native_source_path:'+name);continue
        if not path.is_file() or path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            errors.append('native_staged_source_changed:'+name)
        if (name.startswith('kinodynamic_runtime/') and name.endswith('.py')
                or name in ('paired_agent.py','hud_output.py')) and staged.get(name)!=expected:
            errors.append('native_runtime_manifest_source_mismatch:'+name)
    config={name:data.get(name) for name in ('source_manifest_sha256','solver_module','search_budget','monitor_mode')}
    config['native_postprocess_sha256']=(data.get('native_postprocess') or {}).get('sha256')
    if (config['solver_module'] not in ('priority_solver','viability_solver','anchor_solver')
            or not isinstance(config['search_budget'],dict) or not config['search_budget']
            or config['monitor_mode']!='joint_convex'):
        errors.append('invalid_native_runtime_configuration')
    return True,config


def audit(campaign):
    campaign=Path(campaign)
    expected=read(campaign/'policy/hashes.json')
    actual={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (campaign/'policy').glob('*.py')}
    issues={};checked=[];pending=[];reference=None;reference_case=None
    native_reference=None;native_reference_case=None
    if actual!=expected:issues['frozen_policy']=['source_changed_since_freeze']
    for job in read(campaign/'plan.json'):
        case=job['case'];folder=campaign/case/'P26/attempt_1';identity=folder/'candidate_identity.json'
        if not identity.exists():
            if (folder/'result.json').exists():issues[case]=['terminal_missing_method_identity']
            else:pending.append(case)
            continue
        data=read(identity);errors=[]
        if data.get('candidate')!=campaign.name:errors.append('different_candidate')
        if data.get('policy_hashes')!=expected:errors.append('different_policy_or_embedded_parameters')
        staged=data.get('staged_sha256',{})
        native,config=_native_method(folder,staged,errors)
        core=core_files(staged,native)
        if not core or 'level_persistence.py' not in core or 'l2_field/risk_planner.py' not in core:
            errors.append('missing_core_source_identity')
        elif reference is None:
            reference=core;reference_case=case
        elif core!=reference:
            errors.append('different_staged_core_from:'+reference_case)
        if native and config is not None:
            if native_reference is None:
                native_reference=config;native_reference_case=case
            elif config!=native_reference:
                errors.append('different_native_runtime_configuration_from:'+native_reference_case)
        if errors:issues[case]=errors
        checked.append(case)
    return dict(decision='inconsistent' if issues else 'consistent_for_observed_trials',
                checked_cases=checked,pending_cases=pending,issues=issues,
                core_reference_case=reference_case,
                native_runtime_reference_case=native_reference_case,
                scope='Frozen policy, embedded constants and recorded staged core hashes. Does not prove runtime-input independence or generalization.',
                limitations=['Runtime configuration and environment need separate review.',
                             'No scenario-specific branches requires source/dataflow review.',
                             'Unseen routes and interactions require native testing.'])


if __name__=='__main__':
    import sys
    report=audit(Path(sys.argv[1]));print(json.dumps(report,ensure_ascii=False,indent=2))
