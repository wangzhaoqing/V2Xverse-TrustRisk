"""Candidate-only native21 acceptance; historical/paired totals stay separate.

This gate never executes a trial or manufactures a paired M2 arm. Every
planned condition remains in denominator21, including failures and pending
conditions. Complete safety still requires a separately bound flow review.
"""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import re

from research_comparison import arm,totals,IDENTITY
from method_consistency import audit as method_audit
from shared_pair_gate import video_verified,fixture_evidence
from video_catalog import resolve_video

PROTOCOL='COMMON_METHOD_NATIVE21_V1'


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def encoded(value):return json.dumps(value,ensure_ascii=False,indent=2)+'\n'
def _hash(value):return isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value) is not None


def validate(campaign):
    campaign=Path(campaign);protocol=read(campaign/'campaign_protocol.json');plan=read(campaign/'plan.json')
    if protocol.get('protocol')!=PROTOCOL or protocol.get('methods')!=['P26']:
        raise ValueError('Native21 requires the explicit candidate-only protocol and methods[P26]')
    if (not isinstance(plan,list) or len(plan)!=21 or len({j['case'] for j in plan})!=21
            or len({j['kind'] for j in plan})!=21 or any(not re.fullmatch('[A-Za-z0-9_]+',j['case']) for j in plan)):
        raise ValueError('Native21 requires exactly21 unique safe case paths and interaction kinds')
    if protocol.get('planned_types',21)!=21 or protocol.get('planned_trials',21)!=21:
        raise ValueError('Native21 cannot change the fixed21 denominator')
    if not _hash(protocol.get('runtime_source_manifest_sha256')):
        raise ValueError('Independent frozen runtime_source_manifest_sha256 required')
    if not isinstance(protocol.get('fixture_revision'),str) or not protocol['fixture_revision']:
        raise ValueError('Explicit frozen fixture revision required')
    fixture=campaign/'fixture_policy';frozen=read(fixture/'hashes.json')
    actual={p.name:sha(p) for p in fixture.glob('*.py')}
    if actual!=frozen or not {'native_fixture_entry.py','route_activation.py'}<=actual.keys():
        raise ValueError('Frozen shared fixture policy source mismatch')
    return protocol,plan,frozen


def input_identity_issues(job,observed,protocol):
    errors=[key+':missing_actual_identity' for key in IDENTITY if observed.get(key) is None]
    if observed.get('condition')!=job.get('condition'):errors.append('condition_mismatch')
    if 'seed' in protocol and observed.get('seed')!=protocol['seed']:errors.append('seed_mismatch')
    elif 'seed' in job and observed.get('seed')!=job['seed']:errors.append('seed_mismatch')
    names={'route.xml':'route_sha256','scenarios.json':'scenario_sha256','scenario.yaml':'parameters_sha256'}
    files=job.get('files',{})
    for basename,key in names.items():
        expected=[value for path,value in files.items() if Path(path).name==basename]
        if len(expected)!=1 or not _hash(expected[0]):errors.append(key+':missing_frozen_plan_identity')
        elif observed.get(key)!=expected[0]:errors.append(key+':plan_identity_mismatch')
    return errors


def native_audit(folder,expected,levels):
    # arm() already invokes the real native auditor through the level-audit
    # dispatcher. Reuse it only if its independent expected hash is explicit.
    if (levels.get('expected_source_manifest_sha256')==expected
            and levels.get('native_joint_control_compliance') in ('verified','failed','unsupported')):
        return levels
    try:
        module=importlib.import_module('audit_native_joint_control')
        return module.audit(folder,expected_source_manifest_sha256=expected,replay_banks=True)
    except (ImportError,OSError,ValueError,KeyError,TypeError,RuntimeError) as error:
        return dict(native_joint_control_compliance='unsupported',source_verified=False,
            expected_source_manifest_sha256=expected,error=str(error))


def report(campaign):
    campaign=Path(campaign);protocol,plan,fixture_hashes=validate(campaign)
    rows=[];issues={};video_rows=[];result_hashes={};uniform_model=None
    for job in plan:
        case=job['case'];folder=campaign/case/'P26/attempt_1';candidate=arm(folder)
        row=dict(case=case,kind=job['kind'],candidate=candidate)
        errors=[]
        if not candidate['terminal']:
            if folder.exists() and any(folder.iterdir()):errors.append('native_trial_started_without_valid_terminal')
            video_rows.append('| {} | 未取得原生终态 | 尚无已核验成片 |'.format(job['kind']))
        else:
            result_hashes[case]=sha(folder/'result.json')
            identity=candidate.get('identity') or {}
            errors.extend(input_identity_issues(job,identity,protocol))
            model={k:identity.get(k) for k in ('agent_config_sha256','loaded_checkpoints')}
            if uniform_model is None:uniform_model=model
            elif model!=uniform_model:errors.append('different_actual_model_or_agent_configuration')
            try:candidate['video_verified']=video_verified(folder,'P26')
            except (OSError,ValueError,KeyError,TypeError,AttributeError) as error:
                candidate['video_verified']=False;candidate['video_error']=str(error)
            if not candidate['video_verified']:errors.append('video_incomplete_or_unverified')
            try:candidate['fixture']=fixture_evidence(folder,'P26',job['kind'])
            except (OSError,ValueError,KeyError,TypeError,AttributeError) as error:
                candidate['fixture']=dict(recorded=False,error=str(error))
            fixture=candidate['fixture'];revision=fixture.get('revision') or {}
            if not isinstance(revision,dict):revision={}
            if not fixture.get('recorded'):errors.append('missing_actual_fixture_evidence')
            elif (revision.get('revision')!=protocol.get('fixture_revision')
                    or revision.get('activation_sha256')!=fixture_hashes['route_activation.py']
                    or revision.get('wrapper_sha256')!=fixture_hashes['native_fixture_entry.py']):
                errors.append('different_frozen_fixture_revision')
            levels=candidate.get('levels') or {}
            audit=native_audit(folder,protocol['runtime_source_manifest_sha256'],levels)
            candidate['native_execution_audit']=audit
            if audit.get('native_joint_control_compliance')!='verified' or audit.get('source_verified') is not True:
                errors.append('native_execution_source_control_or_ownership_audit_not_verified')
            if levels.get('v2_compliance')!='verified':errors.append('level_control_audit_failed')
            reported=bool(candidate['safe']);candidate['reported_safe_complete_interaction']=reported
            candidate['safe']=bool(reported and candidate['collision_count']==0
                and candidate.get('interaction_triggered') and candidate.get('interaction_completed')
                and isinstance(candidate.get('post_completion_seconds'),(int,float))
                and candidate['post_completion_seconds']>=3.-1e-7)
            if candidate['collision_count']:errors.append('collision')
            if not candidate['safe']:errors.append('unsafe_or_incomplete_actual_interaction')
            if candidate['video_verified']:
                video_rows.append('| {} | {} | [播放]({}) |'.format(job['kind'],candidate['status'],resolve_video(folder,'P26')))
            else:video_rows.append('| {} | {} | 录像待完整性核验 |'.format(job['kind'],candidate['status']))
        if errors:issues[case]=errors
        rows.append(row)
    method=method_audit(campaign)
    if method['issues']:issues['common_method']=method['issues']
    measured=[r['candidate'] for r in rows if r['candidate']['terminal']]
    summary=totals(measured,21)
    decision='diagnose_and_revise' if issues else 'collecting'
    if not issues and len(measured)==21:decision='safe_suite_complete_flow_review_pending'
    output=dict(protocol=protocol,decision=decision,planned_types=21,planned_trials=21,measured_trials=len(measured),
        totals=dict(candidate=summary),rows=rows,issues=issues,common_method=method,
        case_result_sha256=result_hashes,fresh_paired_M2_trials=0,historical_baselines_pooled=False,
        flow_review_required=True,
        scope='One frozen current method, candidate-only native21. No fresh M2 pairing or historical success cells are claimed. Failed/pending conditions remain denominator21.')
    (campaign/'录像目录.md').write_text('# 当前统一方法21类原生录像\n\n'
        +'固定21类、仅当前有风险场方法21次；已有原生终态{}次。本批不含新的M2配对结果。\n\n'.format(len(measured))
        +'| 场景 | 原生终态 | 视频 |\n|---|---|---|\n'+'\n'.join(video_rows)+'\n')
    return output


def flow_status(campaign,comparison):
    status={k:comparison[k] for k in ('decision','planned_trials','measured_trials','issues')}
    status['flow_review_verified']=False
    if status['decision']!='safe_suite_complete_flow_review_pending':return status
    path=Path(campaign)/'flow_review.json';review=read(path) if path.is_file() else {}
    hashes=comparison['case_result_sha256'];case_reviews=review.get('case_reviews',{})
    current_hashes=all((Path(campaign)/case/'P26/attempt_1/result.json').is_file()
        and sha(Path(campaign)/case/'P26/attempt_1/result.json')==value for case,value in hashes.items())
    verified=(review.get('decision')=='verified' and review.get('unresolved_cases')==[]
        and current_hashes
        and review.get('case_result_sha256')==hashes
        and review.get('comparison_sha256')==sha(Path(campaign)/'comparison.json')
        and set(case_reviews)==set(hashes) and all(case_reviews[c].get('flow_verified') is True
            and case_reviews[c].get('result_sha256')==h and case_reviews[c].get('unresolved_issues')==[] for c,h in hashes.items()))
    status['flow_review_verified']=bool(verified)
    if verified:status['decision']='full_suite_verified'
    return status


def main():
    parser=argparse.ArgumentParser();parser.add_argument('campaign',type=Path);parser.add_argument('--validate',action='store_true')
    args=parser.parse_args()
    if args.validate:
        validate(args.campaign);print(PROTOCOL,'validated21');return 0
    output=report(args.campaign);path=args.campaign/'comparison.json';draft=path.with_suffix('.tmp')
    draft.write_text(encoded(output));draft.replace(path)
    status=flow_status(args.campaign,output)
    (args.campaign/'pilot_status.json').write_text(encoded(status))
    print(status['decision'],output['measured_trials'],output['totals']['candidate'])
    return int(status['decision']=='diagnose_and_revise')


if __name__=='__main__':raise SystemExit(main())
