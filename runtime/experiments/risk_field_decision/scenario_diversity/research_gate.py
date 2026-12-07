"""Check the native pilot before extending a research candidate to further routes."""
import json
from datetime import datetime
import hashlib
import os
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text())


def verified_video(trial):
    if (trial/'l2_field/motion_support.py').is_file():
        from shared_pair_gate import video_verified
        return video_verified(trial,'P26')
    from video_catalog import resolve_video
    video = resolve_video(trial,'P26')
    receipt = trial/'video_receipt.json'
    if not (video.is_file() and video.stat().st_size > 0 and receipt.is_file()):
        return False
    status = read(receipt)
    return bool(status.get('coverage_verified') and status.get('frames',0) > 0
                and status.get('presentation_quality') == 'HIGH_720P_V1'
                and not any(status.get(k) for k in ('error','black_frames','white_frames')))


def check(campaign):
    config = read(campaign/'pilot_gate.json')
    compared = {row['case']: row for row in read(campaign/'comparison.json')['rows']}
    failures, pending, successes = {}, [], []
    for case in config['pilot_cases']:
        folder = campaign/case/'P26/attempt_1'
        if not (folder/'result.json').exists():
            pending.append(case)
            continue
        result = read(folder/'result.json')
        issues = []
        if not result.get('native_records'):
            issues.append('missing_native_terminal')
        else:
            row = compared[case]
            issues.extend(row['identity_mismatches'] + row['M2_P26_identity_mismatches'])
            if result['collision_count']:
                issues.append('collision')
            if result['safe_complete_interaction']:
                successes.append(case)
            elif config.get('stop_on_failed_interaction'):
                issues.append('unsafe_or_incomplete_interaction')
            elif case in config['protected_successes']:
                issues.append('lost_safe_complete_interaction')
            if row['candidate'].get('levels',{}).get('v2_compliance') != 'verified':
                issues.append('control_trace_or_handoff_invalid')
            if not verified_video(folder):
                issues.append('video_not_verified')
        if issues:
            failures[case] = issues
    if not pending and not (set(successes) - set(config['protected_successes'])):
        failures['pilot_cohort'] = ['no_new_safe_complete_interaction']
    decision = 'collecting' if pending else ('diagnose_and_revise' if failures else 'continue_all_types')
    if failures and config.get('stop_on_failed_interaction'):
        decision='diagnose_and_revise'
    if pending and pending[0] in config.get('fixture_revision_required',[]):
        decision='fixture_revision_required'
    out = dict(decision=decision, safe_completed=successes, pending=pending, issues=failures)
    if not pending and not failures and all((campaign/c/'P26/attempt_1/result.json').exists() for c in compared):
        cohort = read(campaign/'comparison.json')
        totals = cohort['matched_totals']
        planned = config['original_denominator']
        evidence_ok = (len(cohort['matched_cases']) == len(compared) == planned and
                       cohort['candidate_v2_compliance_counts'] == {'verified':planned} and
                       all(verified_video(campaign/c/'P26/attempt_1') for c in compared))
        out['complete_suite'] = dict(
            planned=planned, matched=len(cohort['matched_cases']), evidence_verified=evidence_ok,
            zero_collisions=totals['candidate']['collisions']==0,
            original_safe_losses=cohort['paired_safe_losses'],
            safe_complete_change_vs_P26=totals['candidate']['safe']-totals['P26']['safe'],
            safe_complete_change_vs_M2=totals['candidate']['safe']-totals['M2']['safe'])
        safe_target=config.get('required_safe_complete')
        full_safe=(totals['candidate']['safe']>=safe_target if safe_target is not None
                   else totals['candidate']['safe']>totals['M2']['safe'])
        out['required_safe_complete']=safe_target
        out['decision'] = ('full_suite_verified' if evidence_ok and totals['candidate']['collisions']==0
                           and not cohort['paired_safe_losses'] and full_safe
                           else 'diagnose_and_revise')
        if out['decision']=='full_suite_verified' and config.get('require_flow_review'):
            review_path=campaign/'flow_review.json'
            review=read(review_path) if review_path.is_file() else {}
            hashes={c:hashlib.sha256((campaign/c/'P26/attempt_1/result.json').read_bytes()).hexdigest()
                    for c in compared}
            reviewed=(review.get('decision')=='verified' and review.get('case_result_sha256')==hashes
                      and review.get('comparison_sha256')==hashlib.sha256((campaign/'comparison.json').read_bytes()).hexdigest()
                      and review.get('unresolved_cases')==[])
            out['flow_review_verified']=reviewed
            if not reviewed:out['decision']='safe_suite_complete_flow_review_pending'
    # This external acceptance contract does not mutate the frozen policy or results.
    if (campaign.parent/'method_contract.json').is_file() and (campaign/'candidate_manifest.json').is_file():
        from method_consistency import audit
        method=audit(campaign)
        (campaign/'method_consistency.json').write_text(json.dumps(method,ensure_ascii=False,indent=2)+'\n')
        out['common_method']=method
        if method['issues']:
            out['issues']['common_method']=['different_or_missing_frozen_method_evidence']
            out['decision']='diagnose_and_revise'
    return out


def campaign_order(plan):
    # Editing a plan/report must never turn an older algorithm into the newest.
    manifest = plan.parent/'candidate_manifest.json'
    if manifest.is_file():
        frozen = read(manifest).get('frozen_at')
        if frozen:
            return (datetime.fromisoformat(frozen.replace('Z','+00:00')).timestamp(), plan.parent.name)
    # Legacy campaigns have no freeze manifest; use their original native result.
    terminals = list(plan.parent.glob('*/P26/attempt_1/result.json'))
    return (min((p.stat().st_mtime for p in terminals), default=0.), plan.parent.name)


def index_videos(research):
    from video_catalog import enabled, synchronize, DIRECTORY
    if enabled():
        synchronize()
        (research/'录像目录.md').write_text('录像已集中到 [{}]({})。\n'.format(DIRECTORY.name,DIRECTORY))
        return
    rows = ['# 风险场修复研究录像', '',
            '每类场景展示最新已完成并核验的同步录像，画面包含实际终态。不同场景可能来自不同研究批次，本表不是同一版本的全量测试结果。', '',
            '| 方案 | 场景 | 原生终态 | 安全完整通行 | 同步录像 |', '|---|---|---|---|---|']
    available = {}
    for plan in sorted(research.glob('*/plan.json'),key=campaign_order):
        for job in read(plan):
            trial = plan.parent/job['case']/'P26/attempt_1'
            result = trial/'result.json'
            if not result.is_file() or not verified_video(trial):
                continue
            available.setdefault(job['case'],[]).append((plan,job,trial,read(result)))
    removed = read(research/'replaced_videos.json') if (research/'replaced_videos.json').is_file() else []
    for case,versions in sorted(available.items()):
        plan,job,trial,native = versions[-1]
        video = trial/'P26_CARLA和BEV.mp4'
        for _,_,old_trial,_ in versions[:-1]:
            old_video = old_trial/'P26_CARLA和BEV.mp4'
            if old_video.is_file():
                digest=hashlib.sha256(old_video.read_bytes()).hexdigest()
                removed.append(dict(removed=str(old_video),sha256=digest,
                                    size_bytes=old_video.stat().st_size,replacement=str(video)))
                receipt = old_trial/'video_replaced.json'
                receipt.write_text(json.dumps(removed[-1],indent=2)+'\n')
                old_video.unlink()
        rows.append('| {} | {} | {} | {} | [播放]({}) |'.format(
            plan.parent.name,job['kind'],native.get('native_status'),
            '是' if native.get('safe_complete_interaction') else '否',video.resolve()))
    if removed:
        target=research/'replaced_videos.json'
        draft=target.with_suffix('.{}.tmp'.format(os.getpid()))
        draft.write_text(json.dumps(removed,indent=2)+'\n')
        draft.replace(target)
    target = research/'录像目录.md'
    draft = target.with_suffix('.{}.tmp'.format(os.getpid()))
    draft.write_text('\n'.join(rows)+'\n')
    draft.replace(target)


if __name__ == '__main__':
    if sys.argv[1]=='--videos':
        index_videos(Path(sys.argv[2]).resolve())
        sys.exit(0)
    campaign = Path(sys.argv[1]).resolve()
    report = check(campaign)
    path = campaign/'pilot_status.json'
    draft = path.with_suffix('.{}.tmp'.format(os.getpid()))
    draft.write_text(json.dumps(report,indent=2)+'\n')
    draft.replace(path)
    print(report['decision'])
    sys.exit(int(report['decision'] in ('diagnose_and_revise','fixture_revision_required')))
