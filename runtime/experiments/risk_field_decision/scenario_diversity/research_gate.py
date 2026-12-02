"""Check the native pilot before extending a research candidate to further routes."""
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text())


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
            elif case in config['protected_successes']:
                issues.append('lost_safe_complete_interaction')
            if row['candidate'].get('levels',{}).get('v2_compliance') != 'verified':
                issues.append('control_trace_or_handoff_invalid')
            video = folder/'P26_CARLA和BEV.mp4'
            receipt = read(folder/'video_receipt.json') if (folder/'video_receipt.json').is_file() else {}
            if not (video.is_file() and video.stat().st_size and receipt.get('coverage_verified')
                    and receipt.get('presentation_quality') == 'HIGH_720P_V1'
                    and receipt.get('frames',0) > 0 and not any(receipt.get(k) for k in ('error','black_frames','white_frames'))):
                issues.append('video_not_verified')
        if issues:
            failures[case] = issues
    if not pending and not (set(successes) - set(config['protected_successes'])):
        failures['pilot_cohort'] = ['no_new_safe_complete_interaction']
    decision = 'collecting' if pending else ('diagnose_and_revise' if failures else 'continue_all_types')
    return dict(decision=decision, safe_completed=successes, pending=pending, issues=failures)


def index_videos(research):
    rows = ['# 风险场修复研究录像', '',
            '每一行对应一次实际原生测试。录像覆盖从开始到原生终态，同帧叠加 CARLA 与 BEV。', '',
            '| 方案 | 场景 | 原生终态 | 安全完整通行 | 同步录像 |', '|---|---|---|---|---|']
    for plan in sorted(research.glob('*/plan.json')):
        for job in read(plan):
            trial = plan.parent/job['case']/'P26/attempt_1'
            result = trial/'result.json'
            if not result.is_file():
                continue
            native = read(result)
            video = trial/'P26_CARLA和BEV.mp4'
            receipt = trial/'video_receipt.json'
            info = read(receipt) if receipt.is_file() else {}
            published = video.is_file() and video.stat().st_size and info.get('frames',0)>0 and info.get('coverage_verified') and info.get('presentation_quality')=='HIGH_720P_V1' and not any(info.get(k) for k in ('black_frames','white_frames','error'))
            label = '[播放]({})'.format(video.resolve()) if published else '等待完整性核验'
            rows.append('| {} | {} | {} | {} | {} |'.format(plan.parent.name,job['kind'],native.get('native_status'), '是' if native.get('safe_complete_interaction') else '否',label))
    target = research/'录像目录.md'
    draft = target.with_suffix('.tmp')
    draft.write_text('\n'.join(rows)+'\n')
    draft.replace(target)


if __name__ == '__main__':
    if sys.argv[1]=='--videos':
        index_videos(Path(sys.argv[2]).resolve())
        sys.exit(0)
    campaign = Path(sys.argv[1]).resolve()
    report = check(campaign)
    path = campaign/'pilot_status.json'
    draft = path.with_suffix('.tmp')
    draft.write_text(json.dumps(report,indent=2)+'\n')
    draft.replace(path)
    print(report['decision'])
    sys.exit(int(report['decision']=='diagnose_and_revise'))
