"""Keep new shared-fixture pairs separate from all historical protocol totals."""
import hashlib
import json
from pathlib import Path
import sys
from research_comparison import arm, differences, totals, paired_effects
from method_consistency import audit as method_audit
from video_catalog import resolve_video


def read(path):return json.loads(path.read_text())


def video_verified(folder,method):
    p=resolve_video(folder,method);r=folder/'video_receipt.json';q=folder/'video_quality.json'
    if not(p.is_file() and p.stat().st_size and r.is_file() and q.is_file()):return False
    r=read(r);q=read(q)
    # Time-varying occupancy must be rendered by the exact trial implementation.
    # Legacy receipts remain evidence for their original, unchanged field model.
    if (folder/'l2_field/motion_support.py').is_file():
        renderer=r.get('field_renderer') or {}
        source=folder/'l2_field/field.py'
        if not source.is_file() or not renderer.get('source'):return False
        if Path(renderer['source']).resolve()!=source.resolve():return False
        if renderer.get('sha256')!=hashlib.sha256(source.read_bytes()).hexdigest():return False
    return bool(r.get('coverage_verified') and q.get('passed') and r.get('frames',0)>0
        and r.get('presentation_quality')=='HIGH_720P_V1'
        and r.get('frames')==q.get('decoded_frames')
        and not any(r.get(k) or q.get(k) for k in ('error','black_frames','white_frames')))


def fixture_evidence(folder,method,kind):
    receipt=folder/'fixture_revision_identity.json';contract=folder/'scenario_activation_contract.json'
    if not receipt.exists() or not contract.exists():return dict(recorded=False)
    r=read(folder/'result.json');closure=r.get('interaction_closure') or {}
    if not isinstance(closure,dict):closure={}
    travel=r.get('actor_travel_m') or {}
    if not isinstance(travel,dict):travel={}
    motion=max((value for value in travel.values() if type(value) in (int,float)),default=0.)
    return dict(recorded=True,revision=read(receipt),activation_contract=read(contract),
        trigger_seen=bool(closure.get('interactions')) and all(isinstance(x,dict) and x.get('trigger_seen') for x in closure['interactions']),
        interaction_completed=bool(closure.get('all_interactions_completed')),
        actor_count=r.get('scenario_actor_count',0),observed_actor_count=r.get('observed_scenario_actor_count',0),
        maximum_actor_travel_m=motion,static_fixture=kind=='ConstructionSetupCrossing',
        note='Actor truth is used only for evaluation, not planner inputs. Static construction need not move.')


def report(campaign):
    campaign=Path(campaign);plan=read(campaign/'plan.json');protocol=read(campaign/'campaign_protocol.json')
    if protocol['protocol']!='SHARED_ACTIVATION_PAIRED_V1':raise ValueError('Unknown paired protocol')
    rows=[];issues={};video_rows=[]
    for job in plan:
        case=job['case'];row=dict(case=case,kind=job['kind'])
        for name,method in [('M2','M2'),('candidate','P26')]:
            folder=campaign/case/method/'attempt_1';row[name]=arm(folder)
            label='无风险场' if method=='M2' else '有风险场'
            if not row[name]['terminal']:
                status='未取得原生终态' if folder.exists() else '未开始'
                video_rows.append('| {} | {} | {} | 尚无已核验成片 |'.format(job['kind'],label,status))
                continue
            row[name]['video_verified']=video_verified(folder,method)
            row[name]['fixture']=fixture_evidence(folder,method,job['kind'])
            if not row[name]['video_verified']:issues.setdefault(case,[]).append(method+':video_incomplete')
            if not row[name]['fixture']['recorded']:issues.setdefault(case,[]).append(method+':missing_fixture_evidence')
            if row[name]['video_verified']:
                video_rows.append('| {} | {} | {} | [播放]({}) |'.format(job['kind'],'无风险场' if method=='M2' else '有风险场',row[name]['status'],resolve_video(folder,method)))
            else:
                video_rows.append('| {} | {} | {} | 录像待完整性核验 |'.format(job['kind'],label,row[name]['status']))
        row['identity_mismatches']=differences(row['M2'],row['candidate'])
        if row['M2']['terminal'] and row['candidate']['terminal']:
            if row['identity_mismatches']:issues.setdefault(case,[]).extend(row['identity_mismatches'])
            if not row['candidate']['safe']:issues.setdefault(case,[]).append('candidate_unsafe_or_incomplete')
            if row['candidate'].get('levels',{}).get('v2_compliance')!='verified':issues.setdefault(case,[]).append('level_control_audit_failed')
        rows.append(row)
    matched=[r for r in rows if not r['identity_mismatches']]
    count=len(plan);method=method_audit(campaign)
    if method['issues']:issues['common_method']=method['issues']
    summary={name:totals([r[name] for r in rows if r[name]['terminal']],count) for name in ('M2','candidate')}
    measured=sum(summary[a]['terminal'] for a in summary)
    decision='diagnose_and_revise' if issues else 'collecting'
    if not issues and measured==2*count:
        decision='safe_suite_complete_flow_review_pending'
        hashes={r['case']:{m:hashlib.sha256((campaign/r['case']/m/'attempt_1/result.json').read_bytes()).hexdigest() for m in ('M2','P26')} for r in rows}
        # Flow review is deliberately separate; this initial implementation never auto-claims final acceptance.
    else:hashes=None
    output=dict(protocol=protocol,decision=decision,planned_types=count,planned_trials=2*count,
        measured_trials=measured,totals=summary,matched_cases=[r['case'] for r in matched],
        paired_effects=paired_effects(matched,'M2'),issues=issues,common_method=method,
        rows=rows,case_result_sha256=hashes,
        scope='New same-fixture M2 versus complete research method. Not a risk-field-only ablation; no historical results pooled. All42 planned trials remain the denominator.')
    (campaign/'录像目录.md').write_text('# 同协议车路风险场配对录像\n\n'
        +'批次：{}。固定 {} 类、{} 次测试；已取得原生终态 {} 次。\n\n'.format(campaign.name,count,2*count,measured)
        +'本表列出全部计划位置；只有完成完整性核验的录像才提供播放链接。未终态不代表成功，也不表示进程一定仍在运行。\n\n'
        +'| 场景 | 方法 | 原生终态 | 视频 |\n|---|---|---|---|\n'+'\n'.join(video_rows)+'\n')
    return output


if __name__=='__main__':
    campaign=Path(sys.argv[1]);out=report(campaign)
    p=campaign/'comparison.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
    (campaign/'pilot_status.json').write_text(json.dumps({k:out[k] for k in ('decision','measured_trials','planned_trials','issues')},ensure_ascii=False,indent=2)+'\n')
    print(out['decision'],out['measured_trials'],out['totals'])
    sys.exit(int(out['decision']=='diagnose_and_revise'))
