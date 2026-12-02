"""Read-only supplemental analysis; frozen primary endpoints remain unchanged.

Event conflict release is a geometric proxy, NOT a validated legal-path t_clear.
Never label the resulting stopping metric 'needless stopping'.
"""
import argparse,statistics
from pathlib import Path
from artifact_io import read,rows,write,sha,verify
HERE=Path(__file__).resolve().parent

def stable_motion(active,start):
    since=None
    for i in range(start,len(active)):
        r=active[i]
        gap=i>start and r['t']-active[i-1]['t']>.075
        moving=r['ego']['speed']>.5 and (i==start or r['ego_s']>=active[i-1]['ego_s']-.02)
        if not moving or gap:since=None
        if moving and since is None:since=i
        if since is not None and r['t']-active[since]['t']>=.5-1e-5:
            if r['ego_s']-active[since]['ego_s']>.1:return since
            since=None
    return None

def evaluate(scene,road,endpoint,completion,family):
    active=[r for r in scene if not r.get('staging')]
    result=dict(version='POST_CONFLICT_EFFICIENCY_PROXY_V1',family=family,
        primary_safe_event_completed=completion['safe_event_completed'],collision=endpoint['collision'],blocked=endpoint['blocked'],route_completed=endpoint['route_completed'],
        total_stopped_s=completion['total_stopped_s'],event_duration_s=completion['event_duration_s'],
        strict_legal_t_clear_established=False,needless_stopping_s=None,release_to_progress_s=None,
        recovery_eligible=False,right_censored=None,post_conflict_stopped_s=None,observation_window_s=None,
        interpretation='Supplemental conflict-release proxy, not the strict legal-path recovery endpoint, not automatic efficiency superiority')
    if not active:return dict(result,proxy_status='MISSING_SCENE')
    ct=completion.get('clearance_time');result['conflict_release_time']=ct
    if family=='CUT':return dict(result,proxy_status='CUT_FOLLOWING_TASK_SEPARATE',note='Merge-to-follow is not disappearance of a blocking obstacle; no cross-family static-clear recovery pooling')
    if ct is None:return dict(result,proxy_status='NO_CONFIRMED_CONFLICT_RELEASE')
    ci=next((i for i,r in enumerate(active) if abs(r['t']-ct)<1e-5),None)
    if ci is None:return dict(result,proxy_status='RELEASE_FRAME_MISSING')
    after=active[ci:];road_by={r['frame']:r for r in road}
    if any(b['t']-a['t']>.075 or b['frame']-a['frame']!=1 for a,b in zip(after,after[1:])):return dict(result,proxy_status='TIME_OR_FRAME_GAP')
    if after[-1]['t']-ct<.5-1e-5:return dict(result,proxy_status='RELEASE_CONFIRMATION_INCOMPLETE')
    if any(r['frame'] not in road_by for r in after):return dict(result,proxy_status='ROAD_EVIDENCE_MISSING')
    if any(not road_by[r['frame']]['all_sampled_points_driving'] for r in after):return dict(result,proxy_status='DRIVING_FOOTPRINT_ANOMALY')
    if endpoint['collision'] is not False or any(r.get('sampled_obb_overlap') for r in active):return dict(result,proxy_status='CONTACT_OUTCOME_NOT_RECOVERY_SUCCESS')
    result['post_conflict_stopped_s']=sum(b['t']-a['t'] for a,b in zip(after,after[1:]) if a['ego']['speed']<.1)
    result['observation_window_s']=after[-1]['t']-ct
    # Count genuine stop-to-motion opportunities separately from continuous travel.
    prior=[r for r in active[:ci+1] if ct-r['t']<=.5+1e-5]
    sustained_stop=(len(prior)>1 and prior[-1]['t']-prior[0]['t']>=.5-1e-5 and all(r['ego']['speed']<.1 for r in prior)
        and all(b['t']-a['t']<=.075 for a,b in zip(prior,prior[1:])))
    if not sustained_stop:return dict(result,proxy_status='NO_STABLE_STOP_AT_RELEASE',note='No forced zero recovery latency for continuous travel')
    ri=stable_motion(active,ci);result['recovery_eligible']=True;result['right_censored']=ri is None
    if ri is not None:result['release_to_progress_s']=active[ri]['t']-ct
    return dict(result,proxy_status='PROXY_PROGRESS_OBSERVED' if ri is not None else 'PROXY_PROGRESS_RIGHT_CENSORED')

def aggregate(records):
    table=[]
    for family in ['ALL','GHO','ULT','IVI','CUT','RTV']:
        for condition in ['ALL','C0','C1']:
            for method in ['M0','M1','M2','O_CV','M2_NO_REC_CAND_V5']:
                selected=[r for r in records if (family=='ALL' or r['job']['family']==family) and (condition=='ALL' or r['job']['condition']==condition) and r['method']==method]
                if not selected:continue
                values=[r['metrics'] for r in selected];eligible=[r for r in values if r['recovery_eligible']];observed=[r['release_to_progress_s'] for r in eligible if not r['right_censored']]
                post=[r['post_conflict_stopped_s'] for r in values if r['post_conflict_stopped_s'] is not None]
                duration=[r['event_duration_s'] for r in values if r['event_duration_s'] is not None];success=[r['event_duration_s'] for r in values if r['primary_safe_event_completed']]
                table.append(dict(family=family,condition=condition,method=method,valid=len(values),collision=sum(r['collision'] is True for r in values),safe_completed=sum(r['primary_safe_event_completed'] for r in values),
                    mean_total_stopped_s=statistics.mean(r['total_stopped_s'] for r in values),mean_event_duration_all_valid_s=statistics.mean(duration) if duration else None,
                    mean_event_duration_success_conditional_s=statistics.mean(success) if success else None,success_conditional_denominator=len(success),
                    proxy_release_stop_eligible=len(eligible),proxy_nonresumed_right_censored=sum(r['right_censored'] for r in eligible),
                    proxy_nonresumed_fraction=sum(r['right_censored'] for r in eligible)/len(eligible) if eligible else None,
                    median_proxy_delay_observed_only_s=statistics.median(observed) if observed else None,proxy_observed_denominator=len(observed),
                    proxy_post_conflict_stopping_coverage=len(post),mean_proxy_post_conflict_stopped_s=statistics.mean(post) if post else None,
                    caution='Observed-only latency is descriptive with censored count, not a method ranking. Different eligible denominators. Total stopping includes failures; post-conflict stopping is not validated needless stopping.'))
    return table

def analyse(mainrun,origin,recrun,out):
    mainrun=Path(mainrun).resolve();origin=Path(origin).resolve();recrun=Path(recrun).resolve();out=Path(out).resolve()
    verify(HERE,read(HERE/'MANIFEST.sha256.json'));binding=read(HERE/'PARENT_BINDING.json')
    for root,key in [(mainrun,'main_pins'),(origin,'origin_pins'),(recrun,'rec_ablation_pins')]:verify(root,binding[key])
    main=read(mainrun/'state.json');rec=read(recrun/'state.json');old=read(origin/'formal_main/state.json')
    if len(main['records'])!=399 or len(main['unresolved'])!=1 or len(rec['records'])!=100 or rec['unresolved']:raise ValueError('Sealed main/ablation accounting differs')
    manifests={str(root):read(root/'EVIDENCE.sha256.json') for root in [mainrun,origin,recrun]}
    out.mkdir(parents=True,exist_ok=False);records=[];used={}
    for state,variant in [(main,None),(rec,'M2_NO_REC_CAND_V5')]:
        for key,v in state['records'].items():
            root=(origin if key in old['records'] else mainrun) if variant is None else recrun
            folder=root/'formal_main'/key if root==origin else root/key
            label=v['job']['method']+'_'+v['job']['condition'];names=['formal_endpoint.json','prescribed_completion.json',label+'_scene.jsonl',label+'_road_occupancy.jsonl']
            for n in names:
                p=folder/n;relative=p.relative_to(root).as_posix();h=manifests[str(root)].get(relative)
                if h is None or sha(p)!=h:raise ValueError('Changed/missing offline input: '+str(p))
                used[str(p)]=h
            if read(folder/'formal_endpoint.json')!=v['endpoint'] or read(folder/'prescribed_completion.json')!=v['completion']:raise ValueError('Sealed endpoint value differs')
            value=evaluate(rows(folder/(label+'_scene.jsonl')),rows(folder/(label+'_road_occupancy.jsonl')),v['endpoint'],v['completion'],v['job']['family'])
            records.append(dict(job=v['job'],method=variant or v['job']['method'],metrics=value))
    table=aggregate(records);write(out/'EFFICIENCY_RECORDS.json',records);write(out/'EFFICIENCY_TABLES.json',table)
    write(out/'INPUT_SHA256.json',used);write(out/'PRESERVED_UNRESOLVED_MAIN.json',main['unresolved'])
    scope=dict(records=499,main_valid=399,main_unresolved_preserved=1,ablation_valid=100,carla_runs=0,gpu_runs=0,
        official_endpoints_modified=False,analysis_time='Post-main and post-ablation supplemental analysis; not preregistered before outcomes',
        proxy_definition='Frozen event-completion conflict release, stable stop<0.1m/s for0.5s at release, then speed>0.5m/s for0.5s and positive progress>0.1m. Continuous20Hz and Driving footprints required. CUT following excluded.',
        limitations='Frozen conflict release is not certified legal-path availability. No strict legal t_clear or needless-stopping claim. Report all failures, contact exclusions, unknown coverage and censoring; no success-only efficiency superiority inference.')
    write(out/'SCOPE.json',scope)
    lines=['# 已有日志效率补算','', '主399有效、1未决和消融100有效保留；本次CARLA/GPU运行0。', '', '| 方法 | 有效 | 安全完成 | 平均总停车秒 | 平均事件时长秒 |', '|---|---:|---:|---:|---:|']
    for r in table:
        if r['family']=='ALL' and r['condition']=='ALL':lines.append('| %s | %d | %d | %.3f | %.3f |'%(r['method'],r['valid'],r['safe_completed'],r['mean_total_stopped_s'],r['mean_event_duration_all_valid_s']))
    lines+=['','效率表不自动证明M2优于M1。事件时长受失败/提前终止影响，必须结合完成率；总停车不等于无谓停车。',
        '补充恢复代理以原冻结评价器的冲突释放时刻为起点，并要求释放时已稳定停车、此后持续正向运动；未恢复右删失、持续行驶不填恢复零。CUT汇入跟驰另列。',
        '逐格代理、未恢复率和覆盖见JSON。它不是严格的合法路径t_clear，无谓停车仍标unknown；不能把这些补充指标写成已完成全部v2恢复效率验证。']
    (out/'EFFICIENCY_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('Offline efficiency analysis:499 valid records; main unresolved1 retained; no CARLA/GPU. '+str(out),flush=True)
    return scope

def main():
    p=argparse.ArgumentParser();p.add_argument('--main-run',required=True);p.add_argument('--origin-run',required=True);p.add_argument('--rec-run',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    analyse(a.main_run,a.origin_run,a.rec_run,a.out)
if __name__=='__main__':main()
