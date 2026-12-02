"""Offline only: never imports CARLA, torch, model or controller code."""
import argparse,collections,json,re,statistics,tarfile,time
from pathlib import Path
from artifact_io import read,write,sha,verify,rows
from efficiency_proxy import evaluate as efficiency,aggregate as efficiency_table
from metric_extras import release_proxy,event_observation,legal_metrics
from decision_timing import summarize as timing_summary
HERE=Path(__file__).resolve().parent
FAMILIES=['GHO','ULT','IVI','CUT','RTV']

def validate_delay_state(summary,state,references):
    if summary.get('planned')!=200 or summary.get('attempted')!=200 or summary.get('valid_completed')!=200 or summary.get('pending')!=0 or summary.get('error') is not None or state['unresolved'] or len(state['records'])!=200 or len(state['attempts'])!=200 or not all(t['sealed'] and t['returncode']==0 for t in state['attempts']):raise ValueError('Delay run must be complete and sealed; this tool never reads a running experiment')
    attempted=[a['key'] for a in state['attempts']]
    if len(set(attempted))!=200 or set(attempted)!=set(state['records']):raise ValueError('Delay attempt coverage differs')
    expected={(r['job']['candidate_id'],r['job']['method'],c) for r in references.values() for c in ['D200','D600']}
    actual={(r['job']['candidate_id'],r['job']['method'],r['job']['condition']) for r in state['records'].values()}
    if actual!=expected:raise ValueError('Delay physical-instance/method/condition matrix differs')
    for r in state['records'].values():
        j=r['job'];ref=references[j['candidate_id']+'_'+j['method']+'_C0']['job']
        if any(j[k]!=ref[k] for k in ['candidate_id','family','method','case_file','case_sha256','risk_label','held_out_layout']):raise ValueError('Frozen delay case/stratum differs')
        if j['configured_delay_s']!={'D200':.2,'D600':.6}[j['condition']]:raise ValueError('Only200/600ms supported')

def aggregate(records):
    table=[]
    for cohort in sorted({r['cohort'] for r in records}):
        for family in ['ALL']+FAMILIES:
            for method in sorted({r['method'] for r in records if r['cohort']==cohort}):
                values=[r for r in records if r['cohort']==cohort and r['method']==method and (family=='ALL' or r['job']['family']==family)]
                if not values:continue
                for condition in ['ALL']+sorted({r['job']['condition'] for r in values}):
                    v=[r for r in values if condition=='ALL' or r['job']['condition']==condition];n=len(v);vru=[r for r in v if r['job']['family'] in ['GHO','RTV']]
                    table.append(dict(cohort=cohort,family=family,condition=condition,method=method,valid=n,collision=sum(r['endpoint']['collision'] for r in v),
                        original_safe_event_completed=sum(r['completion']['safe_event_completed'] for r in v),
                        native_infraction_screened_completed=sum(r['native_infraction_screened_completed'] for r in v),
                        original_completion_with_native_infractions=sum(r['completion']['safe_event_completed'] and bool(r['other_native_infractions']) for r in v),
                        blocked=sum(r['endpoint']['blocked'] for r in v),timeout=sum(r['endpoint']['timed_out'] for r in v),
                        vru_eligible=len(vru),vru_collision=sum(r['vru_collision'] for r in vru),
                        mean_total_stopped_s=statistics.mean(r['completion']['total_stopped_s'] for r in v),
                        mean_event_duration_s=statistics.mean(r['completion']['event_duration_s'] for r in v),
                        native_DS_mean=statistics.mean(r['native_scores']['score_composed'] for r in v),native_RC_mean=statistics.mean(r['native_scores']['score_route'] for r in v),native_IS_mean=statistics.mean(r['native_scores']['score_penalty'] for r in v),
                        cv_proxy_release_events=sum(r['release_proxy']['release_events'] for r in v),cv_proxy_overlap_events=sum(r['release_proxy']['proxy_overlap_events'] for r in v),
                        strict_needless_stopping_known_runs=sum(r['legal_metrics']['needless_stopping_s'] is not None for r in v)))
    return table

def review(a):
    verify(HERE,read(HERE/'MANIFEST.sha256.json'));binding=read(HERE/'PARENT_BINDING.json')
    main=Path(a.main_run).resolve();origin=Path(a.origin_run).resolve();rec=Path(a.rec_run).resolve();out=Path(a.out).resolve()
    for root,key in [(main,'main_pins'),(origin,'origin_pins'),(rec,'rec_ablation_pins')]:verify(root,binding[key])
    old=read(origin/'formal_main/state.json');mainstate=read(main/'state.json');recstate=read(rec/'state.json')
    if len(mainstate['records'])!=399 or len(mainstate['unresolved'])!=1 or len(recstate['records'])!=100 or recstate['unresolved']:raise ValueError('Sealed accounting differs')
    sources=[('MAIN',main,mainstate),('REC_ABLATION',rec,recstate)]
    if a.delay_run:
        delay=Path(a.delay_run).resolve();summary=read(delay/'summary.json');state=read(delay/'state.json')
        references={k:v for k,v in mainstate['records'].items() if v['job']['method'] in ['M1','M2']}
        validate_delay_state(summary,state,references)
        if read(delay/'MAIN_M1_M2_REFERENCES.json')!=references:raise ValueError('Delay main references differ')
        runtime=delay/'delay_runtime';runtime_manifest=read(runtime/'MANIFEST.sha256.json');verify(runtime,runtime_manifest)
        expected_runtime=read(HERE/'DELAY_IMPORT_BINDING.json')
        if state['lock'].get('helper')!=expected_runtime['helper_manifest_sha256']:raise ValueError('Different delay helper requires an explicit audit')
        verify(runtime,expected_runtime['runtime_files'])
        if sha(runtime/'MANIFEST.sha256.json')!=state['runtime_manifest_sha256']:raise ValueError('Delay runtime seal differs')
        source=origin/'freeze/runtime';changed=[n for n,h in read(source/'MANIFEST.sha256.json').items() if sha(runtime/n)!=h]
        if changed!=['prepare_methods.py']:raise ValueError('Delay controller/scene/evaluator differs from frozen origin')
        sources.append(('DELAY_EXT',delay,state))
    labels=read(a.legal_labels) if a.legal_labels else dict(version='TR_LEGAL_INTERVAL_WITNESS_V1',records={})
    if labels.get('version')!='TR_LEGAL_INTERVAL_WITNESS_V1':raise ValueError('Unknown independent-label format')
    roots={root for _,root,_ in sources}|{origin};manifests={root:read(root/'EVIDENCE.sha256.json') for root in roots};used={};records=[]
    def checked(root,path,kind='json',optional=False):
        relative=path.relative_to(root).as_posix();h=manifests[root].get(relative)
        if optional and h is None and not path.exists():return []
        if h is None or not path.is_file() or sha(path)!=h:raise ValueError('Missing/changed metric evidence: '+str(path))
        used[root.name+'/'+relative]=h
        return rows(path) if kind=='rows' else read(path)
    # Audit everything before assigning a successful review status.
    out.mkdir(parents=True,exist_ok=False)
    try:
        for cohort,root,state in sources:
            for key,value in state['records'].items():
                src=origin if cohort=='MAIN' and key in old['records'] else root;folder=src/'formal_main'/key if src==origin else src/key
                job=value['job'];method='M2_NO_REC_CAND_V5' if cohort=='REC_ABLATION' else job['method'];prefix=job['method']+'_'+job['condition']
                case=checked(src,folder/'site.json');ep=checked(src,folder/'formal_endpoint.json');cp=checked(src,folder/'prescribed_completion.json')
                if ep!=value['endpoint'] or cp!=value['completion'] or ep['errors'] or not ep['endpoint_complete']:raise ValueError('Sealed endpoint identity/validity differs')
                if sha(folder/'site.json')!=job['case_sha256']:raise ValueError('Case identity differs')
                scene=checked(src,folder/(prefix+'_scene.jsonl'),'rows');road=checked(src,folder/(prefix+'_road_occupancy.jsonl'),'rows')
                official=[]
                for p in sorted(folder.glob('evaluator_diagnostic_*.json')):official.extend(checked(src,p).get('_checkpoint',{}).get('records',[]))
                if len(official)!=1:raise ValueError('Expected one sealed native route record')
                hits=[];other={}
                for category,messages in official[0]['infractions'].items():
                    if category.startswith('collisions_'):
                        for message in messages:
                            m=re.search(r'type=([^\s]+) and id=(\d+)',message)
                            if not m:raise ValueError('Unparsed native collision: '+message)
                            typ=m[1];hits.append(dict(native_category=category,type_id=typ,actor_id=int(m[2]),vru=typ.startswith('walker.') or job['family']=='RTV' and typ==case['target_blueprint']))
                    elif messages:other[category]=len(messages)
                if ep['collision'] and not hits:raise ValueError('Collision endpoint without classified native evidence')
                timing=checked(src,folder/(prefix+'_timing.jsonl'),'rows');perception=checked(src,folder/(prefix+'_perception.jsonl'),'rows',True);controls=checked(src,folder/(prefix+'_applied_control.jsonl'),'rows')
                delivered=[r for r in timing if r.get('state')=='DELIVERED'];aoi=[s['aoi_s'] for r in delivered for s in r.get('sensors',[])]
                expected=job.get('configured_delay_s',0. if job['condition']=='C0' else .4)
                if not delivered or not aoi or any(abs(r['configured_delay']-expected)>1e-7 or r['queue_age']<expected-1e-5 for r in delivered):raise ValueError('Input timing evidence invalid')
                hashes=dict(scene_sha256=sha(folder/(prefix+'_scene.jsonl')),road_sha256=sha(folder/(prefix+'_road_occupancy.jsonl')),case_sha256=job['case_sha256'])
                lr=legal_metrics(scene,road,labels['records'].get(key),hashes)
                dt=checked(src,folder/(prefix+'_decision_timing.jsonl'),'rows',True)
                records.append(dict(job=job,cohort=cohort,method=method,endpoint=ep,completion=cp,native_scores=official[0]['scores'],native_collisions=hits,
                    vru_collision=any(h['vru'] for h in hits),other_native_infractions=other,native_infraction_screened_completed=cp['safe_event_completed'] and not other,
                    efficiency_proxy=efficiency(scene,road,ep,cp,job['family']),release_proxy=release_proxy(scene),legal_metrics=lr,
                    observation_proxy=event_observation(scene,perception,timing,controls),decision_timing=timing_summary(dt),
                    input_timing=dict(configured_delay_s=expected,delivered=len(delivered),min_queue_age_s=min(r['queue_age'] for r in delivered),max_queue_age_s=max(r['queue_age'] for r in delivered),
                        min_source_aoi_s=min(aoi),max_source_aoi_s=max(aoi),scope='Application queue and synchronous-frame-derived source time, not measured network latency')))
                if len(records)%100==0:print('Offline metrics audited '+str(len(records)),flush=True)
        table=aggregate(records)
        if set(labels['records'])-{r['job']['job_id'] for r in records}:raise ValueError('Independent labels contain unknown/unreviewed jobs')
        from paired_analysis import analyse as paired
        write(out/'SUPPLEMENTAL_PAIRED_SENSITIVITY.json',paired(records))
        write(out/'METRIC_RECORDS.json',records);write(out/'METHOD_FAMILY_CONDITION_TABLES.json',table)
        proxy=[]
        for cohort in sorted({r['cohort'] for r in records}):
            group=[dict(job=r['job'],method=r['method'],metrics=r['efficiency_proxy']) for r in records if r['cohort']==cohort]
            # Existing helper aggregates C0/C1; extended-delay proxy records remain in full per-run output.
            if cohort!='DELAY_EXT':proxy.append(dict(cohort=cohort,table=efficiency_table(group)))
        write(out/'EFFICIENCY_PROXY_TABLES.json',proxy);write(out/'INPUT_SHA256.json',used);write(out/'PRESERVED_UNRESOLVED_MAIN.json',mainstate['unresolved'])
        write(out/'RECOVERY90_SEPARATE.json',read(HERE/'RECOVERY90_SEPARATE.json'))
        write(out/'METRIC_COVERAGE.json',dict(collision='AVAILABLE_NATIVE_CLASSIFIED',completion='ORIGINAL_ENDPOINT_AND_SUPPLEMENTAL_NATIVE_INFRACTION_SCREEN_BOTH_RETAINED',
            needless_stopping='CONDITIONAL_LEGAL_WITNESS' if labels['records'] else 'NO_INDEPENDENT_LEGAL_INTERVAL_LABELS',dangerous_release='TARGET_CV1S_PROXY_AVAILABLE; STRICT_LABELS_REQUIRED',
            hazard_recall_at_fixed_false_alarm='NO_FIXED_OPERATING_POINT_OR_EVENT_NEGATIVE_LABELS',decision_p95='NOT_RECORDED_IN_EXISTING_RUNS; FUTURE_OBSERVER_PREPARED',
            external_uncertainty_planner='NOT_RUN',future_model_integration='OFFLINE_SHADOW_CONTRACT_ONLY; NO_MODEL_INSTALLED'))
        lines=['# TrustRisk补充评价','', '本轮只读已有日志；不连接CARLA、不加载模型、不修改正在运行的200/600ms实验。',
            '主400原399有效+1未决保持；消融100单列，恢复90按原演员版本单列；本表不是覆盖原冻结终点。','',
            '| 批次 | 方法 | 有效 | 碰撞 | 原安全事件完成 | 原生违章筛查后完成 | 阻塞 | 平均总停车秒 |', '|---|---|---:|---:|---:|---:|---:|---:|']
        for r in table:
            if r['family']=='ALL' and r['condition']=='ALL':lines.append('| %s | %s | %d | %d | %d | %d | %d | %.3f |'%(r['cohort'],r['method'],r['valid'],r['collision'],r['original_safe_event_completed'],r['native_infraction_screened_completed'],r['blocked'],r['mean_total_stopped_s']))
        lines+=['','补充合规筛查否决原生非碰撞违章；原指标和分数未修改，原生判据适用ODD需要说明。VRU分母限GHO/RTV并保留M0未决。',
            '无谓停车和严格危险放行须独立合法路径时间标签；未提供标签时保持unknown，CV1s/冲突释放只标代理，不填0。',
            '风险识别输出同帧目标空间关联和触发相对任意预警代理，不冒充固定误报预算召回。既有日志没有统一决策段P95；计时观察器已准备但未安装。',
            '未来预测契约保留6模态、物理时间和有效mask，不外推缺失尾部，不将模式概率变为碰撞概率或伪造sigma；尚未接入实际风险控制。']
        (out/'REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
        write(out/'SUMMARY.json',dict(status='AUDITED_WITH_EXPLICIT_METRIC_GAPS',valid_records=len(records),main_valid=399,main_unresolved=1,ablation_valid=100,delay_records=sum(r['cohort']=='DELAY_EXT' for r in records),
            new_carla_runs=0,new_gpu_runs=0,running_experiment_modified=False,primary_endpoints_overwritten=False,legal_witness_records=len(labels['records']),future_model_installed=False))
    except Exception as exc:
        import traceback
        write(out/'FAILURE.json',dict(error=repr(exc),new_carla_runs=0));(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
    return out

def archive(out):
    write(out/'EVIDENCE.sha256.json',{p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='EVIDENCE.sha256.json'})
    target=Path(str(out)+'_review_'+time.strftime('%Y%m%d_%H%M%S')+'.tar.gz')
    with tarfile.open(str(target),'x:gz') as t:
        for p in sorted(out.rglob('*')):
            if p.is_file():t.add(str(p),arcname=out.name+'/'+p.relative_to(out).as_posix())
    print(str(target),flush=True);return target

def main():
    p=argparse.ArgumentParser();p.add_argument('--main-run',required=True);p.add_argument('--origin-run',required=True);p.add_argument('--rec-run',required=True);p.add_argument('--out',required=True)
    p.add_argument('--delay-run');p.add_argument('--legal-labels');a=p.parse_args();archive(review(a))
if __name__=='__main__':main()
