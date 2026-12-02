"""Read existing sealed experiment logs. No simulator or GPU execution."""
import argparse
import collections
import json
import statistics
import tarfile
import time
from pathlib import Path
from artifact_io import read, write, sha, verify, rows
from independent_metrics import evaluate, calibration_label, risk_event, mapped_stop_objects

HERE = Path(__file__).resolve().parent
FAMILIES = ['GHO', 'ULT', 'IVI', 'CUT', 'RTV']


def aggregate(records):
    tables = []
    for cohort in sorted({r['cohort'] for r in records}):
        for family in ['ALL']+FAMILIES:
            for method in sorted({r['method'] for r in records if r['cohort'] == cohort}):
                for condition in ['ALL']+sorted({r['job']['condition'] for r in records if r['cohort'] == cohort and r['method'] == method}):
                    v = [r for r in records if r['cohort'] == cohort and r['method'] == method and (family == 'ALL' or r['job']['family'] == family) and (condition == 'ALL' or r['job']['condition'] == condition)]
                    if not v: continue
                    values = [r['availability'] for r in v]
                    free = [r['conditional_clear_route_stopping_s'] for r in values if r['conditional_clear_route_stopping_s'] is not None]
                    episodes = [e for r in values for e in r['recovery_episodes']]
                    free_stops = [e for r in values for e in r['free_interval_stop_episodes']]
                    observed = [e['delay_s'] for e in episodes if not e['right_censored']]
                    exposed = sum(r['event_exposure_s'] for r in values)
                    known_release = sum(r['reference_release_known'] for r in values)
                    risk = [r['risk_event'] for r in v if r['risk_event'].get('observations', 0) > 0]
                    pos = [r for r in risk if r['reference_label'] == 'REFERENCE_POSITIVE']
                    neg = [r for r in risk if r['reference_label'] == 'REFERENCE_NEGATIVE']
                    leads = [r['target_station_warning_lead_s'] for r in pos if r['target_station_warning_lead_s'] is not None]
                    tau = 5.
                    lower = [min(e['observation_window_s'] if e['right_censored'] else e['delay_s'], tau) for e in episodes]
                    upper = [tau if e['right_censored'] else min(e['delay_s'], tau) for e in episodes]
                    tables.append(dict(cohort=cohort, family=family, method=method, condition=condition, valid_runs=len(v),
                        any_free_interval_runs=len(free), known_time_coverage=sum(r['known_label_s'] for r in values)/exposed if exposed > 0 else 0.,
                        known_free_s=sum(r['free_s'] for r in values), known_blocked_s=sum(r['blocked_s'] for r in values), unknown_s=sum(r['unknown_s'] for r in values),
                        mean_clear_route_stopping_covered_runs_s=statistics.mean(free) if free else None,
                        clear_route_stopping_covered_run_denominator=len(free),
                        recovery_episodes=len(episodes), recovered_episodes=len(observed), right_censored_episodes=sum(e['right_censored'] for e in episodes),
                        free_interval_stable_stops=len(free_stops), free_interval_stops_unresumed=sum(e['right_censored'] for e in free_stops),
                        runs_with_unresumed_free_interval_stop=sum(any(e['right_censored'] for e in r['free_interval_stop_episodes']) for r in values),
                        late_free_interval_stops=sum(e['late_stop_after_clear'] for e in free_stops),
                        not_resumed_by_window_end_fraction=sum(e['right_censored'] for e in episodes)/len(episodes) if episodes else None,
                        recovery_delay_observed_median_s=statistics.median(observed) if observed else None,
                        bounded_5s_restricted_recovery_time_mean_s=[statistics.mean(lower), statistics.mean(upper)] if episodes else None,
                        reference_release_known=known_release, reference_dangerous_release=sum(r['reference_dangerous_releases'] for r in values),
                        reference_dangerous_release_fraction=sum(r['reference_dangerous_releases'] for r in values)/known_release if known_release else None,
                        reference_release_unknown=sum(r['reference_release_unknown'] for r in values),
                        reference_positive_events=len(pos), reference_negative_events=len(neg),
                        reference_positive_alerted=sum(r['any_event_warning'] for r in pos), reference_positive_missed=sum(not r['any_event_warning'] for r in pos),
                        scene_reference_recall_at_native_threshold=sum(r['any_event_warning'] for r in pos)/len(pos) if pos else None,
                        negative_events_alerted=sum(r['any_event_warning'] for r in neg),
                        scene_reference_false_alarm_at_native_threshold=sum(r['any_event_warning'] for r in neg)/len(neg) if neg else None,
                        median_reference_station_warning_lead_s=statistics.median(leads) if leads else None, warning_lead_denominator=len(leads),
                        fixed_false_alarm_budget_claim=False, strict_global_legal_claim=False))
    return tables


def paired_warnings(records):
    out = []
    for cohort in ['MAIN', 'DELAY_EXT']:
        relevant = [r for r in records if r['cohort'] == cohort and r['method'] in ['M1', 'M2']]
        by = {(r['job']['candidate_id'], r['method'], r['job']['condition']): r for r in relevant}
        for condition in sorted({r['job']['condition'] for r in relevant}):
            for family in ['ALL']+FAMILIES:
                pairs = []
                for r in relevant:
                    if r['method'] != 'M2' or r['job']['condition'] != condition or family != 'ALL' and r['job']['family'] != family: continue
                    b = by.get((r['job']['candidate_id'], 'M1', condition))
                    ar = r['risk_event']; br = b['risk_event'] if b else {}
                    if ar.get('reference_label') != 'REFERENCE_POSITIVE' or br.get('reference_label') != 'REFERENCE_POSITIVE': continue
                    av = ar.get('target_station_warning_lead_s'); bv = br.get('target_station_warning_lead_s')
                    if av is not None and bv is not None:
                        pairs.append(dict(candidate_id=r['job']['candidate_id'], M1_lead_s=bv, M2_lead_s=av, difference_s=av-bv))
                out.append(dict(cohort=cohort, family=family, condition=condition, common_detected_events=len(pairs),
                    median_M2_minus_M1_lead_s=statistics.median(p['difference_s'] for p in pairs) if pairs else None,
                    pairs=pairs, scope='Common observed alerts only, not all-event benefit or counterfactual-collision lead'))
    return out


def run(a):
    verify(HERE, read(HERE/'MANIFEST.sha256.json'))
    main = Path(a.main_run).resolve(); origin = Path(a.origin_run).resolve(); rec = Path(a.rec_run).resolve(); delay = Path(a.delay_run).resolve(); out = Path(a.out).resolve()
    binding = read(HERE/'PARENT_BINDING.json')
    for root, name in [(main, 'main_pins'), (origin, 'origin_pins'), (rec, 'rec_ablation_pins')]: verify(root, binding[name])
    verify(delay, read(HERE/'DELAY_PINS.json'))
    main_state = read(main/'state.json'); rec_state = read(rec/'state.json'); delay_state = read(delay/'state.json')
    old = read(origin/'formal_main/state.json')
    if len(main_state['records']) != 399 or len(main_state['unresolved']) != 1 or len(rec_state['records']) != 100 or rec_state['unresolved'] or len(delay_state['records']) != 200 or delay_state['unresolved']:
        raise ValueError('Sealed result accounting differs')
    sources = [('MAIN', main, main_state), ('REC_ABLATION', rec, rec_state), ('DELAY_EXT', delay, delay_state)]
    manifests = {root: read(root/'EVIDENCE.sha256.json') for root in [main, origin, rec, delay]}; used = {}
    def checked(root, path, kind='json'):
        rel = path.relative_to(root).as_posix(); expected = manifests[root].get(rel)
        if expected is None or sha(path) != expected: raise ValueError('Changed/missing input: '+str(path))
        used[root.name+'/'+rel] = expected
        return rows(path) if kind == 'rows' else read(path)
    freeze = origin/'freeze'; q = checked(origin, freeze/'MAIN_QUALIFICATION.json')
    qualification = checked(origin, freeze/q['instance_qualification'])
    by_case = {r['candidate_id']: r for r in qualification['records']}
    xml = (freeze/'Town05_geometry.xodr').read_text(encoding='utf8')
    if sha(freeze/'Town05_geometry.xodr') != q['evidence_files']['Town05_geometry.xodr']: raise ValueError('Map differs')
    stop_objects = mapped_stop_objects(xml)
    truths = {}
    for cid, record in by_case.items():
        path = freeze/('evidence/main_'+cid+'.json')
        if sha(path) != q['evidence_files'][path.relative_to(freeze).as_posix()]: raise ValueError('Reference truth changed')
        evidence = checked(origin, path); truths[cid] = dict(label=calibration_label(evidence), evidence=path.relative_to(origin).as_posix(), sha256=sha(path))
    out.mkdir(parents=True, exist_ok=False)
    results = []
    for cohort, root, state in sources:
        for key, sealed in state['records'].items():
            src = origin if cohort == 'MAIN' and key in old['records'] else root
            folder = src/'formal_main'/key if src == origin else src/key
            job = sealed['job']; prefix = job['method']+'_'+job['condition']
            case = checked(src, folder/'site.json'); scene = checked(src, folder/(prefix+'_scene.jsonl'), 'rows'); road = checked(src, folder/(prefix+'_road_occupancy.jsonl'), 'rows')
            endpoint = checked(src, folder/'formal_endpoint.json'); completion = checked(src, folder/'prescribed_completion.json')
            if endpoint != sealed['endpoint'] or completion != sealed['completion']: raise ValueError('Original endpoint changed')
            accepted = dict(by_case[job['candidate_id']]); setup = checked(src, folder/(prefix+'_setup.json')); accepted['signal_policy'] = setup['signal_policy']
            if accepted['case_sha256'] != job['case_sha256'] or sha(folder/'site.json') != job['case_sha256']: raise ValueError('Frozen scene differs')
            end = checked(src, folder/(prefix+'_scene_end.json'))
            contact_frames = [r['frame'] for r in end.get('collision_events', []) if r.get('role') == 'ego'] if endpoint['collision'] else []
            for row in scene:
                if contact_frames and row['frame'] >= min(contact_frames): row['_native_contact'] = True
            availability = evaluate(case, scene, road, accepted, stop_objects, endpoint)
            timing = checked(src, folder/(prefix+'_timing.jsonl'), 'rows'); control = checked(src, folder/(prefix+'_applied_control.jsonl'), 'rows')
            method = 'M2_NO_REC_CAND_V5' if cohort == 'REC_ABLATION' else job['method']
            risk = risk_event(scene, timing, control, case, truths[job['candidate_id']]['label'], job['method'], availability['target_last_occupied_t'])
            result = dict(job=job, cohort=cohort, method=method, original_endpoint=endpoint, original_completion=completion,
                accepted_priority_rule=accepted['declared_priority_rule'], availability=availability, risk_event=risk)
            results.append(result)
            if len(results) % 100 == 0: print('Independent existing-log evaluation '+str(len(results)), flush=True)
    if len(results) != 699: raise ValueError('Expected all699 valid records')
    table = aggregate(results)
    write(out/'INDEPENDENT_RECORDS.json', results); write(out/'INDEPENDENT_TABLES.json', table)
    write(out/'REFERENCE_EVENT_LABELS.json', truths); write(out/'INPUT_SHA256.json', used)
    write(out/'PAIRED_COMMON_WARNING_LEADS.json', paired_warnings(results))
    write(out/'PRESERVED_UNRESOLVED_MAIN.json', main_state['unresolved'])
    write(out/'MAP_STOP_OBJECTS.json', stop_objects)
    write(out/'SUMMARY.json', dict(status='COMPUTED_CONDITIONAL_INDEPENDENT_METRICS', valid_records=699,
        main_valid=399, main_unresolved=1, ablation_valid=100, delay_valid=200,
        independent_labels_generated=True, model_or_controller_imports=False, original_endpoints_modified=False,
        new_carla_runs=0, new_gpu_runs=0, strict_global_legal_claim=False, fixed_false_alarm_budget_claim=False,
        warning_scope='Frozen physical-reference event labels, native scene warning threshold; not target-attributed or fixed-FPR recall',
        reference_positive_instances=sum(v['label']=='REFERENCE_POSITIVE' for v in truths.values()),
        reference_negative_instances=sum(v['label']=='REFERENCE_NEGATIVE' for v in truths.values()),
        reference_unknown_instances=sum(v['label']=='UNKNOWN' for v in truths.values()),
        decision_timing='Old wall clock unrecoverable; no synthetic timing assigned'))
    lines = ['# 五类已有日志独立评价（2026-10-31）', '',
        '699份有效运行均已计算独立时间区间，主1未决原样保留；本轮CARLA/GPU运行0。',
        '该补充评价在正式结果之后定义，标为探索性；不覆盖原冻结终点、不调控制参数。', '',
        '| 批次 | 方法 | 有效 | 有明确可通行窗口的运行 | 覆盖运行平均清空后停车秒 | 恢复机会 | 未恢复/删失 | 观测恢复中位秒 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in table:
        if r['family'] == 'ALL' and r['condition'] == 'ALL':
            fmt = lambda x: 'unknown' if x is None else '%.3f'%x
            lines.append('| %s | %s | %d | %d | %s | %d | %d | %s |'%(r['cohort'], r['method'], r['valid_runs'], r['any_free_interval_runs'], fmt(r['mean_clear_route_stopping_covered_runs_s']), r['recovery_episodes'], r['right_censored_episodes'], fmt(r['recovery_delay_observed_median_s'])))
    lines += ['', '每格逐时刻区间、原因、自由/占用/未知时间、恢复机会和右删失均在INDEPENDENT_RECORDS.json；按五类/方法/条件汇总在INDEPENDENT_TABLES.json。',
        '横穿和转弯：独立目标OBB与剩余路线扫掠轮廓，要求目标通过最后声明冲突路径后才确认FREE。CUT：另用固定0.8m/s、1秒低速跟驰动作对静止前车轮廓检查，不把前车仍在车道等同不可跟驰。两种指标分别标记，不混称同一恢复能力。',
        '依据冻结physical_accepted、corridor_accepted、declared_priority_rule；仅在该合成ODD和声明路线内成立。地图STOP文字附近、道路证据不足、接触后、未验证将来清空和间断均UNKNOWN。终点剩余距离不足车头半长+0.8m/s×1秒时亦UNKNOWN，不能将终点停车误算为无谓停车或未恢复。未穷尽静态障碍/信号及道路法规，不声称全球合法通行证明；条件清空停车不是无条件完整法律意义的无谓停车。',
        '每个FREE窗口持续至少0.5秒；恢复机会要求此前占用且窗口开始前稳定停止0.5秒。速度>0.5m/s持续0.5秒并正向进展>0.1m才算恢复。未恢复不填零；另给5秒受限恢复时间的无假设删失上下界，不能只用成功中位数排名。另列FREE内所有稳定停车及其中未起步的运行，保留清空之后才停车的后期停滞，不将其错误塞入原t_clear恢复分母。',
        '危险放行是独立声明路线上的实测起步速度与目标当前CV的1秒参考重叠检查，按已知/未知分母报告；不将远处路线占用直接称为错误起步，也不把未来意外侵入倒算成当时违规。它仍不代替完整安全预测或全障碍法律证明。',
        '风险事件标签读取冻结重复无避让参考的接触/非接触证据，不把LOW自动当负例。原生level>=1为固定操作点，输出参考正例报警/未报警与参考负例报警；没有按测试集挑阈值。闭环减速会改变实际风险，参考正例未报警不能直接等同实际危险漏报；任意场景预警还可能来自其他目标。此表是参考事件诊断，不声称固定误报预算或逐目标来源归因。提前量对应实际目标过声明冲突站位，不冒充无避让碰撞时刻提前量；跨方法提前量仅在共同报警的事件上配对，另保留全部未报警分母。',
        '原始结果、600ms退化、所有方法的失败及覆盖缺口均保留；旧恢复90仍单列，不与这699份不同版本实验混算。决策P95缺少旧墙钟记录，不伪造。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf8')
    write(out/'EVIDENCE.sha256.json', {p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name != 'EVIDENCE.sha256.json'})
    archive = Path(str(out)+'_review_'+time.strftime('%Y%m%d_%H%M%S')+'.tar.gz')
    with tarfile.open(str(archive), 'x:gz') as tar:
        for p in sorted(out.rglob('*')):
            if p.is_file(): tar.add(str(p), arcname=out.name+'/'+p.relative_to(out).as_posix())
    print(str(archive), flush=True)


def main():
    parser = argparse.ArgumentParser()
    for name in ['main-run', 'origin-run', 'rec-run', 'delay-run', 'out']: parser.add_argument('--'+name, required=True)
    run(parser.parse_args())


if __name__ == '__main__': main()
