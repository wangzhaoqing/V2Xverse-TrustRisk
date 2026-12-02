"""Report matched task outcomes and successful-pair time changes, with all failures retained."""
import argparse
import json
from pathlib import Path
from field_campaign import aggregate, DEVELOPMENT, VALIDATION, case_splits, save, diagnostic_file
from compare import digest


def frozen_policy(root,records):
    for record in records:
        version=record['revision']
        expected=json.loads((root/'policies'/version/'identity.json').read_text())
        staged=json.loads((Path(record['folder'])/'development_identity.json').read_text())
        names=['risk_field.py','live_policy.py','planning.py','single_source.py',
               'l2_field/online.py','l2_field/field.py','l2_field/planner.py',
               'l2_field/bypass.py','l2_field/stationary_blocker.py']
        if version!='baseline':
            names+=['l2_field/risk_planner.py']
            if 'l2_field/corridor.py' in expected:names+=['l2_field/corridor.py']
            if 'l2_field/handoff.py' in expected:names+=['l2_field/handoff.py']
        if (staged.get('field_planner',False)!=(version!='baseline') or
                any(staged['sha256'].get(n)!=expected.get(n)
                    or not (Path(record['folder'])/n).is_file()
                    or digest(Path(record['folder'])/n)!=expected.get(n) for n in names)):
            return False
    return bool(records)


def reused_evidence(record):
    folder=Path(record['folder']);receipt=folder/'EVIDENCE_REUSE.json'
    if not receipt.exists():
        return True
    files=json.loads(receipt.read_text()).get('files_sha256',{})
    return bool(files) and all((folder/name).is_file() and digest(folder/name)==expected
                               for name,expected in files.items())


def summarize(root,revision,expected):
    records,pairs=aggregate(root)
    baseline={ (r['case'],r['condition']):r for r in records if r['revision']=='baseline'}
    candidate={ (r['case'],r['condition']):r for r in records if r['revision']==revision}
    selected=[p for p in pairs if p['revision']==revision and p['case'] in expected]
    keys={(case,condition) for case in expected for condition in ('C0','C1')}
    old=[baseline[k] for k in sorted(keys&baseline.keys())]
    new=[candidate[k] for k in sorted(keys&candidate.keys())]
    diagnostics=[]
    for record in new:
        path=diagnostic_file(record['folder'],revision)
        diagnostics.append(json.loads(path.read_text()) if path.exists() else {})
    timed=[p for p in selected if 'delta_time' in p]
    old_time=sum(p['baseline_time'] for p in timed)
    new_time=sum(p['new_time'] for p in timed)
    old_stop=sum(p['baseline_stop'] for p in timed)
    new_stop=sum(p['new_stop'] for p in timed)
    groups={}
    for name,rows in [('baseline',old),(revision,new)]:
        groups[name]=dict(attempted=len(rows),task_complete=sum(r.get('task_complete',False) for r in rows),
            safe_route_complete=sum(r.get('task_complete',False) and r.get('native_status')=='Completed' for r in rows),
            safe_hold_complete=sum(r.get('task_complete',False) and r.get('native_status')!='Completed' for r in rows),
            reused_native_records=sum((Path(r['folder'])/'EVIDENCE_REUSE.json').exists() for r in rows),
            evidence_valid=sum(r.get('evidence_ok',False) for r in rows),
            unsafe=sum(not r.get('safe',False) for r in rows),
            native_complete=sum(r.get('native_status')=='Completed' for r in rows),
            collisions=sum(sum(r.get('collisions',{}).values()) for r in rows),
            physical_offroad_frames=sum(len({p['frame'] for p in r.get('physical_offroad',[])}) for r in rows),
            field_selections=sum(r.get('field_selected',0) for r in rows),
            failed=[r['case']+'_'+r['condition'] for r in rows if not r.get('task_complete')])
    checks=dict(full_matrix=keys<=baseline.keys() and keys<=candidate.keys(),
                matched_inputs=bool(selected) and all(p['paired'] for p in selected),
                frozen_policy=frozen_policy(root,old+new),
                reused_evidence_identity=all(reused_evidence(r) for r in old+new),
                valid_evidence=all(r.get('evidence_ok',False) for r in old+new),
                no_new_safety_failures=all(r.get('safe',False) for r in new),
                prescribed_r3_corridor=all((r.get('task') or {}).get('corridor_verified',False)
                    for r in new if r['case'].startswith('R3')),
                task_noninferiority=sum(r.get('task_complete',False) for r in new)>=sum(r.get('task_complete',False) for r in old),
                no_task_regressions=all(not p['baseline_task'] or p['new_task'] for p in selected),
                actual_field_control=groups[revision]['field_selections']>0,
                accepted_field_safety=bool(diagnostics) and all(d.get('accepted_native_safe',False)
                    and d.get('protected_native_protocol',False) and d.get('selected_geometry_matched',False)
                    for d in diagnostics),
                continuation_evidence=bool(diagnostics) and all(all(d.get(k,False) for k in (
                    'continuation_confirmation','continuation_native_safety',
                    'continuation_exact_fused_forecasts','continuation_display_field','continuation_clock')) for d in diagnostics),
                stationary_corridor_evidence=bool(diagnostics) and all(
                    d.get('stationary_corridor_evidence',False) and d.get('stationary_corridor_confirmation',False)
                    for d in diagnostics),
                traffic_and_route_rules=bool(diagnostics) and all('infractions' in d and not any(
                    d['infractions'].get(k,0) for k in ('red_light','stop_infraction','route_dev','outside_route_lanes'))
                    for d in diagnostics))
    success_gain=groups[revision]['task_complete']>groups['baseline']['task_complete']
    time_gain=bool(timed) and new_time<old_time*.99
    stop_gain=bool(timed) and new_stop<old_stop*.95 and new_time<=old_time*1.005
    checks['measured_improvement']=success_gain or time_gain or stop_gain
    conditions={}
    for condition in ('C0','C1'):
        subset=[p for p in selected if p['condition']==condition]
        successful=[p for p in subset if 'delta_time' in p]
        conditions[condition]=dict(pairs=len(subset),baseline_tasks=sum(p['baseline_task'] for p in subset),
            candidate_tasks=sum(p['new_task'] for p in subset),paired_complete=len(successful),
            baseline_game_s=sum(p['baseline_time'] for p in successful),
            candidate_game_s=sum(p['new_time'] for p in successful),
            baseline_stationary_s=sum(p['baseline_stop'] for p in successful),
            candidate_stationary_s=sum(p['new_stop'] for p in successful))
    return dict(revision=revision,cases=list(expected),checks=checks,groups=groups,conditions=conditions,
        paired_success=dict(cells=len(timed),baseline_game_s=old_time,candidate_game_s=new_time,
            improvement_pct=100*(1-new_time/old_time) if old_time else None,
            baseline_stationary_s=old_stop,candidate_stationary_s=new_stop),pairs=selected,
        interpretation='Town05 parameterized scenarios, fixed seeds, five families and recovery tasks; time comparison contains only matched native-completed safe pairs.',
        comparison_scope='End-to-end version comparison including field-ranked planning, checked recovery and native handoff guards; no component ablation or isolated causal effect claim.')


def markdown(root,result):
    development, validation = case_splits(root)
    revision=result['revision']
    groups=result['groups'];old,new=groups['baseline'],groups[revision]
    timed=result['paired_success']
    status='通过预设门槛' if all(result['checks'].values()) else '未通过预设门槛'
    records,_=aggregate(root)
    indexed={(r['case'],r['condition'],r['revision']):r for r in records}
    lines=['# 风险场路径规划配对实测', '', '**'+status+'**；冻结版本 `'+revision+'`。', '',
        '本项目 CARLA 构建 784d9b9f，Town05 固定种子场景，一辆自车和一个 RSU，保留原有感知、预测、规划及控制链。C0 无注入延迟，C1 的路侧包实际延迟 400 ms。', '',
        '| 指标 | 旧 L2 | 风险场规划 |', '| --- | ---: | ---: |',
        '| 已运行条件格 | {} | {} |'.format(old['attempted'],new['attempted']),
        '| 安全完成规定任务 | {} | {} |'.format(old['task_complete'],new['task_complete']),
        '| 其中安全完整通行 | {} | {} |'.format(old['safe_route_complete'],new['safe_route_complete']),
        '| 其中正确安全等待 | {} | {} |'.format(old['safe_hold_complete'],new['safe_hold_complete']),
        '| 原生完整路线 | {} | {} |'.format(old['native_complete'],new['native_complete']),
        '| 碰撞事件 | {} | {} |'.format(old['collisions'],new['collisions']),
        '| 实际车身越界帧 | {} | {} |'.format(old['physical_offroad_frames'],new['physical_offroad_frames']),
        '| 实际风险场选轨控制 | {} | {} |'.format(old['field_selections'],new['field_selections']), '',
        '双方均安全完成原生路线的 {} 个配对：累计通行时间 {:.2f} → {:.2f} 秒，减少 {:.2f}%；累计静止 {:.2f} → {:.2f} 秒。'.format(
            timed['cells'],timed['baseline_game_s'],timed['candidate_game_s'],timed['improvement_pct'] or 0.,
            timed['baseline_stationary_s'],timed['candidate_stationary_s']), '']
    reused=old['reused_native_records']+new['reused_native_records']
    if reused:
        lines += ['运行来源：本表 {} 格为已有原生记录复用（旧版 {}，新版 {}），其余 {} 格为本轮原生运行。每份复用记录的 `EVIDENCE_REUSE.json` 保留来源、类型与文件哈希，不把复用控制声明为新运行。'.format(
            reused,old['reused_native_records'],new['reused_native_records'],old['attempted']+new['attempted']-reused),'']
    lines += ['| RSU条件 | 安全完成：旧 → 新 | 成功配对通行秒：旧 → 新 |',
              '| --- | ---: | ---: |']
    for condition,row in result['conditions'].items():
        lines.append('| {} | {} / {} → {} / {} | {:.2f} → {:.2f} |'.format(condition,
            row['baseline_tasks'],row['pairs'],row['candidate_tasks'],row['pairs'],
            row['baseline_game_s'],row['candidate_game_s']))
    lines.append('')
    if result.get('bev_evidence'):
        lines += ['## 实际 BEV 窗口核验', '']
        for case,view in sorted(result['bev_evidence'].items()):
            lines.append('{} / C0：{} 个显示帧、{} 张实际窗口截图，记录自车转角范围 {:.2f}°，包含 {} 张实际风险场选轨帧。航点世界坐标重建与显示数据的最大差 {:.3g} 米。[逐项核对]({}/C0/{}/bev_capture/alignment_audit.json)。'.format(
                case,view['frames'],view['captures'],view['actual_yaw_range_deg'],
                view['selected_field_captures'],view['max_selected_plan_world_error_m'],case,revision))
        lines += ['', '坐标差用于核对同源数据的数值变换，不是定位或车辆跟踪精度。首个显示启动帧早于场景日志的首帧，单列在审计文件；其余有同帧记录的位姿逐项比较，全部显示帧仍与控制帧一一对应。','']
    if 'heldout_success' in result:
        held=result['heldout_success']
        lines += ['独立验证组成功配对累计通行 {:.2f} → {:.2f} 秒，减少 {:.2f}%；累计静止 {:.2f} → {:.2f} 秒。验证组完整检查另见同目录 `report_{}_validation.json`。'.format(
            held['baseline_game_s'],held['candidate_game_s'],held['improvement_pct'] or 0.,
            held['baseline_stationary_s'],held['candidate_stationary_s'],revision),'']
    gains=[p for p in result['pairs'] if not p['baseline_task'] and p['new_task']]
    if gains:
        gained=[]
        for pair in gains:
            row=indexed[(pair['case'],pair['condition'],revision)]
            gained.append('{} / {}（{}，{:.2f} 秒）'.format(pair['case'],pair['condition'],
                '完整通行' if row['native_status']=='Completed' else '规定任务',row['game_s']))
        lines += ['新增完成条件：'+'；'.join(gained)+'。旧版未完成，以上新版时长单列，不并入成功配对耗时。','']
    lines += ['## 逐条件结果', '',
              '通行时间只列双方均成功完成的原生路线。失败仍在任务完成率分母内，正确等待单独标明。每行原始指标位于 `<场景>/<条件>/<版本>/measurement.json`。', '',
              '| 场景 / 条件 | 组别 | 旧版终点 | 新版终点 | 通行秒：旧 → 新 | 静止秒：旧 → 新 |',
              '| --- | --- | --- | --- | ---: | ---: |']
    def endpoint(record):
        if record.get('task_complete') and record.get('native_status')!='Completed':
            return '正确等待'
        return '{:.2f}%{}'.format(record.get('route_pct',0.),'' if record.get('task_complete') else ' 未完成')
    for case in result['cases']:
        for condition in ('C0','C1'):
            a=indexed.get((case,condition,'baseline'));b=indexed.get((case,condition,revision))
            if a is None or b is None:
                lines.append('| {} / {} | — | 缺格 | 缺格 | — | — |'.format(case,condition));continue
            pair=next((p for p in result['pairs'] if p['case']==case and p['condition']==condition),{})
            time='—';stop='—'
            if 'delta_time' in pair:
                time='{:.2f} → {:.2f}'.format(pair['baseline_time'],pair['new_time'])
                stop='{:.2f} → {:.2f}'.format(pair['baseline_stop'],pair['new_stop'])
            lines.append('| {} / {} | {} | {} | {} | {} | {} |'.format(case,condition,
                '开发/回归' if case in development else '验证',endpoint(a),endpoint(b),time,stop))
    lines += ['', '## 方法、检查与未解决问题', '',
        '规划查询与 BEV 同一 OccupancyField 的时序占用势，使用导航坐标下的五次横移曲线和速度格点滚动选优；显示用的两秒峰值包络不作为静态规划代价。占用势是相对分数，未经碰撞概率标定。', '',
        '原生碰撞净距、道路、快慢执行边界及最终复评共同约束候选；通道内阻挡的绕行确认空间、跟车和 VRU 制动预留保留原生优先级。路旁静止车恢复另核验双端/融合支持、完整路径和连续三个新鲜时刻。按 step 核对预测、选中轨迹、控制器输入和最终返回控制。', '',
        '本轮比较的是整体版本，包含风险场选轨、受检恢复和控制交接修正；未作组件消融，不把全部收益归因于单独某个组件。', '',
        '未完成条件：旧版 {}；新版 {}。正确等待不计入未完成条件。'.format('、'.join(old['failed']) or '无','、'.join(new['failed']) or '无'), '',
        '检查结果：'+ '；'.join('{}={}'.format(k,'通过' if v else '未通过') for k,v in result['checks'].items())+'。','',
        '方法调研、失败迭代和参数记录见 `experiments/risk_field_decision/风险场规划任务书.md`，运行入口见同目录 `风险场规划使用说明.md`。本结果限于上述场景与种子；同步仿真通过不等于墙钟实时性、跨地图或实车验证。各格规划与端到端耗时保存在 `diagnostics.json`；复用格的新复审使用 `diagnostics_<版本>.json`，原记录和报告保持字节不变。','']
    aborted=sorted(root.glob('*/C?/*/development_abort.json'))
    prototypes=[r for r in records if r['revision'] not in ('baseline',revision)]
    lines += ['主表只使用上述冻结版本与旧基线。另保留 {} 份其他开发版本测量记录；明确中止的诊断共 {} 次，均未混入本次配对分数。'.format(len(prototypes),len(aborted)),'']
    discrepancies=0
    for row in indexed.values():
        if row['revision']!=revision or row['case'] not in result['cases']:
            continue
        path=diagnostic_file(row['folder'],revision)
        if path.exists():discrepancies+=len(json.loads(path.read_text()).get('field_shift_log_discrepancy_steps',[]))
    if discrepancies:
        lines += ['记录校正：{} 个延续帧的原始 `shift` 元数据仍为入口默认值；实际路径和控制一致。横移统计由与最终 `xy` 一致的选中候选重建，保留原始日志，详见各格 `diagnostics.json`。'.format(discrepancies),'']
    return '\n'.join(lines)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--revision',required=True)
    p.add_argument('--split',choices=['development','validation','all'],default='all')
    p.add_argument('--require-pass',action='store_true')
    a=p.parse_args()
    development, validation_cases = case_splits(a.root)
    cases=development if a.split=='development' else validation_cases if a.split=='validation' else development+validation_cases
    result=summarize(a.root,a.revision,cases)
    plan_file=a.root/'evaluation_plan.json'
    plan=json.loads(plan_file.read_text()) if plan_file.exists() else {}
    declared=set(plan.get('bev_cases',[]))&set(cases)
    if declared:
        bev_file=a.root/('bev_audit_'+a.revision+'.json')
        bev=json.loads(bev_file.read_text()) if bev_file.exists() else {}
        result['checks']['bev_native_alignment']=declared<=bev.keys() and all(
            bev[k].get('checks') and all(bev[k]['checks'].values()) for k in declared)
        result['bev_evidence']={k:bev[k] for k in declared if k in bev}
    result['analysis_sha256']={name:digest(Path(__file__).with_name(name)) for name in (
        'field_campaign.py','field_analysis.py','field_report.py','field_plot.py','run_cell.py')}
    result['native_decision_sha256']=digest(Path(__file__).resolve().parents[2]/
        'simulation/leaderboard/team_code/trustrisk/multilevel_decision.py')
    if a.split=='all':
        validation=summarize(a.root,a.revision,validation_cases)
        save(a.root/('report_'+a.revision+'_validation.json'),validation)
        result['checks']['heldout_improvement']=validation['checks']['measured_improvement']
        result['heldout_success']=validation['paired_success']
    save(a.root/('report_'+a.revision+'_'+a.split+'.json'),result)
    (a.root/('report_'+a.revision+'_'+a.split+'.md')).write_text(markdown(a.root,result))
    print(json.dumps({k:result[k] for k in ('checks','groups','paired_success')},indent=2))
    if a.require_pass and not all(result['checks'].values()):
        raise SystemExit(2)


if __name__=='__main__':
    main()
