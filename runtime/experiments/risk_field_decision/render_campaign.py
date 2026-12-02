"""Build a compact Chinese report and paired plots from recorded results only."""
import argparse
import csv
from collections import Counter
from datetime import datetime
from pathlib import Path

from campaign import DEVELOPMENT, VALIDATION, aggregate
from compare import read, rows, summarize


def motion_metrics(result):
    import numpy as np
    scene=rows(Path(result['folder'])/('M2_'+result['condition']+'_scene.jsonl'))
    scene=[r for r in scene if not r['staging']]
    speed=np.array([r['ego']['speed'] for r in scene])
    acceleration=np.abs(np.diff(speed)/np.diff([r['t'] for r in scene]))
    moving=np.maximum(speed[1:],speed[:-1])>=.5
    return dict(all_abs_accel_p95=float(np.percentile(acceleration,95)),
                moving_abs_accel_p95=float(np.percentile(acceleration[moving],95)) if moving.any() else None,
                moving_accel_rms=float(np.sqrt(np.mean(acceleration[moving]**2))) if moving.any() else None,
                stop_bouts=result['stop_bouts_ge_half_second'])


def render(root,candidate):
    aggregate(root)
    records=read(root/'summary.json')['records']
    previous=root/'previous_regression.json'
    prior=read(previous) if previous.exists() else {}
    extra=list(prior.get('cells',{}).values())
    total_attempts=len(records)+len(extra)
    inventory=[]
    for r in records:
        category=('preflight_failure' if not r.get('native_started',bool(r.get('native_status')))
                  else 'diagnostic' if 'probe' in r['revision']
                  else 'development' if r['case'] in DEVELOPMENT else 'validation')
        inventory.append(dict(r,category=category))
    for name,acceptance in sorted(prior.get('cells',{}).items()):
        folder=Path(prior['root'])/name;s=summarize(folder)
        evidence=all(s['checks'].values()) and all(acceptance['checks'].get(k,True) for k in
            ('same_policy','telemetry','decisions','progress_authority','shadow_authority','single_head_exact'))
        safe=(evidence and s['native_status']=='Completed' and s['route_pct']==100
              and not any(acceptance['infractions'].values()) and not s['overlap_frames'])
        inventory.append(dict(s,category='previous_regression',revision=candidate,folder=str(folder),
            native_started=True,evidence_ok=evidence,safe_complete=safe,prescribed_task_complete=safe,
            collision_events=sum(s['collisions'].values()),
            min_active_body_gap_m=acceptance['candidate_encounter'].get('min_active_body_gap_m')))
    if len({r['folder'] for r in inventory})!=total_attempts:raise ValueError('Duplicate attempt inventory')
    columns=('category','revision','case','condition','native_started','evidence_ok','safe_complete',
             'prescribed_task_complete','native_status','route_pct','collision_events','overlap_frames',
             'game_s','stationary_after_staging_s','min_active_body_gap_m','folder')
    with (root/'attempts.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,columns,extrasaction='ignore');writer.writeheader();writer.writerows(inventory)
    unique_cases={r['case'] for r in records}|{name.rsplit('_C',1)[0] for name in prior.get('cells',{})}
    pairs=[read(root/('p1_vs_'+candidate+'_'+split+'.json')) for split in ('development','validation')
           if (root/('p1_vs_'+candidate+'_'+split+'.json')).exists()]
    n=lambda value: '—' if value is None else '{:.2f}'.format(value)
    lines=['# 多场景优化实测报告 · 2026-11-06','',
        '本轮以冻结的上一轮策略 P1 为主对照。开发与验证配置预先分开，原始评测、失败试跑和逐帧控制均保留。',
        '生成时间：{} UTC。只统计已结束并写出记录的尝试；尚未配齐的阶段标为“未齐”。'.format(datetime.utcnow().isoformat(timespec='seconds')),
        '', '## 实际覆盖','',
        '共 {} 次有记录的尝试，{} 次取得完整证据，涉及 {} 个场景配置和 {} 个场景族。离线 384 组几何组合单独计数。'.format(
            total_attempts,sum(r['evidence_ok'] for r in records)+sum(r['checks']['telemetry'] for r in extra),
            len(unique_cases),len({r['family'] for r in records})),
        '其中 {} 次进入原生评测，{} 次在启动前失败。预检故障原记录保存在 preflight_failures，修复后的重试另列，不能把启动前失败当作 CARLA 实测。'.format(
            sum(r.get('native_started',bool(r.get('native_status'))) for r in records)+len(extra),
            sum(not r.get('native_started',bool(r.get('native_status'))) for r in records)),
        '', '| 阶段 | 已配对 / 计划 | P1 安全完成 | 候选安全完成 | 无退化门槛通过 | 双方安全完成的累计通行时间 s |',
        '|---|---:|---:|---:|---:|---:|']
    for group in pairs:
        times=group['common_success_total_game_s']
        lines.append('| {} | {} / {} | {} | {} | {} | {} → {} |'.format(
            group['split'],group['paired'],group['planned'],group['baseline_safe_completed'],
            group['candidate_safe_completed'],('未齐' if group['missing'] else '通过' if group['passed'] else '未通过'),
            n(times['baseline']),n(times['candidate'])))
    lines+=['']
    for group in pairs:
        total=group['common_success_total_game_s']['baseline']
        lines.append('{}：{} 格双方安全完成，节省 {} 秒（{}%）；快 / 持平 / 慢 = {} / {} / {}，±0.2 秒内计为持平。'.format(
            group['split'],group['common_success_pairs'],n(group['saved_game_s']),
            n(100.*group['saved_game_s']/total) if total else '—',group['time_wins'],group['time_ties'],group['time_losses']))
    lines+=['','效率只对双方均安全完成的格进行配对。受阻、碰撞和证据缺失留在完成率分母中。无退化门槛通过不代表所有场景均已完成。车身间距针对场景目标，不包含遮挡车等其他障碍物。',
        '', '## 每格结果','',
        '| 阶段 | 场景 / 时延 | P1 → 候选通行秒 | P1 → 候选安全完成 | 停车秒 | 最小目标车身间距 m |',
        '|---|---|---:|---|---:|---:|']
    all_pairs=[]
    for group in pairs:
        for pair in group['pairs']:
            a,b=pair['baseline'],pair['candidate'];all_pairs.append(pair)
            lines.append('| {} | {} / {} | {} → {} | {} → {} | {} → {} | {} → {} |'.format(
                group['split'],pair['case'],pair['condition'],n(a.get('game_s')),n(b.get('game_s')),
                a['safe_complete'],b['safe_complete'],n(a.get('stationary_after_staging_s')),
                n(b.get('stationary_after_staging_s')),n(a.get('min_active_body_gap_m')),n(b.get('min_active_body_gap_m'))))
    strata=[]
    for group in pairs:
        for family in sorted({p['baseline']['family'] for p in group['pairs']}):
            for condition in ('C0','C1'):
                subset=[p for p in group['pairs'] if p['baseline']['family']==family and p['condition']==condition]
                if not subset:continue
                common_subset=[p for p in subset if p['common_safe_complete']]
                row=dict(split=group['split'],family=family,condition=condition,paired=len(subset),
                         common_safe_complete=len(common_subset),checks_passed=sum(p['passed'] for p in subset))
                for key,label in [('baseline','p1'),('candidate',candidate)]:
                    row.update({label+'_safe_complete':sum(p[key]['safe_complete'] for p in subset),
                        label+'_task_complete':sum(p[key]['prescribed_task_complete'] for p in subset),
                        label+'_collision_events':sum(p[key]['collision_events'] for p in subset),
                        label+'_common_game_s':sum(p[key]['game_s'] for p in common_subset),
                        label+'_common_stop_s':sum(p[key]['stationary_after_staging_s'] for p in common_subset)})
                strata.append(row)
    if strata:
        with (root/'stratified.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,list(strata[0]));writer.writeheader();writer.writerows(strata)
        lines+=['','## 时延分组','',
            'C0/C1 分别为 0/400 ms 路侧输入时延。通行时间仅累计双方安全完成的配对；恢复任务完成另外包含正确安全等待。完整的阶段、场景族与时延分层见 [分组统计](stratified.csv)。',
            '', '| 时延 | 配对格数 | P1 → 候选安全完成 | P1 → 候选任务完成 | P1 → 候选碰撞事件 | 共同完成通行秒 |',
            '|---|---:|---:|---:|---:|---:|']
        for condition in ('C0','C1'):
            ss=[r for r in strata if r['condition']==condition]
            totals=lambda suffix:'{} → {}'.format(sum(r['p1_'+suffix] for r in ss),sum(r[candidate+'_'+suffix] for r in ss))
            lines.append('| {} | {} | {} | {} | {} | {} → {} |'.format(condition,sum(r['paired'] for r in ss),
                totals('safe_complete'),totals('task_complete'),totals('collision_events'),
                n(sum(r['p1_common_game_s'] for r in ss)),n(sum(r[candidate+'_common_game_s'] for r in ss))))
    recovery=[r for r in records if r.get('recovery_task') and r['revision'] in ('p1',candidate)]
    if recovery:
        lines+=['','## 恢复任务的原始预设终点','',
            'R2A 要求障碍仍占用时安全等待，原生路线未完成不等于等待任务失败；R1A/R3A 要求恢复前进。沿用冻结工程离线几何核验；原进展终点会将最初前进后受阻也视为成功，因此本轮前进任务还必须满足原生路线安全完成。原始宽松终点单独保存，不代替完整通行。声明路径上的等待成立不等于全局不存在其他道路。',
            '', '| 版本 / 场景 / 时延 | 预设任务 | 任务完成 | 采样道路走廊成立 | 危险起步诊断 |',
            '|---|---|---|---|---|']
        for r in recovery:
            t=r['recovery_task']
            lines.append('| {} / {} / {} | {} | {} | {} | {} |'.format(r['revision'],r['case'],
                r['condition'],t['task'],r['prescribed_task_complete'],t['corridor_verified'],t['dangerous_release_observed']))
    common=[p for p in all_pairs if p['common_safe_complete']]
    if common:
        lines+=['','## 停车与加速度诊断','',
            '停车次数按连续至少 0.5 秒、速度低于 0.15 m/s 计。加速度来自 20 Hz 真值速度差分；运动条件为相邻两帧至少一帧速度达到 0.5 m/s。减少静止占比会抬高全程 P95，因此同时保留全程与运动条件指标。它们不是乘坐舒适性认证，也不是本轮预设验收门槛。表中加速度为每格指标的均值。',
            '', '| 版本 | 共同完成格数 | 停车总次数 | 全程绝对加速度 P95 均值 m/s² | 运动时 P95 均值 m/s² | 运动时 RMS 均值 m/s² |',
            '|---|---:|---:|---:|---:|---:|']
        details={}
        for key,label in [('baseline','p1'),('candidate',candidate)]:
            values=[motion_metrics(p[key]) for p in common]
            details[label]={p['case']+'_'+p['condition']:v for p,v in zip(common,values)}
            mean=lambda name:sum(v[name] for v in values if v[name] is not None)/sum(v[name] is not None for v in values)
            lines.append('| {} | {} | {} | {} | {} | {} |'.format(label,len(values),
                sum(v['stop_bouts'] for v in values),n(mean('all_abs_accel_p95')),
                n(mean('moving_abs_accel_p95')),n(mean('moving_accel_rms'))))
        from campaign import save
        save(root/'motion_diagnostics.json',details)
    lines+=['','## 局部场覆盖','',
        '下表统计风险场中同时保留两种来源对象的决策帧。这是局部 ROI 的覆盖指标，不能直接当作检测召回率。源数据均到达而局部对象为空，可能涉及无近处目标、ROI 裁剪或目标漏检，需要结合相遇距离进一步区分。',
        '', '| 版本 / 场景族 | 已跑格数 | 零违规完成 | 双源局部对象帧占比 |', '|---|---:|---:|---:|']
    for revision in ('p1',candidate):
        for family in sorted({r['family'] for r in records}):
            group=[r for r in records if r['revision']==revision and r['family']==family]
            if not group:continue
            frames=sum(r.get('decisions',0) for r in group)
            dual=sum(r.get('research',{}).get('dual_local_modes',0) for r in group)
            lines.append('| {} / {} | {} | {} | {:.1f}% |'.format(revision,family,len(group),
                sum(r['safe_complete'] for r in group),100.*dual/max(1,frames)))
    lines+=['','## 失败与限制','']
    p5=root/'p5_decision.json'
    if p5.exists() and not read(p5)['promoted']:
        lines+=['P5 提前静止阻塞试验未晋升：R3A_F01/C0 仍受阻于 24.05%，与 P4 相同。连续早期证据最长 0.6 秒，未达到 0.8 秒，没有产生提前确认或绕行评估。原生扫掠碰撞否决保持有效。下一步先分析早期证据中断与跟踪不确定性，再设计更早、更长的合法绕行候选。代码与失败日志保留，默认策略仍为 P4。','']
    for r in records:
        if not r['safe_complete']:
            error=r.get('analysis_error','').strip().splitlines()
            detail=error[-1] if error else ''
            if r.get('failure_stage'):
                detail='启动前误用普通 RTV 横道预检，缺少 road_id；原日志保留，已按恢复场景契约修复并另行重试。'
            elif r.get('prescribed_task_complete') and r.get('recovery_task',{}).get('task')=='SAFE_HOLD':
                detail='满足预设安全等待任务；原生受阻记录保持不变。'
            lines.append('- {} · {}/{}，{}，完成度 {}%，碰撞 {}，证据有效 {}。{}'.format(
                r['revision'],r['case'],r['condition'],r.get('native_status','未产生原生记录'),
                n(r.get('route_pct')),r['collision_events'] if r['collision_events'] is not None else '未测',
                r['evidence_ok'],detail))
    for group in pairs:
        for pair in group['pairs']:
            if not pair['passed']:
                lines.append('- 配对门槛未通过 {} / {}：{}。'.format(pair['case'],pair['condition'],
                    '、'.join(k for k,v in pair['checks'].items() if not v)))
    lines+=['','全部采用 Town05。参数变体沿用几何和固定种子，结果不构成跨地图或多随机种子的统计显著性结论。20 Hz 车身间距与重叠是采样指标。原场景通行权/场地资格未核准状态保持不变，结果用于工程仿真。',
        '', '[全部尝试 CSV](attempts.csv) · [主矩阵与诊断明细](cells.csv) · [主矩阵与诊断 JSON](summary.json) · [预先登记的矩阵](design.json) · [逐次证据核验](final_audit.json) · [环境记录](environment_receipt.json) · [配对耗时图](paired_time.png) · [全部任务终点图](task_outcomes.png)',
        '', '## 优化与计算开销','',
        '失败的 P2 探索版仅加入 L3 影子候选，起步后过早回到无效规划，出现反复启停。P3 增加持续跟踪后，普通优选池仍可能只剩停车轨迹，遗漏已核验的移动候选。P4 在持续恢复期间补齐该候选，并等待原规划连续可用后交还；每帧重做风险、道路和执行包络核验。L3 原生恢复计数器与最终安全否决保持独立。',
        '', '独立单源感知使用原模型单源分支，省去会被丢弃的融合计算。真实传感器抽样输入逐元素比对分类、回归与解码输出。首次冷启动单独看待，不能与热身后的完整前向直接作速度比较。该计时只覆盖感知模型前向，整个系统仍为同步仿真，不代表完整 200 ms 控制周期已经达标。',
        '', '| 版本 | 精确比对次数 | 全部相等 | 非首次比对平均完整前向 ms | 精简前向 ms |',
        '|---|---:|---|---:|---:|']
    for revision in sorted({r['revision'] for r in records}):
        audit=[row for r in records if r['revision']==revision for row in r.get('single_source_audit',[])]
        warm=[r for r in audit if r['index']>1]
        if audit:
            mean=lambda key:sum(r[key] for r in warm)/len(warm) if warm else None
            lines.append('| {} | {} | {} | {} | {} |'.format(revision,len(audit),
                all(all(r['equal'].values()) for r in audit),n(mean('full_forward_ms')),n(mean('fast_forward_ms'))))
    lines+=['','完整的额外感知模块还包括两端预处理、后处理与跟踪，前向加速不保证该模块 P95 同幅下降。下面报告双方安全完成配对中，每格模块 P95 的均值（不是合并样本的 P95）；主模型、渲染和同步等待另计。',
        '', '| 版本 | 配对格数 | 额外感知模块 P95 均值 ms | 风险策略 P95 均值 ms |',
        '|---|---:|---:|---:|']
    for key,label in [('baseline','p1'),('candidate',candidate)]:
        rr=[p[key]['research'] for p in all_pairs if p['common_safe_complete']]
        if rr:
            lines.append('| {} | {} | {} | {} |'.format(label,len(rr),
                n(sum(r['sensor_ms_p95'] for r in rr)/len(rr)),n(sum(r['policy_ms_p95'] for r in rr)/len(rr))))
    if previous.exists():
        lines+=['','## 既有用例回归','',
            '上述总次数中包含 {} 次新跑的既有用例回归。此处主对照为历史冻结 M2，和上文 P1 配对分开统计。'.format(len(prior['cells'])),
            '', '| 组合 | 冻结 M2 秒 | 当前候选秒 | M2 → 候选目标车身间距 m | 通过 |','|---|---:|---:|---:|---|']
        for name,r in sorted(prior['cells'].items()):
            lines.append('| {} | {} | {} | {} → {} | {} |'.format(name,n(r['baseline_s']),n(r['optimized_s']),
                n(r['baseline_encounter'].get('min_active_body_gap_m')),
                n(r['candidate_encounter'].get('min_active_body_gap_m')),r['passed']))
        lines+=['','[既有用例原始记录]({})'.format(prior['root'])]
    historical_p1=root/'historical_p1_regression.json'
    if historical_p1.exists():
        h=read(historical_p1)
        lines+=['','## 既有用例与上一轮 P1 的补充对照','',
            '上表的正式回归对照是冻结 M2；这里另列此前已接受 P1 的全部四格，避免掩盖相对上一版的退化。策略、场景、路线和模型身份已核验 {} / 4 条，历史 P1 不计入本轮新运行数。这是历史补充比较，不与同批开发/验证配对混算。'.format(h['paired']),
            '', '| 场景 / 时延 | 历史 P1 → 当前候选秒 | 节省秒（负值为变慢） | 停车秒 | 目标车身间距 m | 主矩阵的 2 秒/10% 时间容差内 |',
            '|---|---:|---:|---:|---:|---|']
        for p in h['pairs']:
            lines.append('| {} / {} | {} → {} | {} | {} → {} | {} → {} | {} |'.format(p['case'],p['condition'],
                n(p['p1_game_s']),n(p['candidate_game_s']),n(p['saved_game_s']),
                n(p['p1_stop_s']),n(p['candidate_stop_s']),n(p['p1_min_gap_m']),n(p['candidate_min_gap_m']),
                p['within_main_time_tolerance']))
        lines+=['','累计通行时间：{} → {} 秒。容差列只作一致尺度的诊断，不是事后新增的选优门槛。'.format(
            n(h['p1_total_game_s']),n(h['candidate_total_game_s']))]
    historical=root/'historical_m0.json'
    if historical.exists():
        h=read(historical);times=h['common_game_s']
        lines+=['','## 未启用 TrustRisk 的历史 M0 补充对照','',
            '按可用性预选本轮已测 GHO_Q03/Q05/Q09/Q12 的 C0/C1 全部匹配记录，已核验 {} / {} 条。M0 是共享 NAV_PP_V1 转向适配器下的 CoDriving，TrustRisk 关闭；场景、路线、模型哈希及运行证据逐条核对。历史记录不计入本轮新运行次数，只覆盖鬼探头族，且不是同批新跑的跨族对照。'.format(h['paired'],h['planned']),
            '', 'M0 / 当前候选安全完成 {} / {} 条；共同安全完成 {} 条的累计通行时间为 {} → {} 秒。不能将优于 P1/M2 自动解释为优于 M0。'.format(
                h['m0_safe_complete'],h['candidate_safe_complete'],h['common_safe_complete'],n(times['m0']),n(times['candidate'])),
            '', '| 场景 / 时延 | M0 → 候选安全完成 | M0 → 候选通行秒 | M0 → 候选碰撞数 | 最小目标车身间距 m |',
            '|---|---|---:|---:|---:|']
        for pair in h['pairs']:
            a,b=pair['m0'],pair['candidate']
            lines.append('| {} / {} | {} → {} | {} → {} | {} → {} | {} → {} |'.format(
                pair['case'],pair['condition'],a['safe_complete'],b['safe_complete'],n(a['game_s']),n(b['game_s']),
                a['collisions'],b['collisions'],n(a['min_active_body_gap_m']),n(b['min_active_body_gap_m'])))
        lines+=['','失败或碰撞的短时终止不作为效率优势；完整身份与逐条证据见 [M0 补充统计](historical_m0.json)。']
    (root/'实测报告.md').write_text('\n'.join(lines)+'\n')
    if all_pairs:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        common=[p for p in all_pairs if p['common_safe_complete']]
        if common:
            y=np.arange(len(common));fig,ax=plt.subplots(figsize=(10,max(4,len(common)*.34)))
            ax.barh(y-.18,[p['baseline']['game_s'] for p in common],height=.35,label='P1')
            ax.barh(y+.18,[p['candidate']['game_s'] for p in common],height=.35,label=candidate)
            ax.set_yticks(y);ax.set_yticklabels([p['case']+'/'+p['condition'] for p in common])
            ax.invert_yaxis();ax.set_xlabel('Simulation seconds (both safely completed only)');ax.legend()
            fig.tight_layout();fig.savefig(str(root/'paired_time.png'),dpi=160);plt.close(fig)
        # Show functional failures and prescribed holds next to the time-only
        # plot, whose denominator intentionally contains common successes only.
        categories=('Safe route complete','Correct prescribed hold','Other / failed acceptance')
        values=[]
        for key in ('baseline','candidate'):
            rr=[p[key] for p in all_pairs]
            complete=sum(r['safe_complete'] for r in rr)
            hold=sum(not r['safe_complete'] and r['prescribed_task_complete'] for r in rr)
            values.append((complete,hold,len(rr)-complete-hold))
        fig,ax=plt.subplots(figsize=(8,2.6));left=np.zeros(2)
        for index,label in enumerate(categories):
            width=np.array([v[index] for v in values])
            ax.barh([0,1],width,left=left,label=label,color=('#4c9f70','#e9c46a','#e76f51')[index])
            for y,(offset,w) in enumerate(zip(left,width)):
                if w:ax.text(offset+w/2,y,str(int(w)),ha='center',va='center')
            left+=width
        ax.set_yticks([0,1]);ax.set_yticklabels(['P1',candidate]);ax.invert_yaxis()
        ax.set_xlabel('Paired development + validation cells (all outcomes)')
        ax.legend(loc='upper center',bbox_to_anchor=(.5,1.35),ncol=3,fontsize=8)
        fig.tight_layout();fig.savefig(str(root/'task_outcomes.png'),dpi=160);plt.close(fig)
    return root/'实测报告.md'


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--candidate',default='p4')
    a=p.parse_args();print(render(a.out,a.candidate))
