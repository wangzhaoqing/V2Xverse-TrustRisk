"""Summarize the complete predeclared targeted regression, using standard library only.

Nothing is written until every declared condition and every receipt check passes.
Run this script without arguments after all seven trials have completed.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
REVISION = 'r20a'
SUMMARY_KEYS = (
    'native_status', 'route_pct', 'game_s', 'stationary_after_staging_s',
    'longest_stop_s', 'field_selected', 'safe', 'task_complete',
)
SCOPE = (
    '本报告为6个已见实例、7个条件的定向开发与回归，包含1个开发条件和6个回归条件；'
    '不是独立的新验证，不能替代此前r19的46条件评测。对照为已验收r19，候选为r20a。'
    '改善仅据仿真通行时间与停车时间判定；未统一测量路径长度、曲率、横向加速度或jerk，'
    '不声称轨迹更短或更平滑。目标场景墙钟耗时增加，不能声称实际运行提速。'
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    require(path.is_file(), '缺少必需证据：' + str(path))
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite_number(value, label):
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0, '无效的非负指标：' + label)
    return float(value)


def safe_complete(measurement):
    return (measurement.get('evidence_ok') is True
            and measurement.get('safe') is True
            and measurement.get('task_complete') is True)


def full_route(measurement):
    return (safe_complete(measurement)
            and measurement.get('native_status') == 'Completed'
            and finite_number(measurement.get('route_pct'), 'route_pct') >= 99.99)


def safe_hold(measurement):
    task = measurement.get('task') or {}
    return (safe_complete(measurement) and not full_route(measurement)
            and task.get('task') == 'SAFE_HOLD'
            and task.get('prescribed_task_completed') is True
            and task.get('safe_hold_completed') is True)


def offroad_frames(measurement):
    records = measurement.get('physical_offroad')
    require(isinstance(records, list), '缺少逐点车身道路审计记录')
    # Several corners can fail in one frame. Count the physical frame once.
    return len({record['frame'] for record in records})


def collision_counts(measurement):
    counts = measurement.get('collisions')
    require(isinstance(counts, dict) and counts, '缺少碰撞分类统计')
    result = {}
    for kind, count in counts.items():
        value = finite_number(count, 'collisions/' + kind)
        require(value.is_integer(), '碰撞次数必须为整数')
        result[kind] = int(value)
    return result


def metrics(measurement):
    for name in ('game_s', 'wall_s', 'stationary_after_staging_s', 'longest_stop_s'):
        finite_number(measurement.get(name), name)
    collisions = collision_counts(measurement)
    offroad = offroad_frames(measurement)
    complete = safe_complete(measurement)
    route = full_route(measurement)
    hold = safe_hold(measurement)
    require(not complete or route or hold, '成功任务既非完整通行也非规定安全等待')
    require(not measurement.get('safe') or (sum(collisions.values()) == 0 and offroad == 0),
            'safe标记与实际碰撞/道路记录矛盾')
    return dict(task_complete=complete, safe_full_route=route, prescribed_safe_hold=hold,
                native_status=measurement['native_status'], route_pct=measurement['route_pct'],
                game_s=measurement['game_s'], wall_s=measurement['wall_s'],
                stationary_s=measurement['stationary_after_staging_s'],
                longest_stop_s=measurement['longest_stop_s'],
                collisions=collisions, collision_total=sum(collisions.values()),
                physical_offroad_frames=offroad)


def aggregate(records, arm):
    items = [row[arm] for row in records]
    kinds = sorted({kind for item in items for kind in item['collisions']})
    return dict(attempted=len(items),
                safe_task_complete=sum(item['task_complete'] for item in items),
                safe_full_route=sum(item['safe_full_route'] for item in items),
                prescribed_safe_hold=sum(item['prescribed_safe_hold'] for item in items),
                collision_total=sum(item['collision_total'] for item in items),
                collided_conditions=sum(item['collision_total'] > 0 for item in items),
                collisions_by_type={kind:sum(item['collisions'].get(kind, 0) for item in items)
                                    for kind in kinds},
                physical_offroad_frames=sum(item['physical_offroad_frames'] for item in items),
                offroad_conditions=sum(item['physical_offroad_frames'] > 0 for item in items))


def paired_metrics(records):
    pairs = [row for row in records if row['baseline']['safe_full_route']
             and row['candidate']['safe_full_route']]
    require(pairs, '没有可比较的双方安全完整通行配对')
    result = dict(pair_count=len(pairs),
                  conditions=[dict(case=row['case'], condition=row['condition']) for row in pairs])
    for arm in ('baseline', 'candidate'):
        result[arm] = dict(game_s=sum(row[arm]['game_s'] for row in pairs),
                           stationary_s=sum(row[arm]['stationary_s'] for row in pairs),
                           longest_stop_s=max(row[arm]['longest_stop_s'] for row in pairs))
    result['delta'] = {
        name:dict(absolute=result['candidate'][name]-result['baseline'][name],
                  percent=100.*(result['candidate'][name]/result['baseline'][name]-1.)
                  if result['baseline'][name] else None)
        for name in ('game_s', 'stationary_s', 'longest_stop_s')}
    return result


def evidence_row(case, condition, split):
    trial = HERE/'trials'/REVISION/case/condition
    comparison_file = trial/'comparison.json'
    comparison = load(comparison_file)
    checks = comparison.get('checks')
    require(isinstance(checks, dict) and checks and all(value is True for value in checks.values()),
            '条件缺失检查或存在未通过检查：{}/{}'.format(case, condition))
    baseline_file = Path(comparison['baseline_folder'])/'measurement.json'
    candidate_file = trial/'run/measurement.json'
    require(digest(baseline_file) == comparison.get('baseline_measurement_sha256'),
            '旧版基线measurement哈希不一致：{}/{}'.format(case, condition))
    baseline, candidate = load(baseline_file), load(candidate_file)
    for label, measurement in (('baseline', baseline), ('candidate', candidate)):
        require(measurement.get('case') == case and measurement.get('condition') == condition,
                '测量的场景/条件不匹配：{}/{}/{}'.format(case, condition, label))
        require({name:measurement.get(name) for name in SUMMARY_KEYS} == comparison.get(label),
                'comparison摘要与measurement不一致：{}/{}/{}'.format(case, condition, label))
    require(candidate.get('revision') == REVISION, '候选版本不是r20a')
    require(candidate.get('collisions') == comparison.get('collisions'), '候选碰撞回执不一致')
    require(len(candidate.get('physical_offroad', [])) == comparison.get('physical_offroad_frames'),
            '候选逐点越界回执不一致')
    old, new = metrics(baseline), metrics(candidate)
    require(new['task_complete'] and new['collision_total'] == 0
            and new['physical_offroad_frames'] == 0, '候选存在安全/任务失败')
    return dict(case=case, condition=condition, split=split,
                baseline=old, candidate=new, checks=checks,
                evidence=dict(comparison=dict(path=str(comparison_file),sha256=digest(comparison_file)),
                              baseline_measurement=dict(path=str(baseline_file),sha256=digest(baseline_file)),
                              candidate_measurement=dict(path=str(candidate_file),sha256=digest(candidate_file))))


def display_outcome(item):
    if item['safe_full_route']:
        return '安全完整通行'
    if item['prescribed_safe_hold']:
        return '规定安全等待'
    return '未完成'


def markdown(report):
    old, new = report['baseline'], report['candidate']
    paired = report['both_safe_full_route_pairs']
    target = report['target']
    lines = [
        '# TrustRisk 冲突区等待优化：定向回归结果', '',
        '预定的1个开发条件和6个回归条件全部完成，各条件回执检查全部通过。', '',
        SCOPE, '',
        '| 全部预定条件 | 旧r19 | r20a |',
        '| --- | ---: | ---: |',
        '| 安全完成规定任务 | {}/7 | {}/7 |'.format(old['safe_task_complete'],new['safe_task_complete']),
        '| 其中安全完整通行 | {} | {} |'.format(old['safe_full_route'],new['safe_full_route']),
        '| 其中规定安全等待 | {} | {} |'.format(old['prescribed_safe_hold'],new['prescribed_safe_hold']),
        '| 碰撞次数 | {} | {} |'.format(old['collision_total'],new['collision_total']),
        '| 实际车身越界帧 | {} | {} |'.format(old['physical_offroad_frames'],new['physical_offroad_frames']),
        '',
        '以下效率指标仅比较双方均安全完整通行的{}个配对，规定等待不计作通行失败，也不混入通行耗时。'.format(paired['pair_count']),
        '', '| 双方安全完整通行配对 | 旧r19 | r20a | 变化 |', '| --- | ---: | ---: | ---: |',
    ]
    for name, label in (('game_s','累计仿真通行时间/s'),
                        ('stationary_s','累计静止时间/s'),
                        ('longest_stop_s','配对中最长一次停车/s')):
        delta = paired['delta'][name]
        change = '{:+.2f}%'.format(delta['percent']) if delta['percent'] is not None else '—'
        lines.append('| {} | {:.2f} | {:.2f} | {} |'.format(label,paired['baseline'][name],paired['candidate'][name],change))
    lines.extend([
        '', '## 目标场景 GHO_Q09/C1', '',
        '| 指标 | 旧r19 | r20a |', '| --- | ---: | ---: |',
        '| 累计静止时间/s | {:.2f} | {:.2f} |'.format(target['baseline']['stationary_s'],target['candidate']['stationary_s']),
        '| 最长一次停车/s | {:.2f} | {:.2f} |'.format(target['baseline']['longest_stop_s'],target['candidate']['longest_stop_s']),
        '| 仿真全程通行时间/s | {:.2f} | {:.2f} |'.format(target['baseline']['game_s'],target['candidate']['game_s']),
        '| 实际墙钟耗时/s | {:.2f} | {:.2f} |'.format(target['baseline']['wall_s'],target['candidate']['wall_s']),
        '',
        '目标场景累计静止10.65→7.25个仿真秒，最长停车3.80→1.40秒；实际墙钟耗时355.41→416.85秒，增加约{:.2f}%。'.format(target['wall_change_percent']),
        '因此本次改善是仿真中的等待和启停表现，不能声称程序运行提速。单次墙钟比较也不能单独归因为算法计算开销。',
        '', '## 逐条件对照', '',
        '| 分组 | 场景/条件 | 旧r19结果 | r20a结果 | 仿真时间/s 旧→新 | 累计静止/s 旧→新 | 最长停车/s 旧→新 |',
        '| --- | --- | --- | --- | ---: | ---: | ---: |',
    ])
    for row in report['conditions']:
        a,b = row['baseline'],row['candidate']
        lines.append('| {} | {}/{} | {} | {} | {:.2f}→{:.2f} | {:.2f}→{:.2f} | {:.2f}→{:.2f} |'.format(
            '开发' if row['split']=='development' else '回归',row['case'],row['condition'],
            display_outcome(a),display_outcome(b),a['game_s'],b['game_s'],
            a['stationary_s'],b['stationary_s'],a['longest_stop_s'],b['longest_stop_s']))
    lines.extend([
        '', '规定等待行的仿真时间是固定任务的观测终点时间，不能解释为完整通行时间。逐条件退化也保留在表中。',
        '', '## 证据', '',
        'report.json保存计划、各comparison.json、旧基线measurement与新候选measurement的SHA-256和绝对路径。'
        '每个comparison摘要已与其measurement逐字段核对，基线哈希与原始回执一致。', '',
    ])
    for row in report['conditions']:
        source=row['evidence']['comparison']
        lines.append('- [{}/{} comparison.json]({}) · SHA-256 `{}`'.format(
            row['case'],row['condition'],source['path'],source['sha256']))
    return '\n'.join(lines)+'\n'


def main():
    require(len(sys.argv) == 1, '用法：python make_report.py')
    plan_file = HERE/'plan.json'
    plan = load(plan_file)
    development, regressions = plan.get('development'), plan.get('regressions')
    require(isinstance(development,list) and len(development)==1
            and isinstance(regressions,list) and len(regressions)==6,
            '计划必须包含1个开发条件和6个回归条件')
    declared = [(row['case'],row['condition'],split)
                for split,items in (('development',development),('regression',regressions))
                for row in items]
    require(len({(case,condition) for case,condition,_ in declared})==7,
            '预定条件重复，禁止更换分母')
    require(len({case for case,_,_ in declared})==6, '本报告限于原计划6个实例')
    require(development==[dict(case='GHO_Q09',condition='C1')], '目标开发条件不匹配')
    records = [evidence_row(case,condition,split) for case,condition,split in declared]
    target = records[0]
    a,b = target['baseline'],target['candidate']
    require('{:.2f}'.format(a['wall_s'])=='355.41' and '{:.2f}'.format(b['wall_s'])=='416.85',
            '目标墙钟证据与本轮已保存运行不一致')
    require(abs(a['stationary_s']-10.65)<1e-8 and abs(b['stationary_s']-7.25)<1e-8,
            '目标停车证据与本轮已保存运行不一致')
    require(b['stationary_s']<a['stationary_s'] and b['game_s']<=a['game_s']+.025,
            '目标等待改善不满足预定要求')
    report = dict(schema='TRUSTRISK_TARGETED_WAIT_REPORT_V1',
                  status='TARGETED_REGRESSION_PASSED',scope=SCOPE,
                  baseline_revision='accepted_r19',candidate_revision=REVISION,
                  instances=6,conditions_count=7,development_count=1,regression_count=6,
                  checks=dict(full_declared_matrix=True,all_trial_checks=True,
                              baseline_hashes_verified=True,receipt_measurements_match=True,
                              candidate_safety=True,target_wait_improvement=True),
                  plan=dict(path=str(plan_file),sha256=digest(plan_file)),
                  baseline=aggregate(records,'baseline'),candidate=aggregate(records,'candidate'),
                  both_safe_full_route_pairs=paired_metrics(records),
                  target=dict(case='GHO_Q09',condition='C1',baseline=a,candidate=b,
                              wall_change_percent=100.*(b['wall_s']/a['wall_s']-1.),
                              wallclock_speedup=False),
                  conditions=records)
    json_text = json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    md_text = markdown(report)
    # All missing/failed/evidence checks above precede any output mutation.
    for name,text in (('report.json',json_text),('report.md',md_text)):
        destination = HERE/name
        temporary = HERE/(name+'.tmp')
        temporary.write_text(text,encoding='utf-8')
        os.replace(str(temporary),str(destination))
    print('已生成完整定向回归报告：',HERE/'report.json',HERE/'report.md')


if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError,KeyError,TypeError) as error:
        print('未生成成功报告：'+str(error),file=sys.stderr)
        raise SystemExit(2)
