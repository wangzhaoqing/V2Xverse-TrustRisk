"""Registered physical-instance aggregation plus explicit missing-value sensitivity."""
import collections,random,statistics
from artifact_io import read,write
FAMILIES=['GHO','ULT','IVI','CUT','RTV'];METHODS=['M0','M1','M2','O_CV']

def quantile(values,p):
    v=sorted(values);x=(len(v)-1)*p;i=int(x);u=x-i
    return v[i]*(1-u)+v[min(i+1,len(v)-1)]*u

def metric(record,name):
    if record is None:return None
    if name=='collision':return int(record['endpoint']['collision'])
    if name=='safe_event_completion':return int(record['completion']['safe_event_completed'])
    return float(record['completion']['total_stopped_s'])

def aggregate(matrix,records,unresolved):
    result=[]
    for family in ['ALL']+FAMILIES:
        for condition in ['ALL','C0','C1']:
            for method in METHODS:
                jobs=[j for j in matrix if j['method']==method and (family=='ALL' or j['family']==family) and (condition=='ALL' or j['condition']==condition)]
                valid=[records[j['job_id']] for j in jobs if j['job_id'] in records];unknown=[j for j in jobs if j['job_id'] in unresolved]
                collision=sum(v['endpoint']['collision'] is True for v in valid);safe=sum(v['completion']['safe_event_completed'] for v in valid)
                result.append(dict(family=family,condition=condition,method=method,planned=len(jobs),valid=len(valid),unresolved=len(unknown),
                    collision=collision,safe_event_completion=safe,route_completed=sum(v['endpoint']['route_completed'] for v in valid),
                    blocked=sum(v['endpoint']['blocked'] for v in valid),timeout=sum(v['endpoint']['timed_out'] for v in valid),
                    collision_rate_valid=collision/len(valid) if valid else None,
                    safe_completion_rate_valid=safe/len(valid) if valid else None,
                    planned_collision_fraction_bounds=[collision/len(jobs),(collision+len(unknown))/len(jobs)] if jobs else None,
                    planned_safe_completion_fraction_bounds=[safe/len(jobs),(safe+len(unknown))/len(jobs)] if jobs else None,
                    mean_total_stopped_s=statistics.mean(v['completion']['total_stopped_s'] for v in valid) if valid else None,
                    median_total_stopped_s=statistics.median(v['completion']['total_stopped_s'] for v in valid) if valid else None,
                    stop_time_scope='Valid runs including failures, total stopping, not needless stopping; outcomes remain separate'))
    return result

def paired_sensitivity(matrix,records,replicates=2000,seed=20261020):
    # Each draw resamples physical instances within family, preserving both
    # conditions and methods. Unknown binary values remain [0,1] bounds.
    by={(j['candidate_id'],j['method'],j['condition']):records.get(j['job_id']) for j in matrix}
    families={f:sorted({j['candidate_id'] for j in matrix if j['family']==f}) for f in FAMILIES}
    rng=random.Random(seed);draws=[{f:[rng.choice(families[f]) for _ in families[f]] for f in FAMILIES} for _ in range(replicates)]
    results=[]
    for comparator in ['M0','M1']:
        for condition in ['C0','C1']:
            for name in ['collision','safe_event_completion']:
                def difference(cid):
                    a=metric(by[(cid,'M2',condition)],name);b=metric(by[(cid,comparator,condition)],name)
                    al,ah=(0.,1.) if a is None else (a,a);bl,bh=(0.,1.) if b is None else (b,b)
                    return al-bh,ah-bl
                def mean_bounds(draw):
                    pairs=[[difference(cid) for cid in draw[f]] for f in FAMILIES]
                    return [sum(sum(v[k] for v in group)/len(group) for group in pairs)/len(FAMILIES) for k in [0,1]]
                point=mean_bounds(families);boots=[mean_bounds(draw) for draw in draws]
                missing=sum(by[(cid,m,condition)] is None for group in families.values() for cid in group for m in ['M2',comparator])
                results.append(dict(method='M2',comparator=comparator,condition=condition,metric=name,
                    family_macro_difference_bounds=point,
                    paired_bootstrap_sensitivity_envelope_95=[quantile([v[0] for v in boots],.025),quantile([v[1] for v in boots],.975)],
                    missing_values_in_comparison=missing,physical_instances=sum(len(v) for v in families.values()),replicates=replicates,seed=seed,
                    scope='Conditional frozen-layout sensitivity; bounded unknown endpoints are not filled in the data. No completed400/400-valid or zero-population-risk claim. No post-hoc stopping or threshold selection.'))
    return results

def family_macro(grouped):
    result=[]
    for condition in ['ALL','C0','C1']:
        for method in METHODS:
            families=[r for r in grouped if r['family'] in FAMILIES and r['condition']==condition and r['method']==method]
            result.append(dict(method=method,condition=condition,family_count=len(families),
                collision_rate_valid_family_macro=statistics.mean(r['collision_rate_valid'] for r in families),
                safe_completion_rate_valid_family_macro=statistics.mean(r['safe_completion_rate_valid'] for r in families),
                planned_collision_fraction_family_macro_bounds=[statistics.mean(r['planned_collision_fraction_bounds'][k] for r in families) for k in [0,1]],
                planned_safe_completion_fraction_family_macro_bounds=[statistics.mean(r['planned_safe_completion_fraction_bounds'][k] for r in families) for k in [0,1]],
                mean_total_stopped_s_family_macro=statistics.mean(r['mean_total_stopped_s'] for r in families),
                scope='Each family receives equal weight; valid-denominator means remain conditional on observed endpoints. Planned bounds preserve unknown values.'))
    return result

def analyse(matrix,records,unresolved,out):
    from pathlib import Path
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if set(records)&set(unresolved) or len(records)+len(unresolved)!=len(matrix):raise ValueError('Expected a fully attempted matrix with explicit unknowns')
    grouped=aggregate(matrix,records,unresolved);sensitivity=paired_sensitivity(matrix,records)
    write(out/'METHOD_FAMILY_CONDITION_TABLES.json',grouped);write(out/'FIVE_FAMILY_MACRO.json',family_macro(grouped));write(out/'PAIRED_SENSITIVITY.json',sensitivity)
    held=[j for j in matrix if j.get('held_out_layout')]
    write(out/'HELDOUT_LAYOUT_RESULTS.json',[dict(job=j,result=records.get(j['job_id']),unresolved=unresolved.get(j['job_id'])) for j in held])
    summary=[v for v in grouped if v['family']=='ALL' and v['condition']=='ALL']
    lines=['# 冻结主矩阵统计（原始缺失终点保留）','',
        '400格已尝试，399有效、1未决，49个物理实例具备四方法×C0/C1完整配对。该未决格未填零，原399个有效结果不因成败删除。','',
        '| 方法 | 有效/计划 | 已确认碰撞 | 安全事件完成 | 阻塞 | 平均总停车秒 |',
        '|---|---:|---:|---:|---:|---:|']
    for v in summary:lines.append('| %s | %s/%s | %s | %s | %s | %.2f |'%(v['method'],v['valid'],v['planned'],v['collision'],v['safe_event_completion'],v['blocked'],v['mean_total_stopped_s']))
    lines+=['','表格为原始分子/分母；预注册的五家族等权宏平均另见FIVE_FAMILY_MACRO.json，逐类分母另见METHOD_FAMILY_CONDITION_TABLES.json。',
        'M0另有1个主终点未决。M2的0/100是本冻结样本中观察到零次碰撞，不是总体零风险保证。路线完成与安全事件完成分别保留。',
        'M2安全事件完成99/100，M1为94/100；M2平均总停车更长（约7.42秒对4.04秒），不能据主表声称停车更少或总体效率更高。总停车不等同无谓停车。',
        'Oracle是当前GT+CV参考，不计入可部署感知方法排名，也不预设为理论上界。',
        '差异敏感性按家族内物理实例配对重采样2000次、seed20261020，保留C0/C1及方法相关性；含未决的比较报告范围和保守区间包络，不将缺失值写回为0/1。区间条件于这些冻结布局，不代表布局总体泛化，也不替代完整终点要求。',
        '当前全局inference_comparison_ready仍为false；敏感性结果不是将399+1改称400有效。M1/M2没有基于正式结果重新调参。','',
        '下一项机制消融仅移除已存在的REC_CAND_V5附加候选器，原有决策器其它恢复/绕行行为保留；其贡献必须由成对新实验验证，不能由此主表直接归因。']
    (out/'MAIN_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    return dict(planned=len(matrix),valid=len(records),unresolved=len(unresolved),methods=summary)
