"""Whole-round outcomes and driving fluidity, including every failed trial."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from round_runner import read, save, now, methods, denominator, LABELS, summarize, selected_folder, passing


def jsonlines(path, keep=None):
    if not path.is_file():
        return []
    result = []
    with path.open() as stream:
        for line in stream:
            try:
                row = json.loads(line)
                result.append(row if keep is None else (keep(row) if callable(keep) else {k:row[k] for k in keep if k in row}))
            except ValueError:
                pass  # A live writer may still be appending the final line.
    return result


def field_summary(row):
    value = {k:row[k] for k in ('field_built','plan_ms','gate','error') if k in row}
    selected = next((c for c in row.get('candidates',[]) if c.get('gate')=='accepted'),None)
    value['speed'] = selected.get('speed') if selected else row.get('speed')
    return value


def metrics(folder):
    hud = [r for r in jsonlines(folder/'decision_hud.jsonl', ('level','speed_mps','trustrisk_enabled')) if r.get('level') is not None or r.get('trustrisk_enabled') is False]
    levels = Counter(r['level'] for r in hud)
    speeds = np.asarray([r['speed_mps'] for r in hud])
    moving = np.flatnonzero(speeds > .3)
    first_move = int(moving[0]) if len(moving) else len(speeds)
    stops, current = [], 0
    for speed in speeds[first_move:]:
        if speed < .1:
            current += 1
        elif current:
            stops.append(current*.05); current = 0
    if current:
        stops.append(current*.05)
    # Report derivatives at the actual controller's nominal 0.2s cadence.
    sampled = speeds[::4]
    acceleration = np.diff(sampled)/.2
    jerk = np.diff(acceleration)/.2
    transition = jsonlines(folder/'level_transitions.jsonl')
    l3_entries = sum(r['level'] == 3 and (i == 0 or hud[i-1]['level'] != 3)
                     for i, r in enumerate(hud))
    premature = sum(r['level'] == 0 and transition[i-1]['level'] == 2 and
                   not r.get('interaction_episode',{}).get('resolved',False)
                   for i, r in enumerate(transition) if i)
    controls = jsonlines(folder/'M2_C0_speed_audit.jsonl', ('decision','returned_control'))
    full_l0 = sum(r.get('decision',{}).get('level') == 0 and
                  r['returned_control']['brake'] >= .95 for r in controls)
    planning = jsonlines(folder/'field_frames.jsonl', field_summary)
    fields = [r for r in planning if r.get('field_built')]
    plan_ms = [r['plan_ms'] for r in planning if r.get('plan_ms',0)>0]
    errors = Counter(r.get('error') for r in fields if r.get('error'))
    selected = [r for r in fields if r.get('gate') == 'selected']
    low_targets = sum(float(r['speed']) < 1. for r in selected if r.get('speed') is not None)
    return dict(observed_s=len(hud)*.05, stopped_s=float((speeds < .1).sum())*.05,
        stopped_after_first_motion_s=sum(stops), stop_segments_s=stops,
        longest_stop_s=max(stops) if stops else 0.,
        mean_speed_mps=float(speeds.mean()) if len(speeds) else None,
        level_seconds={str(k):v*.05 for k,v in levels.items()}, l3_entries=l3_entries,
        l2_exit_before_observed_resolution=premature, l0_full_brake_decisions=full_l0,
        acceleration_abs_p95=float(np.percentile(abs(acceleration),95)) if len(acceleration) else None,
        jerk_abs_p95=float(np.percentile(abs(jerk),95)) if len(jerk) else None,
        active_field_decisions=len(fields), selected_field_decisions=len(selected),
        target_below_1mps_decisions=low_targets, planning_errors=dict(errors),
        planning_ms=dict(median=float(np.median(plan_ms)),p95=float(np.percentile(plan_ms,95)),
                         maximum=float(max(plan_ms))) if plan_ms else None)


def analyze(campaign):
    campaign = Path(campaign).resolve()
    report = summarize(campaign)
    rows, paired = [], []
    for job in read(campaign/'plan.json'):
        arms = {}
        for method in methods(campaign):
            folder = selected_folder(campaign,job['case'],method)
            result = read(folder/'result.json')
            if result is None:
                continue
            from collision_review import review
            collision_annotation=review(folder,result)
            traffic_infractions = {}
            for native in result.get('native_records', []):
                for kind, events in native.get('infractions', {}).items():
                    if events and kind not in ('collisions_layout', 'collisions_vehicle',
                                              'collisions_pedestrian', 'vehicle_blocked', 'route_timeout'):
                        traffic_infractions.setdefault(kind, []).extend(events)
            row = dict(case=job['case'], kind=job['kind'], method=method,
                native_status=result.get('native_status'), collision_count=result.get('collision_count'),
                safe_complete=passing(result), arrival_success=bool(result.get('arrival_success',result.get('safe_complete_interaction'))), metrics=metrics(folder),
                video_complete=read(folder/'video_quality.json',{}).get('ok',False),
                traffic_infractions=traffic_infractions,
                zero_collision_arrival_without_recorded_traffic_infraction=bool(passing(result) and not traffic_infractions),
                collision_responsibility=collision_annotation['responsibility_counts'])
            rows.append(row); arms[method] = row
        if 'M2' in arms and 'P26' in arms:
            both_safe = all(arm['safe_complete'] for arm in arms.values())
            comparison = dict(case=job['case'],both_safe_complete=both_safe,
                M2=arms['M2'], P26=arms['P26'])
            if both_safe:
                comparison['stopped_seconds_change'] = arms['P26']['metrics']['stopped_s']-arms['M2']['metrics']['stopped_s']
                comparison['L3_seconds_change'] = (arms['P26']['metrics']['level_seconds'].get('3',0)-
                    arms['M2']['metrics']['level_seconds'].get('3',0))
            paired.append(comparison)
        for reference_method in ('MPPI_NO_FIELD','V2X_ORIGINAL'):
            if 'P26' not in arms or reference_method not in arms:continue
            field,other=arms['P26'],arms[reference_method]
            both=field['safe_complete'] and other['safe_complete']
            comparison=dict(case=job['case'],reference_method=reference_method,
                P26=field,reference=other,both_safe_complete=both,
                scope='Method-package comparison; original policy and L0 planner differ')
            if both:
                comparison['stopped_seconds_change']=field['metrics']['stopped_s']-other['metrics']['stopped_s']
                comparison['L3_seconds_change']=field['metrics']['level_seconds'].get('3',0)-other['metrics']['level_seconds'].get('3',0)
            paired.append(comparison)
    comparison = dict(round=campaign.name,updated_at=now(),fixed_denominator=denominator(campaign),
        totals=report['totals'], paired=paired, results=rows,
        interpretation='Fluidity gains are compared only when both arms actually complete safely; all failures remain in the configured fixed denominator.')
    save(campaign/'comparison.json',comparison)
    lines = ['# 本轮结果对照', '', '固定分母：{}次。安全完整通过采用零碰撞到达口径，交互完成与交通违规另列；首次与重测结果可追溯。'.format(denominator(campaign)), '',
             '|场景|方法|原生结果|碰撞|零碰撞到达|停车(s)|L3(s)|规划中位(ms)|完整录像|',
             '|---|---|---|---|---|---|---|---|---|']
    for row in rows:
        m = row['metrics']; latency = m['planning_ms']
        lines.append('|{}|{}|{}|{}|{}|{:.2f}|{:.2f}|{}|{}|'.format(
            row['kind'], LABELS[row['method']], row['native_status'], row['collision_count'],
            '是' if row['safe_complete'] else '否', m['stopped_s'],m['level_seconds'].get('3',0),
            '{:.1f}'.format(latency['median']) if latency else '—', '是' if row['video_complete'] else '否'))
    lines += ['', '停车包含起步阶段，另在JSON中报告首次运动后的停车段、L0满刹次数、加速度与jerk。',
              read(campaign/'round.json',{}).get('comparison_description','方法配置见本轮记录。'), '']
    flagged = [row for row in rows if row['traffic_infractions']]
    if flagged:
        lines += ['交通违规记录（零碰撞到达不等于无违规）：', '']
        for row in flagged:
            for kind, events in row['traffic_infractions'].items():
                lines.append('- {} / {} / {}：{}'.format(row['kind'], row['method'], kind, '；'.join(map(str, events))))
        lines.append('')
    (campaign/'comparison.md').write_text('\n'.join(lines))
    return comparison


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('campaign',type=Path)
    p.add_argument('--watch',action='store_true')
    args = p.parse_args()
    previous = None
    while True:
        count = sum((selected_folder(args.campaign,j['case'],m)/'result.json').exists() for j in read(args.campaign/'plan.json') for m in methods(args.campaign))
        retry_count = len(list(args.campaign.glob('*/*/attempt_2/result.json')))
        state = read(args.campaign/'state.json',{})
        pipeline = read(args.campaign/'video_pipeline_state.json',{})
        videos = sum(read(p,{}).get('ok',False) for p in args.campaign.glob('*/*/attempt_1/video_quality.json'))
        marker = (count,retry_count,videos,state.get('stage'),pipeline.get('stage'))
        if marker != previous:
            result = analyze(args.campaign)
            print(json.dumps(dict(round=result['round'],results=len(result['results']),totals=result['totals']),ensure_ascii=False),flush=True)
            previous = marker
        finished = count == denominator(args.campaign) or state.get('stage') in ('CRITICAL_STOPPED','PAUSED','GPU_FAULT_STOPPED')
        media_finished = pipeline.get('stage') in ('PIPELINE_FINISHED','GPU_FAULT_STOPPED')
        if not args.watch or (finished and media_finished):
            break
        time.sleep(10)
