"""Compare a formally accepted seven-condition revision with archived P12.

Reads existing reports/receipts only. It never launches CARLA, re-runs an
audit, changes a policy/default, or treats missing evidence as acceptance.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
R19=ROOT/'results/field_planning_20261113_r19'
CONTRACT='field_continuous_collision_v1'
REPORT_SCHEMA='PROGRESSIVE_L2_TARGETED_REPORT_V1'
FLOAT_TOL_S=1e-5  # Much smaller than one 0.05 s simulation tick.
SUMMARY=('native_status','route_pct','game_s','wall_s','stationary_after_staging_s',
         'longest_stop_s','field_selected','task_complete','safe')
HOLD=('R2A_F01','C1')
RESPONSE_CONTRACT='held_command_with_previous_throttle_carryover_v1'
PREFIX_MODEL='rear_axle_command_body_prefix_propulsion_carryover_v2'


class EvidenceError(ValueError):
    pass


def require(condition,message):
    if not condition:raise EvidenceError(message)


def number(value,label):
    require(type(value) in (int,float) and math.isfinite(value) and value>=0.,'Invalid '+label)
    return float(value)


def close(a,b):
    return abs(number(a,'comparison number')-number(b,'comparison number'))<=FLOAT_TOL_S


class Sources:
    def __init__(self):self.records={};self.json={}

    def bind(self,path,expected=None):
        path=Path(path).resolve()
        require(path.is_file(),'Missing evidence: '+str(path))
        if str(path) not in self.records:
            raw=path.read_bytes()
            self.records[str(path)]=dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
        result=self.records[str(path)]
        require(expected is None or result['sha256']==expected,'Source SHA-256 mismatch: '+str(path))
        return result

    def load(self,path):
        path=Path(path).resolve();self.bind(path)
        if str(path) not in self.json:
            try:self.json[str(path)]=json.loads(path.read_text())
            except (ValueError,OSError) as error:raise EvidenceError('Invalid JSON '+str(path)+': '+str(error))
        return self.json[str(path)]

    def descriptor(self,descriptor,path):
        require(isinstance(descriptor,dict) and Path(descriptor.get('path','')).resolve()==Path(path).resolve(),
                'Report source path mismatch: '+str(path))
        digest=descriptor.get('sha256')
        require(re.fullmatch(r'[0-9a-f]{64}',str(digest)) is not None,'Missing report source SHA-256: '+str(path))
        return self.bind(path,digest)


def all_checks(record,label):
    checks=record.get('checks')
    require(isinstance(checks,dict) and checks and all(v is True for v in checks.values()),
            'Incomplete or failed checks: '+label)


def declared(sources):
    plan=sources.load(HERE/'plan.json')
    require(plan.get('contract')==CONTRACT and plan.get('baseline')=='r19','Plan identity mismatch')
    cells=[tuple(cell) for split in ('development','regressions') for cell in plan[split]]
    require(len(cells)==len(set(cells))==7 and len({c for c,_ in cells})==6 and HOLD in cells,
            'Expected exactly six instances / seven declared conditions')
    return cells


def outcome(measurement,key):
    require((measurement.get('case'),measurement.get('condition'))==key,'Measurement condition mismatch')
    all_checks(measurement,str(key))
    require(measurement.get('evidence_ok') is True and measurement.get('scene_valid') is True
            and measurement.get('safe') is True and measurement.get('task_complete') is True,
            'Measurement is not audited safe task completion: '+str(key))
    collisions=measurement.get('collisions')
    require(isinstance(collisions,dict) and len(collisions)==3 and all(number(v,'collision')==0. for v in collisions.values()),
            'Collision evidence failed: '+str(key))
    require(measurement.get('physical_offroad')==[] and measurement.get('overlap_frames')==0,
            'Physical road/overlap evidence failed: '+str(key))
    full=(measurement.get('native_status')=='Completed' and number(measurement.get('route_pct'),'route pct')>=100.-1e-6)
    hold=False
    if key==HOLD:
        task=measurement.get('task') or {};formal=measurement.get('formal') or {}
        hold=(task.get('task')=='SAFE_HOLD' and task.get('prescribed_task_completed') is True
              and task.get('safe_hold_completed') is True and task.get('corridor_verified') is True
              and task.get('dangerous_release_observed') is False and formal.get('endpoint_complete') is True)
        require(hold and not full,'R2 must remain a correct prescribed SAFE_HOLD')
    else:require(full,'Declared route did not complete: '+str(key))
    return dict(task_complete=True,safe_full_route=bool(full),prescribed_safe_hold=bool(hold),
        native_status=measurement['native_status'],route_pct=measurement['route_pct'],
        game_s=number(measurement['game_s'],'simulation duration'),
        wall_s=number(measurement['wall_s'],'wall duration'),
        stationary_s=number(measurement['stationary_after_staging_s'],'stationary duration'),
        longest_stop_s=number(measurement['longest_stop_s'],'longest stop'),
        collisions=collisions,collision_total=0,physical_offroad_frames=0)


def policy_identity(revision,sources):
    path=HERE/'policies'/revision/'identity.json';policy=sources.load(path)
    require(isinstance(policy,dict) and len(policy)==(31 if revision=='p12' else 36),'Expected the complete declared frozen policy: '+revision)
    if revision=='p22':
        require({'l2_field/driving_surface.py','l2_field/execution_prefix.py','l2_field/prefix_contact.py','l2_field/control_preview.py','l2_field/route_corridor.py'}<=set(policy),'The P22 whole-body/action-prefix policy is missing')
    for name,digest in policy.items():
        target=(path.parent/name).resolve()
        require(path.parent.resolve() in target.parents and re.fullmatch(r'[0-9a-f]{64}',str(digest)) is not None,
                'Invalid frozen policy member: '+name)
        sources.bind(target,digest)
    return path,policy


def check_report_summary(reported,actual,label):
    require(isinstance(reported,dict),'Missing report outcome: '+label)
    for name,value in actual.items():
        require(name in reported,'Missing report metric '+name+': '+label)
        if type(value) is float:require(close(reported[name],value),'Report measurement mismatch '+name+': '+label)
        else:require(reported[name]==value,'Report measurement mismatch '+name+': '+label)


def carryover_evidence(measurement, manifest, policy):
    checks = measurement['checks']
    progressive = measurement.get('progressive') or {}
    prefix = progressive.get('execution_prefix_summary') or {}
    observed = progressive.get('prior_execution_prefix_hull') or {}
    require(manifest.get('longitudinal_response_contract') == RESPONSE_CONTRACT
            and prefix.get('longitudinal_response_contract') == RESPONSE_CONTRACT
            and prefix.get('model_contract') == PREFIX_MODEL
            and prefix.get('source_pinned') is True
            and prefix.get('source_sha256', {}).get('l2_field/execution_prefix.py') ==
                policy['l2_field/execution_prefix.py']
            and checks.get('execution_prefix_rebuilt') is True
            and checks.get('prior_execution_prefix_hull') is True,
            'P22 previous-throttle prefix or independent observed response proof missing')
    require(prefix.get('node_dt_s') == .005 and prefix.get('horizon_s') == .2
            and prefix.get('fixed_residual_endpoint_error_m') == .04
            and prefix.get('parameter_domain_guarantee') is False
            and prefix.get('dynamics_guarantee') is False
            and observed.get('required') is True and observed.get('violations') == []
            and observed.get('sampling_clock_s') == .05
            and observed.get('numeric_allowance_m') == .001
            and 0 <= number(observed.get('maximum_outside_m'), 'prefix outside') <= .001,
            'P22 prefix envelope, sampling clock or numerical tolerance changed')
    counts = prefix.get('branch_count_histogram')
    require('branches' in prefix and prefix['branches'] is None
            and isinstance(counts, dict) and set(counts) <= {'30', '40'}
            and all(type(n) is int and n >= 0 for n in counts.values()),
            'Invalid P22 independently rebuilt finite-bank counts')
    roles = ('selected_certificates', 'handoff_certificates', 'advisory_backup_certificates',
             'actual_emergency_certificates')
    require(all(type(prefix.get(k)) is int and prefix[k] >= 0 for k in roles+('unavailable',))
            and sum(counts.values()) == sum(prefix[k] for k in roles) - prefix['unavailable'],
            'P22 available prefix counts disagree with all independently rebuilt certificates')
    return {key:counts.get(key, 0) for key in ('30','40')}


def accepted(revision,report_path,cells,sources):
    report=sources.load(report_path)
    require(report.get('schema')==REPORT_SCHEMA and report.get('revision')==revision
            and report.get('status')=='TARGETED_REGRESSION_PASSED',
            'A formal all-seven accepted report for '+revision+' is not available')
    require(report.get('condition_count')==7 and report.get('instance_count')==6,'Report coverage mismatch')
    all_checks(report,revision+' formal report')
    require({'full_declared_matrix','all_comparisons_passed','all_measurement_checks_passed',
             'measurements_match_comparisons','case_route_model_matched','frozen_policy_verified',
             'applied_l2_motion_joined','native_metrics_preserved'}<=set(report['checks']),
            'Formal report is missing a required acceptance gate')
    records=report.get('conditions')
    require(isinstance(records,list) and len(records)==7,'Report is incomplete')
    indexed={(r.get('case'),r.get('condition')):r for r in records}
    require(set(indexed)==set(cells) and len(indexed)==len(records),'Report condition set changed')
    policy_file,policy=policy_identity(revision,sources)
    sources.descriptor(report['source_policy_identity'],policy_file)
    sources.descriptor(report['source_plan'],HERE/'plan.json')
    completion=HERE/('progress_'+revision+'_complete.json')
    state=sources.load(completion)
    require(state.get('revision')==revision and state.get('status')=='TRIALS_COMPLETE'
            and len(state.get('passed',[]))==7 and {tuple(x) for x in state['passed']}==set(cells),
            'Missing immutable all-seven completion state: '+revision)
    sources.descriptor(report['source_progress'],completion)
    output={}
    for key in cells:
        case,condition=key;record=indexed[key];all_checks(record,revision+'/'+case+'/'+condition)
        trial=HERE/'trials'/revision/case/condition;run=trial/'run'
        comparison_path=trial/'comparison.json';measurement_path=run/'measurement.json'
        comparison=sources.load(comparison_path);measurement=sources.load(measurement_path)
        all_checks(comparison,revision+' comparison '+str(key))
        require({'execution_exit','evidence','safe','task','matched','bev'}<=set(comparison['checks']),
                'Comparison is missing an original acceptance gate: '+str(key))
        require(measurement.get('revision')==revision,'Measurement revision mismatch')
        baseline_folder=R19/case/condition/'r19';old_path=baseline_folder/'measurement.json'
        require(Path(comparison.get('baseline_folder','')).resolve()==baseline_folder.resolve(),'r19 baseline source changed')
        old=sources.load(old_path)
        for label,m in [('candidate',measurement),('baseline',old)]:
            require(comparison.get(label)=={k:m.get(k) for k in SUMMARY},'Comparison differs from original measurement '+str(key))
        for name in ('site_sha256','route_sha256','model_hashes'):
            require(measurement.get(name)==old.get(name) and measurement.get(name) is not None,
                    'Site/route/model mismatch: '+str(key))
        require(all(re.fullmatch(r'[0-9a-f]{64}',str(measurement[name])) is not None
                    for name in ('site_sha256','route_sha256'))
                and isinstance(measurement['model_hashes'],list) and len(measurement['model_hashes'])==2
                and all(re.fullmatch(r'[0-9a-f]{64}',str(value)) is not None for value in measurement['model_hashes']),
                'Incomplete site/route/model SHA-256 identity: '+str(key))
        require(comparison.get('collisions')==measurement.get('collisions')
                and comparison.get('physical_offroad')==measurement.get('physical_offroad')
                and comparison.get('progressive')==measurement.get('progressive'),
                'Comparison audit differs from original measurement: '+str(key))
        identity_path=run/'development_identity.json';identity=sources.load(identity_path)
        require(identity.get('contract')==CONTRACT and (identity.get('case'),identity.get('condition'))==key,
                'Run source identity condition mismatch')
        require(identity.get('field_planner') is True,'Progressive planner was not enabled')
        if revision=='p22':
            corridor=(measurement.get('progressive') or {}).get('route_corridor_summary') or {}
            require(measurement['checks'].get('route_corridor_rebuilt') is True
                    and corridor.get('source_pinned') is True and corridor.get('selected_false')==0
                    and corridor.get('handoff_false')==0,'Missing independent fixed route corridor proof')
            declared=dict(contract='pnp_final_command_normalization_v1',
                source_relative_path='simulation/leaderboard/team_code/pnp_infer_action_e2e.py',
                source_sha256='de1b2c313aceed81d4f2c0c1fd3994cbbba00539077776395191bfeb83878af8',
                brake_deadband=.05,throttle_cutoff=.1,strict=True)
            manifest=sources.load(policy_file.parent/'policy_manifest.json')
            carryover=carryover_evidence(measurement,manifest,policy)
            snapshot='actual_command_postprocess_source.py'
            summary=(measurement.get('progressive') or {}).get('normalized_command_summary')
            require(manifest.get('native_command_postprocess')==declared
                    and identity.get('native_command_postprocess')==dict(declared,staged_source=snapshot)
                    and identity.get('sha256',{}).get(snapshot)==declared['source_sha256']
                    and measurement['checks'].get('native_command_postprocess_rebuilt') is True
                    and isinstance(summary,dict) and summary.get('source_pinned') is True
                    and summary.get('error') is None,
                    'P22 final applied-command normalization is missing or unverified')
            sources.bind(run/snapshot,declared['source_sha256'])
            sources.bind(ROOT/declared['source_relative_path'],declared['source_sha256'])
        for name,digest in identity.get('sha256',{}).items():
            path=(run/name).resolve()
            require(run.resolve() in path.parents and re.fullmatch(r'[0-9a-f]{64}',str(digest)) is not None,
                    'Invalid run source identity or path: '+name)
            sources.bind(path,digest)
        # Viewer/replay-only snapshot files are not staged runtime modules.
        # Verify all declared snapshot bytes above and every actually staged member.
        for name,digest in policy.items():
            if (run/name).exists():
                require(identity.get('sha256',{}).get(name)==digest,'Staged policy member missing from run identity: '+name)
                sources.bind(run/name,digest)
        required=('l2_field/risk_planner.py','l2_field/lattice.py','l2_field/contact.py',
                  'l2_field/junction_road.py','l2_field/execution_control.py','policy_manifest.json')
        if revision=='p22':required+=('l2_field/driving_surface.py','l2_field/execution_prefix.py','l2_field/prefix_contact.py',
                                     'l2_field/control_preview.py','l2_field/route_corridor.py')
        for name in required:
            require(identity.get('sha256',{}).get(name)==policy.get(name),'Required executed policy identity mismatch: '+name)
        evidence=record['evidence']
        for name,path in [('comparison',comparison_path),('candidate_measurement',measurement_path),
                          ('baseline_measurement',old_path),('run_policy_identity',identity_path)]:
            sources.descriptor(evidence[name],path)
        current=outcome(measurement,key);baseline=outcome(old,key)
        check_report_summary(record['candidate'],current,revision+' '+str(key))
        check_report_summary(record['baseline'],baseline,'r19 '+str(key))
        output[key]=dict(candidate=current,r19=baseline,identity={k:measurement[k] for k in
            ('case','condition','site_sha256','route_sha256','model_hashes')})
        if revision=='p22':output[key]['branch_count_histogram']=carryover
    require(sum(r['candidate']['safe_full_route'] for r in output.values())==6
            and sum(r['candidate']['prescribed_safe_hold'] for r in output.values())==1,'Task categories changed')
    return report,output


def totals(rows,arm):
    route=[r[arm] for r in rows if r['task']=='FULL_ROUTE']
    return dict(full_route_count=len(route),game_s=sum(r['game_s'] for r in route),
        stationary_s=sum(r['stationary_s'] for r in route),longest_stop_s=max(r['longest_stop_s'] for r in route))


def efficiency_gates(new,old,cut_new,cut_old,rtv_new,rtv_old):
    return dict(total_six_route_time_not_above_p12=new<=old+FLOAT_TOL_S,
                cut_strictly_faster_than_p12=cut_new<cut_old-FLOAT_TOL_S,
                rtv_not_slower_than_p12=rtv_new<=rtv_old+FLOAT_TOL_S)


def build(revision):
    require(revision=='p22','This helper implements the predeclared P22 versus P12 gates only')
    sources=Sources();cells=declared(sources)
    # Prefer an immutable versioned report; accept report.json only when it
    # actually declares this exact revision and all seven formal checks.
    current_path=HERE/('report_'+revision+'.json')
    if not current_path.exists():current_path=HERE/'report.json'
    current=sources.load(current_path)
    require(current.get('revision')==revision,'Missing formal '+revision+' report; no output created')
    old_path=HERE/'report_p12.json';archive=HERE/'analysis_freeze/p12_final/report_p12.json'
    manifest_path=HERE/'analysis_freeze/p12_final/sources.json';manifest=sources.load(manifest_path)
    old_hash=manifest.get(str(old_path.relative_to(ROOT)))
    require(isinstance(old_hash,str),'Archived P12 report hash missing')
    sources.bind(old_path,old_hash);sources.bind(archive,old_hash)
    old_report,old=accepted('p12',old_path,cells,sources)
    new_report,new=accepted(revision,current_path,cells,sources)
    order_path=HERE/'P22_ORDER.json';order=sources.load(order_path)
    frozen_order=HERE/'analysis_freeze/p22_before_trial/P22_ORDER.json'
    sources.bind(frozen_order,sources.bind(order_path)['sha256'])
    require(order.get('revision')==revision and len(order.get('cells',[]))==7
            and order['cells'][0]==['GHO_Q08','C1']
            and {tuple(x) for x in order['cells']}==set(cells),'P22 declaration changed')
    text=order.get('acceptance',{}).get('efficiency','')
    require(all(token in text for token in ('205.50','33.30','34.95','CUT','RTV','P12')),
            'Missing original predeclared efficiency gates')
    rows=[]
    for key in cells:
        require(old[key]['identity']==new[key]['identity'] and old[key]['r19']==new[key]['r19'],
                'P12/P22 case/condition/site/route/models or r19 pairing changed: '+str(key))
        a=old[key]['candidate'];b=new[key]['candidate']
        rows.append(dict(case=key[0],condition=key[1],task='SAFE_HOLD' if key==HOLD else 'FULL_ROUTE',
            r19=old[key]['r19'],p12=a,p22=b,identity=old[key]['identity'],
            p22_prefix_branch_count_histogram=new[key]['branch_count_histogram'],
            delta_p22_minus_p12=dict(game_s=b['game_s']-a['game_s'],stationary_s=b['stationary_s']-a['stationary_s']),
            delta_p22_minus_r19=dict(game_s=b['game_s']-old[key]['r19']['game_s'],
                                      stationary_s=b['stationary_s']-old[key]['r19']['stationary_s'])))
    sums={arm:totals(rows,arm) for arm in ('r19','p12','p22')}
    require(close(sums['p12']['game_s'],205.50),'P12 actual six-route reference is not the declared 205.50 s')
    by_key={(r['case'],r['condition']):r for r in rows}
    cut=by_key[('CUT_Q01','C1')];rtv=by_key[('RTV_Q08','C0')]
    require(close(cut['p12']['game_s'],33.30) and close(rtv['p12']['game_s'],34.95),'Declared P12 CUT/RTV reference differs')
    for report,arm in ((old_report,'p12'),(new_report,'p22')):
        require(report['efficiency']['pair_count']==6 and close(report['efficiency']['candidate']['game_s'],sums[arm]['game_s'])
                and close(report['efficiency']['candidate']['stationary_s'],sums[arm]['stationary_s']),
                'Formal report totals differ from six actual measurements: '+arm)
    gates=efficiency_gates(sums['p22']['game_s'],sums['p12']['game_s'],cut['p22']['game_s'],cut['p12']['game_s'],
                           rtv['p22']['game_s'],rtv['p12']['game_s'])
    passed=all(gates.values())
    rejected_path=HERE/'P13_REJECTED.json';sources.load(rejected_path)
    abort_path=HERE/'trials/p13/CUT_Q01/C1/DEVELOPMENT_ABORT.json';sources.load(abort_path)
    sources.load(HERE/'P14_REJECTED.json');sources.load(HERE/'P15_REJECTED.json');sources.load(HERE/'P16_REJECTED.json');sources.load(HERE/'P17_REJECTED.json');sources.load(HERE/'P18_REJECTED.json');sources.load(HERE/'P19_REJECTED.json')
    sources.load(HERE/'P20_REJECTED.json');sources.load(HERE/'P21_REJECTED.json')
    sources.bind(Path(__file__).resolve())
    return dict(schema='ACCEPTED_REVISION_P12_COMPARISON_V1',revision=revision,baseline_revision='p12',
        status='SAFETY_PASSED_EFFICIENCY_PASSED' if passed else 'SAFETY_PASSED_EFFICIENCY_FAILED',
        safety=dict(status='FORMAL_ALL_SEVEN_PASSED',condition_count=7,full_routes=6,correct_safe_holds=1),
        efficiency=dict(status='PASSED' if passed else 'FAILED',checks=gates,float_tolerance_s=FLOAT_TOL_S,
            declared_total_time_s=205.50,actual_p12_total_time_s=sums['p12']['game_s'],totals=sums),
        promotion=dict(status='ELIGIBLE_FOR_SEPARATE_RELEASE' if passed else 'NOT_PROMOTED_EFFICIENCY_FAILURE',
            default_changed=False,automatic_promotion=False),conditions=rows,
        excluded_revisions=dict(
            p13='Development-aborted partial/rejected; not counted as success.',
            p14='Native route completed but execution evidence/task failed; not accepted.',
            p15='CUT passed but RTV was unsafe and development-aborted; incomplete revision excluded.',
            p16='Physical body stayed Driving but inflated current margin deadlocked; partial development-aborted, not accepted.',
            p17='Initial-margin recovery moved, but physical side edges left the map surface; partial development-aborted, not accepted.',
            p18='Actual-command guard retained zero observed full-body road failures but repeated braking/restart left the route incomplete; partial development-aborted, not accepted.',
            p19='Downstream small-brake deadband changed a selected prepared command; command binding/evidence failed, partial development-aborted, not accepted.',
            p20='R3 crossed the prescribed route corridor. The full revision was rejected.',
            p21='GHO_Q08/C1 failed the previously fixed execution-prefix body envelope. The full revision was rejected.'),
        scope='Six known paired complete routes plus one separately listed correct SAFE_HOLD. Simulation game_s includes the existing runner preparation period; stops use stationary_after_staging_s. No broader matrix, wall-clock or trajectory smoothness gain is inferred.',
        source_files=list(sources.records.values()))


def markdown(report):
    efficiency=report['efficiency'];lines=['# P22 与归档 P12 配对比较','',
        '安全验收：全部七条件已由正式报告及原始 comparison/measurement 交叉核对。效率状态：`'+efficiency['status']+'`；发布状态：`'+report['promotion']['status']+'`。此脚本不修改默认策略。','',
        '只汇总六条双方完整安全路线；正确 SAFE_HOLD 单列。P13 是开发中止的 partial/rejected，未进入统计。','',
        '| 六路线合计 | r19 | P12 | P22 |','|---|---:|---:|---:|']
    for label,name in [('仿真总时间 game_s','game_s'),('准备后停车总时间','stationary_s'),('最长单次停车（最大值）','longest_stop_s')]:
        lines.append('| '+label+' | '+' | '.join('{:.2f}'.format(efficiency['totals'][arm][name]) for arm in ('r19','p12','p22'))+' |')
    for task,title in [('FULL_ROUTE','六条完整路线'),('SAFE_HOLD','单列：正确安全等待')]:
        lines+=['','## '+title,'','| 场景/条件 | r19 时间/停车 s | P12 时间/停车 s | P22 时间/停车 s | P22−P12 时间 s |',
                '|---|---:|---:|---:|---:|']
        for row in report['conditions']:
            if row['task']!=task:continue
            values=['{:.2f}/{:.2f}'.format(row[arm]['game_s'],row[arm]['stationary_s']) for arm in ('r19','p12','p22')]
            lines.append('| '+row['case']+'/'+row['condition']+' | '+' | '.join(values)+' | {:+.2f} |'.format(row['delta_p22_minus_p12']['game_s']))
    lines+=['','## 预声明效率门槛','']
    for name,value in efficiency['checks'].items():lines.append('- `'+name+'`: '+('PASS' if value else 'FAIL'))
    lines+=['','总时间与实际 P12 六路线之和比较（名义 205.50 s），CUT 必须严格改善、RTV 不退步；容差 '+str(FLOAT_TOL_S)+' s 仅处理浮点时钟。效率 FAIL 不改写七条件安全验收为失败。',
            '','未宣称轨迹更平滑、墙钟提速或历史 46 条件矩阵改善。逐格身份、差值、完整来源 SHA-256 见同名 JSON。','']
    return '\n'.join(lines)


def write_new_pair(json_path,md_path,report):
    require(not json_path.exists() and not md_path.exists(),'Refusing to overwrite an existing comparison output')
    opened=[]
    try:
        for path in (json_path,md_path):opened.append((path,os.open(str(path),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o644)))
    except OSError:
        for path,fd in opened:os.close(fd);path.unlink()
        raise
    contents=[json.dumps(report,ensure_ascii=False,indent=2)+'\n',markdown(report)]
    for (_,fd),content in zip(opened,contents):
        with os.fdopen(fd,'w') as file:file.write(content)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision',required=True)
    args=parser.parse_args()
    try:
        report=build(args.revision)
        json_path=HERE/(args.revision+'_vs_p12.json');md_path=json_path.with_suffix('.md')
        write_new_pair(json_path,md_path,report)
        print(report['status']);print(json_path);print(md_path)
        return 0 if report['efficiency']['status']=='PASSED' else 3
    except (EvidenceError,OSError,KeyError,TypeError) as error:
        print('EVIDENCE_NOT_READY_OR_INVALID: '+str(error),file=sys.stderr)
        return 2


if __name__=='__main__':sys.exit(main())
