"""Generate, but NEVER apply, the six-document release patch.

Pending preview (safe while the default is r19):
  python results/progressive_l2_20261117/prepare_release_docs.py --revision p22

After seven fresh conditions, the final report and a new default-entry smoke:
  python results/progressive_l2_20261117/prepare_release_docs.py --revision p22 \
    --final --report-json results/progressive_l2_20261117/report_p22.json \
    --report-md results/progressive_l2_20261117/report_p22.md \
    --release-receipt results/progressive_l2_20261117/release/p22/validation.json

The result is only a unified diff plus a SHA manifest in this research folder.
Existing docs, run_cell defaults, policy identities and evidence are not written.
"""
import argparse
import ast
from datetime import datetime, timedelta, timezone
import difflib
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
MAIN='使用指南.md'
FIELD='experiments/risk_field_decision/风险场规划使用说明.md'
RESEARCH='experiments/risk_field_decision/README.md'
STABLE='experiments/risk_field_decision/variants/stable_continuation/README.md'
VARIANT='experiments/risk_field_decision/variants/progressive_l2/README.md'
TASK='experiments/risk_field_decision/variants/progressive_l2/L2联合规划任务书.md'
EXPECTED={
 MAIN:'180865f7062beeb7e593ec7f83eac7d129d03e159294e357279c7605bdcbed34',
 FIELD:'e733e2687c64d1c222d4e98fb278c5a4672ac8a3756ffc13ab656660d37094b4',
 RESEARCH:'8aae741fb10f315356296abd25c5520a1dad473af12d5716440b3dbdba075263',
 STABLE:'c203a4921975202893cbafb90c56ea3c71ca080e827d7744071272d1a213b6e7',
 VARIANT:'a879075601137c3e8131792245f408b8746af541380ce6d014f7ea24572fdc1f',
 TASK:'70ade70a0f44acd6b49ccdbfcb894a735639d2677499d8fb10f7b1eb5b0d5c40'}


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def require_release_efficiency(revision,report_path):
    """Bind P16+ release to the accepted P12 comparison, without simulation.

    Rehash the comparison's actual sources, including the accepted report,
    immutable P12 report and complete current frozen policy. Recompute its
    three declared efficiency gates from those report rows; a safety-only
    report is insufficient for publication. Older development milestones
    have no such release contract and remain separate historical evidence.
    """
    if not re.fullmatch(r'p[1-9][0-9]*',revision):
        raise ValueError('Invalid release revision')
    if int(revision[1:])<16:return None
    comparison_path=HERE/(revision+'_vs_p12.json')
    if not comparison_path.is_file():
        raise ValueError('Missing accepted efficiency comparison: '+str(comparison_path))
    comparison=json.loads(comparison_path.read_text())
    names={'total_six_route_time_not_above_p12','cut_strictly_faster_than_p12','rtv_not_slower_than_p12'}
    efficiency=comparison.get('efficiency') or {}
    checks=efficiency.get('checks') or {}
    if (comparison.get('schema')!='ACCEPTED_REVISION_P12_COMPARISON_V1'
        or comparison.get('revision')!=revision or comparison.get('baseline_revision')!='p12'
        or comparison.get('status')!='SAFETY_PASSED_EFFICIENCY_PASSED'
        or efficiency.get('status')!='PASSED' or set(checks)!=names
        or any(value is not True for value in checks.values())
        or comparison.get('promotion',{}).get('status')!='ELIGIBLE_FOR_SEPARATE_RELEASE'
        or comparison.get('safety',{}).get('status')!='FORMAL_ALL_SEVEN_PASSED'):
        raise ValueError('Efficiency comparison has not accepted this release revision')
    sources={}
    for record in comparison.get('source_files',[]):
        path=Path(record.get('path','')).resolve();digest=record.get('sha256')
        if (str(path) in sources or not re.fullmatch(r'[0-9a-f]{64}',str(digest))
            or not path.is_file() or sha(path)!=digest):
            raise ValueError('Efficiency comparison source changed: '+str(path))
        sources[str(path)]=digest
    report_path=Path(report_path).resolve();report_hash=sha(report_path)
    report=json.loads(report_path.read_text())
    report_sources=[HERE/'report.json',HERE/('report_'+revision+'.json')]
    if (report.get('revision')!=revision or report.get('status')!='TARGETED_REGRESSION_PASSED'
        or not any(sources.get(str(p.resolve()))==report_hash for p in report_sources)):
        raise ValueError('Efficiency comparison is not bound to the actual final report')
    frozen=HERE/'policies'/revision/'identity.json'
    if sources.get(str(frozen.resolve()))!=sha(frozen):
        raise ValueError('Efficiency comparison is not bound to the frozen policy identity')
    policy=json.loads(frozen.read_text())
    prefix_modules={'l2_field/execution_prefix.py','l2_field/prefix_contact.py'}
    present=prefix_modules.intersection(policy)
    preview='l2_field/control_preview.py' in policy
    has_corridor='l2_field/route_corridor.py' in policy
    expected_count=36 if has_corridor else 35 if preview else 34 if present==prefix_modules else 32
    if (len(policy)!=expected_count or present and present!=prefix_modules
            or has_corridor and not preview
            or preview and present!=prefix_modules
            or 'l2_field/driving_surface.py' not in policy):
        raise ValueError('Incomplete frozen full-body policy identity')
    for name,digest in policy.items():
        path=(frozen.parent/name).resolve()
        if (frozen.parent.resolve() not in path.parents or not path.is_file()
            or sha(path)!=digest or sources.get(str(path))!=digest):
            raise ValueError('Efficiency comparison frozen source mismatch: '+name)
    old_path=HERE/'report_p12.json'
    if sources.get(str(old_path.resolve()))!=sha(old_path):
        raise ValueError('Efficiency comparison P12 source mismatch')
    old=json.loads(old_path.read_text())
    def route_times(data,label):
        indexed={(r['case'],r['condition']):r['candidate'] for r in data['conditions']}
        if len(indexed)!=7 or len(data['conditions'])!=7:
            raise ValueError('Incomplete efficiency report conditions: '+label)
        full={key:value for key,value in indexed.items() if value['safe_full_route'] is True}
        if len(full)!=6 or ('R2A_F01','C1') in full:
            raise ValueError('Efficiency comparison must use exactly six complete routes')
        values={key:float(value['game_s']) for key,value in full.items()}
        if not all(value>=0. and math.isfinite(value) for value in values.values()):
            raise ValueError('Invalid efficiency duration')
        return values
    current=route_times(report,revision);baseline=route_times(old,'p12')
    if set(current)!=set(baseline):raise ValueError('Efficiency report pairing changed')
    tol=1e-5
    recomputed=dict(total_six_route_time_not_above_p12=sum(current.values())<=sum(baseline.values())+tol,
        cut_strictly_faster_than_p12=current[('CUT_Q01','C1')]<baseline[('CUT_Q01','C1')]-tol,
        rtv_not_slower_than_p12=current[('RTV_Q08','C0')]<=baseline[('RTV_Q08','C0')]+tol)
    totals=efficiency.get('totals') or {}
    new_total=float(totals.get(revision,{}).get('game_s',-1.))
    old_total=float(totals.get('p12',{}).get('game_s',-1.))
    if (not all(recomputed.values()) or checks!=recomputed
        or not all(math.isfinite(value) for value in (new_total,old_total))
        or abs(new_total-sum(current.values()))>tol or abs(old_total-sum(baseline.values()))>tol):
        raise ValueError('Efficiency gates/totals differ from the bound actual reports')
    return dict(path=str(comparison_path.resolve()),sha256=sha(comparison_path),
                status=comparison['status'],efficiency_checks=recomputed)


def replace_once(text,old,new):
    if text.count(old)!=1:
        raise ValueError('Expected one exact document anchor: '+old[:100])
    return text.replace(old,new,1)


def paragraph(text,prefix,replacement):
    matches=[p for p in text.split('\n\n') if p.startswith(prefix)]
    if len(matches)!=1:
        raise ValueError('Expected one paragraph: '+prefix)
    return replace_once(text,matches[0],replacement)


def link(doc,path):
    if path.startswith('__PENDING_'):
        return path
    return Path(os.path.relpath(ROOT/path,(ROOT/doc).parent)).as_posix()


def final_values(args):
    if not args.final:
        return dict(report_md='__PENDING_FINAL_REPORT_MD__',report_json='__PENDING_FINAL_REPORT_JSON__',
            receipt='__PENDING_DEFAULT_SMOKE_RECEIPT__',acceptance_date='待验收',
            results='〔待填：本版七条件正式报告；不得使用 P12 或任何中止/部分版本代填〕')
    if not all([args.report_json,args.report_md,args.release_receipt]):
        raise ValueError('--final requires report JSON, Markdown and a NEW default-entry smoke receipt')
    paths={name:Path(value) for name,value in [('report_json',args.report_json),
        ('report_md',args.report_md),('receipt',args.release_receipt)]}
    for name,p in paths.items():
        resolved=(ROOT/p).resolve()
        if ROOT not in resolved.parents or not resolved.is_file():
            raise ValueError('Missing local final evidence: '+str(p))
        paths[name]=resolved.relative_to(ROOT).as_posix()
    report=json.loads((ROOT/paths['report_json']).read_text())
    frozen=HERE/'policies'/args.revision/'identity.json'
    if (report.get('schema')!='PROGRESSIVE_L2_TARGETED_REPORT_V1'
        or report.get('revision')!=args.revision
        or report.get('status')!='TARGETED_REGRESSION_PASSED'
        or report.get('condition_count')!=7 or report.get('instance_count')!=6
        or not report.get('checks') or not all(report['checks'].values())):
        raise ValueError('The final report does not accept all seven conditions of this revision')
    if args.revision=='p22' and any((ROOT/paths[key]).resolve()!=(HERE/('report_p22.'+suffix)).resolve()
            for key,suffix in [('report_json','json'),('report_md','md')]):
        raise ValueError('P22 guides must link the archived final JSON and Markdown reports')
    release_efficiency=require_release_efficiency(args.revision,ROOT/paths['report_json'])
    if release_efficiency is not None:paths['efficiency_comparison']=release_efficiency
    order=json.loads((HERE/(args.revision.upper()+'_ORDER.json')).read_text())['cells']
    actual={(r['case'],r['condition']) for r in report['conditions']}
    if actual!={tuple(c) for c in order} or len(report['conditions'])!=7:
        raise ValueError('Final report condition set differs from the declared fresh queue')
    policy_evidence=report.get('source_policy_identity',{})
    if (Path(policy_evidence.get('path','')).resolve()!=frozen.resolve()
        or policy_evidence.get('sha256')!=sha(frozen)):
        raise ValueError('Final report is not bound to this frozen policy identity')
    for row in report['conditions']:
        p=HERE/'trials'/args.revision/row['case']/row['condition']/'comparison.json'
        comparison=json.loads(p.read_text())
        if not all(comparison['checks'].values()) or not row['candidate']['task_complete']:
            raise ValueError('An original final comparison/task is not accepted: '+str(p))
        evidence=row['evidence']
        if (Path(evidence['comparison']['path']).resolve()!=p.resolve()
            or evidence['comparison']['sha256']!=sha(p)):
            raise ValueError('Original comparison changed after final report: '+str(p))
        for kind in ['baseline_measurement','candidate_measurement','run_policy_identity']:
            recorded=Path(evidence[kind]['path'])
            if not recorded.is_file() or sha(recorded)!=evidence[kind]['sha256']:
                raise ValueError('Original report evidence changed: '+str(recorded))
    # This numeric-revision generator describes the cap-.75 family; a future
    # different controller needs a prose review rather than a false formula.
    tree=ast.parse((frozen.parent/'l2_field/execution_control.py').read_text())
    limit_nodes=[node.value for node in tree.body if isinstance(node,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='DEFAULT_LIMITS' for t in node.targets)]
    if len(limit_nodes)!=1 or not isinstance(limit_nodes[0],ast.Call):
        raise ValueError('Control formula metadata needs a new documentation review')
    limits={kw.arg:ast.literal_eval(kw.value) for kw in limit_nodes[0].keywords}
    if limits.get('max_throttle')!=.75 or limits.get('throttle_acceleration_upper_mps2')!=8.:
        raise ValueError('The frozen controller differs from the documented cap/gain')
    if int(args.revision[1:])>=20:
        version=[node.value for node in tree.body if isinstance(node,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id=='VERSION' for t in node.targets)]
        manifest=json.loads((frozen.parent/'policy_manifest.json').read_text())
        normalization=manifest.get('native_command_postprocess') or {}
        if (len(version)!=1 or ast.literal_eval(version[0])!='L2_GEOMETRIC_ACCEL_V2'
            or manifest.get('execution_controller')!='L2_GEOMETRIC_ACCEL_V2'
            or normalization.get('source_sha256')!='de1b2c313aceed81d4f2c0c1fd3994cbbba00539077776395191bfeb83878af8'
            or normalization.get('brake_deadband')!=.05 or normalization.get('throttle_cutoff')!=.1
            or report['candidate_selected_motion']['execution_validation'].get('final_command_normalization_conditions')!=7):
            raise ValueError('Final-command V2 prose requires all-seven normalization evidence')
    if int(args.revision[1:])>=21 and (
            'l2_field/route_corridor.py' not in json.loads(frozen.read_text())
            or report['candidate_selected_motion']['execution_validation'].get('route_corridor_conditions')!=7):
        raise ValueError('Release requires corridor checks across all seven conditions')
    # Match actual default_smoke.py and the raw original command, staged
    # sources and independently audited native measurement.
    smoke=json.loads((ROOT/paths['receipt']).read_text())
    release=HERE/'release'/args.revision
    if ((ROOT/paths['receipt']).resolve()!=(release/'validation.json').resolve()
        or smoke.get('status')!='PASSED' or smoke.get('revision')!=args.revision
        or smoke.get('port')!=41000 or smoke.get('native_build')!='784d9b9f'
        or not smoke.get('checks') or not all(smoke['checks'].values())
        or any(smoke['checks'].get(k) is not True for k in
               ['implicit_default_command','runtime_policy_matches_frozen','resolved_policy_directory'])
        or smoke.get('main_report_sha256')!=sha(ROOT/paths['report_json'])
        or smoke.get('source_identity_sha256')!=sha(frozen)
        or smoke.get('efficiency_comparison')!=release_efficiency
        or Path(smoke.get('source_command','')).resolve()!=(release/'command.json').resolve()
        or Path(smoke.get('source_measurement','')).resolve()!=(release/'default_smoke/measurement.json').resolve()):
        raise ValueError('A matching new default-entry smoke receipt is required')
    command=json.loads((release/'command.json').read_text());argv=command.get('argv',[])
    def flag(name):
        if argv.count(name)!=1 or argv.index(name)+1>=len(argv):
            raise ValueError('Missing/ambiguous original smoke command flag: '+name)
        return argv[argv.index(name)+1]
    if (not isinstance(argv,list) or not all(isinstance(x,str) for x in argv)
        or argv.count('--l2-field')!=1 or argv.count('--show-bev')!=1
        or any(x.split('=',1)[0] in ['--policy-dir','--field-planner','--legacy-field-planner','--optimize'] for x in argv)
        or flag('--port')!='41000' or flag('--case')!='GHO_Q09' or flag('--condition')!='C1'
        or Path(flag('--out')).resolve()!=(release/'default_smoke').resolve()
        or Path(command.get('frozen_policy','')).resolve()!=frozen.resolve()
        or command.get('frozen_policy_identity_sha256')!=sha(frozen)):
        raise ValueError('Original smoke command is not the fresh implicit default command')
    policy=json.loads(frozen.read_text());cell=release/'default_smoke'
    required={'l2_field/risk_planner.py','l2_field/field.py','l2_field/contact.py',
              'l2_field/lattice.py','l2_field/execution_control.py','l2_field/junction_road.py',
              'l2_field/road_horizon.py','policy_manifest.json'}
    if 'l2_field/execution_prefix.py' in policy:
        required.update(('l2_field/execution_prefix.py','l2_field/prefix_contact.py'))
    if 'l2_field/route_corridor.py' in policy:required.add('l2_field/route_corridor.py')
    if 'l2_field/control_preview.py' in policy:required.add('l2_field/control_preview.py')
    copied={n for n in policy if (cell/n).is_file()}
    working=ROOT/'experiments/risk_field_decision/variants/progressive_l2'
    staged=json.loads((cell/'development_identity.json').read_text())
    measured=json.loads((cell/'measurement.json').read_text())
    if (not required.issubset(copied)
        or set(smoke.get('frozen_source_files_matched',[]))!=copied
        or any(sha(cell/n)!=policy[n] for n in copied)
        or any(sha(working/n)!=policy[n] for n in policy)
        or staged.get('policy_directory')!=str(working.resolve())
        or (measured.get('case'),measured.get('condition'))!=('GHO_Q09','C1')
        or measured.get('evidence_ok') is not True or measured.get('safe') is not True
        or measured.get('task_complete') is not True or measured.get('native_status')!='Completed'
        or measured.get('route_pct',0.)<99.99):
        raise ValueError('Actual default smoke/source identity does not match the accepted frozen policy')
    local_time=timezone(timedelta(hours=8))
    if args.revision=='p22' or smoke.get('validated_at'):
        validated_at=datetime.fromisoformat(smoke['validated_at'].replace('Z','+00:00'))
        if validated_at.tzinfo is None:
            raise ValueError('Default smoke validation needs a timestamp with timezone')
        paths['acceptance_date']=validated_at.astimezone(local_time).date().isoformat()
    else:
        paths['acceptance_date']=datetime.fromtimestamp((ROOT/paths['receipt']).stat().st_mtime,local_time).date().isoformat()
    a,b,e=report['baseline'],report['candidate'],report['efficiency']
    paths['results']=('历史 r19 与本版在相同七个条件下，完成规定任务数分别为 {}/7、{}/7，'
        '其中完整通行分别为 {}、{} 项，规定安全等待分别为 {}、{} 项。'
        '{} 个通行场景的仿真总用时分别为 {:.2f} 秒、{:.2f} 秒，累计停车时间分别为 {:.2f} 秒、{:.2f} 秒。').format(
        a['safe_task_complete'],b['safe_task_complete'],a['safe_full_route'],b['safe_full_route'],
        a['prescribed_safe_hold'],b['prescribed_safe_hold'],e['pair_count'],
        e['baseline']['game_s'],e['candidate']['game_s'],
        e['baseline']['stationary_s'],e['candidate']['stationary_s'])
    if args.revision=='p22':
        from compare_p22_p12 import carryover_evidence
        carryover_evidence(measured,manifest,policy)
        matched=json.loads(Path(release_efficiency['path']).read_text())
        totals=matched['efficiency']['totals']
        if a['safe_task_complete']==b['safe_task_complete']:
            paths['results']+='本轮成功数与历史 r19 持平。'
        paths['results']+='上一个通过七项验收的研究版 P12 在相同六条路线共用 {:.2f} 秒。'.format(totals['p12']['game_s'])
        slower=['{}/{} 多 {:.2f} 秒'.format(row['case'],row['condition'],row['p22']['game_s']-row['r19']['game_s'])
            for row in matched['conditions'] if row['task']=='FULL_ROUTE' and row['p22']['game_s']>row['r19']['game_s']+1e-5]
        if slower:
            paths['results']+='其中比 r19 更慢的通行场景为'+ '、'.join(slower)+'。'
    return paths


def build(args,values,original):
    docs=dict(original)
    policy='results/progressive_l2_20261117/policies/'+args.revision
    revision=args.revision.upper()
    map_resolver=(int(args.revision[1:])>=14)
    terminal_recovery=(int(args.revision[1:])>=15)
    full_body_surface=(int(args.revision[1:])>=16)
    initial_margin_recovery=(int(args.revision[1:])>=17)
    command_prefix=(int(args.revision[1:])>=18)
    preview_ranking=(int(args.revision[1:])>=19)
    final_command=(int(args.revision[1:])>=20)
    physical_surface_note=(
        'P17 使用独立物理车身 Driving 面硬证书：同两秒密集几何前缀和名义/慢/快姿态，'
        '朝向与接触模型同源；精确查询四角、中心、间距 ≤0.1m 的边界点，以及固定世界 XY '
        '坐标中格距 0.1m、位于闭合有向矩形内的格点，不量化或移动查询点。'
        '物理车身在全部采样姿态中须通过；完整跟踪有效车身通常也须通过。'
        '唯一恢复情形是有效车身首个失败恰在当前原点姿态 [0,0,0]，原因为 '
        '`outside_driving_surface`，且失败点经本帧几何重算确在物理车身外、有效车身内的跟踪余量环。'
        '不可用查询、高度不符、物理车身失败，以及原点通过后才发生的有效车身失败仍拒绝；'
        '恢复不保证完整跟踪道路余量。碰撞继续使用完整有效车身，原四项道路、权限和实线检查不变。'
        '移动与 NAV 交还都须该证书 True；制动/应急保留完整双层证书，False 不冒称安全。'
        '这是采样覆盖证据，不是连续多边形包含或动力学保证。')
    command_prefix_note=(
        'P18 再把实际首控制与候选绑定：安装时从本车同帧世界轮坐标、车身姿态和原转向物理缓存，'
        '测得后轴到 actor 原点的刚体偏移；不能把车身原点直接当后轴圆弧起点。'
        '对实际首舵角构建 0.2s、间隔 0.005s 的 30 分支车身运动，包含当前曲率向指令曲率的响应延迟、'
        '纵向加减速和本车后轴横向速度残差。每个时刻先对全部车身取凸包，再加入随时间从零增长的 '
        '`e(t)=0.04*t/0.2` 局部误差方形；4cm 端点界在 P18 前由失败 P17 RTV 的 46 个完整间隔离线校准后固定，'
        '不回填或追认 P17。原点不额外膨胀，未来采样凸包须完整通过 Driving 面检查；'
        '同模型以完整跟踪有效车身对既有全部预测假设再做连续接触检查，并扩展实际建场 ROI。'
        '选轨控制须与最终执行的无状态控制重算逐值一致；NAV 交还只覆盖已知首舵角和完整油门/制动域，'
        '原 PID 每步只运行一次，实际返回控制须在该域内。制动/应急也保留同首段证书，False 如实保留。'
        '原两秒接触、四项道路与物理车身复合检查不变；30 分支与已校准误差不是连续动力学或所有车辆工况保证。')
    preview_note=(
        'P19 仅增加移动候选的道路前瞻排序：将同一首控制模型继续至 0.4s，原 0.2s 姿态逐值不变，'
        '30 分支及误差增长率保留，0.4s 前瞻误差端点为 8cm。它不表示控制器实际保持该指令 0.4s，'
        '也不构成新增 0.4s 接触或动力学保证。按原 cost/index 检查现有候选，首个通过全部原硬门的候选作为后备；'
        '最多尝试 19 个已通过原硬门的候选，优先选择第一个前瞻通过者。若预算/候选池耗尽或前瞻不可用，'
        '回退首个原硬门通过者，不为这项软前瞻单独停车；当前没有原安全候选时仍检查完整原池。'
        '原两秒接触、四项道路、复合车身、真实首 0.2s 证书、handoff 与制动均保留；不增加路径或删减预测。'
        '最终执行仍绑定最终所选候选自己的 prepared control，临时后备控制不得覆盖它。')
    if final_command:
        preview_note+=(
            'P20 的 V2 控制器把原 PnP 末级执行规则提前纳入模型：严格 brake<0.05 时归零，'
            '随后 brake>0.1 时关闭油门，并按同帧真实 decision 属性应用 hold/emergency 或非 physical recovery 覆盖。'
            'L2 选轨、NAV 交还和其余实际控制均记录 raw→final，独立复算并与最终 VehicleControl 对齐；'
            '原执行器不修改，固定原源码 SHA256 与只读快照，重复后处理须幂等。'
            '同帧道路缓存只在世界、地图对象、自车、姿态和时钟一致时复用，模型、全部查询点和判定不变；'
            '离线局部提速不代表整段原生规划已达到墙钟实时。')
    if int(args.revision[1:])>=21:
        preview_note+='P21 根据原公开路线确定允许车道及可合法跨入的一条相邻车道。车辆绕行时，允许范围始终以原路线为准。选轨与交还导航前，分别检查两秒路径以及首条控制下 0.2 秒的车身覆盖范围。'
    if args.revision=='p22':
        preview_note+='P22 保留基础的 30 个运动分支。松油门或切换制动时，用上一仿真帧实际执行的油门增加 10 个短时驱动响应分支，共 40 个。交还导航时原有分支已覆盖完整油门范围。道路边界、碰撞和风险场覆盖检查都使用相同的分支。'
    ownership_note=('进入 L2 后的独立规划权持续到受检 NAV 交还，原生影子几何等待即使原等级为 L3，'
        '也可能被本帧已验移动轨迹取代（原等级和原因保留）；双源新鲜度、交通灯及道路/接触硬检查仍执行，'
        '对其他原生硬故障没有通用分类保证。')
    def report(doc):return link(doc,values['report_md'])
    def receipt(doc):return link(doc,values['receipt'])
    def selected_policy_line():return '  --policy-dir "$PWD/'+policy+'" \\\n'
    def status(doc):
        return ('验收日期为 '+values['acceptance_date']+'。冻结 '+revision+' 的六实例七条件结果见[最终报告]('+report(doc)+')。'
            +values['results']+' 该轮属于定向开发与回归，不替代历史 r19 的 46 条件矩阵，'
            '不宣称独立泛化、轨迹更平滑或墙钟实时；新默认入口回执见[验收记录]('+receipt(doc)+')。')

    # Main user guide: one explicit frozen example; historical commands/data
    # retain their original meaning rather than inheriting the new default.
    text=docs[MAIN]
    anchor='  --l2-field --show-bev --no-field-window \\\n'
    if args.revision=='p22':
        text=replace_once(text,'--case GHO_Q09 --condition C0 --port 41000','--case GHO_Q09 --condition C1 --port 41000')
        main_example='上例使用已在 GHO_Q09/C1 验证的默认入口。复现冻结版本可加 `--policy-dir '+policy+'`。'
    else:
        text=replace_once(text,anchor,anchor+selected_policy_line())
        main_example='上例显式绑定验收冻结策略。'
    text=paragraph(text,'`--l2-field`已默认使用r19时序格点规划',
        '`--l2-field` 当前默认启用 L2 横纵向联合规划。'+main_example+
        '复现 r19 须显式加入 `--policy-dir experiments/risk_field_decision`；更早旧 L2 须同时使用 '
        '`--legacy-field-planner --policy-dir experiments/risk_field_decision/baselines/l2_legacy`。'
        +status(MAIN)+' 历史 23 实例、92 格及五个受阻条件仍见[历史 r19 报告]'
        '(results/field_planning_20261113_r19/report_r19_all.md)，不作为本轮覆盖。')
    text=replace_once(text,'默认 P4 仍有 R3 静止车绕行受阻的问题；','该历史 P4 策略仍有 R3 静止车绕行受阻的问题；')
    docs[MAIN]=text

    # Central operating guide: concise control chain, distinct historical
    # batch reproduction, same project simulator/Conda/BEV command.
    text=docs[FIELD]
    text=paragraph(text,'`run_cell.py --l2-field` 默认启用',
        '`run_cell.py --l2-field` 默认启用 L2 横纵向联合规划；正式复现仍显式传入冻结 `--policy-dir`。'
        '规划与 BEV 复用同一 `OccupancyField`：热图显示未来两秒占用势峰值包络，'
        '规划按到达时间检查整车接触并查询风险势。'+status(FIELD))
    first=text.index('```mermaid\n');end=text.index('\n```',first)+4
    text=text[:first]+'''```mermaid
flowchart LR
  S["车端与实际交付的 RSU LiDAR"] --> P["复用融合感知、预测与双端假设"]
  P --> F["同一时序 OccupancyField"]
  F --> R["L2 横纵联合候选与软风险排序"]
  R --> A["整车接触、执行道路与物理映射硬检查"]
  A --> C["L2 几何控制 / 受检 NAV 交还"]
  C --> W["原项目 CARLA 与逐 tick 实测审计"]
  F --> B["BEV 两秒峰值图"]
  W --> B
```'''+text[end:]
    text=replace_once(text,anchor,anchor+selected_policy_line())
    text=paragraph(text,'GHO_Q09 可检查路旁静止车',
        'GHO_Q09 可观察冲突区选轨，换 `--case RTV_Q08` 检查转弯对齐。R3A 的双方都加 '
        '`--adaptive-bypass`；已知包装器、闭包母函数与地图身份会受检，原生诊断保留。'
        'C1 按仿真时钟注入 400ms 路侧交付延迟。每次使用新输出目录。')
    before='## 规划与控制的入口\n\n';after='\n\n实现方法和文献取舍见'
    start=text.index(before)+len(before);end=text.index(after,start)
    text=text[:start]+'''1. 复用 OpenCOOD 车路融合感知、跟踪预测、独立车端/路侧假设和公开导航线，保留来源及实际时钟，不用他车真值删除目标。
2. 五次 Frenet 曲线从实际初始曲率开始，联合搜索横移、过渡长度和速度。名义/快/慢范围内的连续整车 OBB 接触是硬检查；高斯风险、进度和完整空间走廊用于排序，不以高斯尾部单独停车。
3. 同一密集几何的两秒执行前缀、名义、慢界、快界四项道路检查都须通过。合法无标线路口连接采用同 junction 的车身 Driving 网格检查；有限路线末端只可沿唯一合法同向地图后继补足空间支持，不改任务终点。详细采样边界见[联合规划任务书](variants/progressive_l2/L2联合规划任务书.md)。
4. 同帧选轨交给专用 L2 几何控制器，按真实自车物理缓存做曲率前馈和几何追踪。速度控制无积分，`throttle=min(0.75,max(0,(target-speed)/(8*0.2)))`，另保留原制动分支；近低速目标不因上限提高而给大油门。4m/s² 横向搜索上限、8m/s² 快界及 target+1.6m/s 均为工程设置，不是动力学辨识保证。
5. 无通过候选则保持最后实际转向全刹，备份诊断另列。只有原生 L0/L1、keep、公开路线对齐与车身余量合格，且真实 NAV 首舵角及原生目标速度的独立模型通过接触/道路检查，才交还 NAV；原生航点与原指标保留。
6. 8cm 跟踪初始界在首次 L2 前固定；后续实测更新不回填旧证书。逐 50ms 检查实际车身是否在上一决策的事前执行管内。BEV 同帧显示最终等级、实测速度和实际选轨，显示端不 tick；风险场是相对占用势，墙钟性能单独统计。'''+text[end:]
    if map_resolver:
        text=replace_once(text,'详细采样边界见[联合规划任务书]',
            '自 P14 起，普通联合规划也复用既有合法相邻车道查询器：仅当原查询为空、'
            '车道方向/Driving 类型/可跨边界/局部车道几何均合格时补足查询；'
            '不增加全局 adaptive 候选、不放宽余量，原生 False 仍另列。详细采样边界见[联合规划任务书]')
    if terminal_recovery:
        text=replace_once(text,'详细采样边界见[联合规划任务书]',
            'P15 对本帧有效 NAV 在终点耗尽空间支持的情形，限定距原终点 2m 内且同向，'
            '从原路线末段和合法唯一地图后继恢复参考，按自车投影裁去背后支撑；'
            '不吞 stale/invalid 异常，不改导航终点或两秒预测。详细采样边界见[联合规划任务书]')
    if full_body_surface:
        text=replace_once(text,'详细采样边界见[联合规划任务书]',
            (physical_surface_note if initial_margin_recovery else
            'P16 另要求完整有效车身的独立 Driving 面证书：同两秒几何前缀及接触模型同源朝向的采样姿态，'
            '先查精确四角、中心及间距 ≤0.1m 的边界点，再查固定世界 XY 坐标中格距 0.1m、'
            '满足有向矩形包含关系（含边界、无额外容差）的格点，不量化或移动任意查询点；原道路 True 或初始跨界恢复规则均不能绕过它。'
            '可依法跨路口/非路口 Driving 面，原车道权限与实线检查仍保留；这是采样证据。')+
            '详细采样边界见[联合规划任务书]')
    if command_prefix:
        text=replace_once(text,'详细采样边界见[联合规划任务书]',
                          command_prefix_note+'详细采样边界见[联合规划任务书]')
    if preview_ranking:
        text=replace_once(text,'详细采样边界见[联合规划任务书]',preview_note+'详细采样边界见[联合规划任务书]')
    text=paragraph(text,'实现方法和文献取舍见',
        '原始调研见[历史任务书](风险场规划任务书.md)，当前实现见[联合规划说明]'
        '(variants/progressive_l2/README.md)。`--field-planner` 保留为 `--l2-field` 的兼容标志。'
        'r19 使用 `--l2-field --policy-dir experiments/risk_field_decision`；旧 L2 使用 '
        '`--l2-field --legacy-field-planner --policy-dir experiments/risk_field_decision/baselines/l2_legacy`。'
        '旧开关不能代替目录选择，也不能与 progressive 清单混用。未启用 `--l2-field` 的入口保持各自策略。')
    text=replace_once(text,'默认策略继续使用r19；','r20a 历史结果不作为当前默认结果；')
    text=replace_once(text,'先运行约一秒的单元、场景协议和证据回归：','先运行单元、场景协议和证据回归：')
    history='```bash\nbash experiments/risk_field_decision/run_field_campaign.sh'
    text=replace_once(text,history,
        '以下脚本专门复现历史 r19 与旧 L2 的 23 实例、C0/C1、双方共 92 格。'
        '`field_campaign.py` 显式冻结 canonical `experiments/risk_field_decision` 和旧 baseline，'
        '不会跟随单场默认改为联合规划；`field_v1` 是历史批次标签。'
        '当前七条件使用独立计划及冻结策略，见[最终报告]('+report(FIELD)+')，两组不能混合统计。\n\n'+history)
    text=replace_once(text,'随附分组是本轮冻结验证清单','随附分组是该历史批次冻结验证清单')
    text=replace_once(text,'上述31格复用只发生于本轮已导入带哈希回执的结果目录','上述31格复用只发生于历史已导入带哈希回执的结果目录')
    text=replace_once(text,'## 本轮验收结果','## 历史 r19 验收结果')
    text=paragraph(text,'默认入口另在GHO_Q09/C0实跑通过',
        '历史 r19 默认入口曾在 GHO_Q09/C0 额外安全通行 49.95 秒、58 次选轨，'
        '999 个 X11 帧与控制核对通过，见[旧回执](../../results/field_planning_20261113_r19/release/validation.json)。'
        '该记录不计入旧主表，也不是当前默认命令的回执。现在复现须显式 '
        '`--policy-dir experiments/risk_field_decision`。当前[报告 Markdown]('+report(FIELD)+') / '
        '[JSON]('+link(FIELD,values['report_json'])+')按冻结版本分别列完整通行与规定安全等待。')
    docs[FIELD]=text

    text=docs[RESEARCH]
    text=paragraph(text,'BEV 顶部现显示',
        'BEV 显示实际 TrustRisk 等级和同帧实测速度。`run_cell.py --l2-field` 默认启用 L2 横纵向联合规划；'
        '正式复现显式使用 `--policy-dir '+policy+'`。'+status(RESEARCH)+' 原项目 CARLA、'
        'Conda、实时 BEV 与证据见[风险场规划使用说明](风险场规划使用说明.md)。')
    text=paragraph(text,'`run_cell.py --l2-field` 默认使用BEV',
        '历史 r19 的 23 实例、92 格结果与五个受阻条件见[原报告]'
        '(../../results/field_planning_20261113_r19/report_r19_all.md)。复现 r19 显式指定 '
        '`--policy-dir experiments/risk_field_decision`；r20a 是[历史可选策略]'
        '(variants/stable_continuation/README.md)；旧 L2 同时指定 '
        '`--legacy-field-planner --policy-dir experiments/risk_field_decision/baselines/l2_legacy`。'
        '下面 P4 机制、命令和前期可视化为历史记录。')
    text=replace_once(text,'默认运行继续使用根目录的 P4','当时的非 L2 研发入口使用根目录 P4')
    text=replace_once(text,'## 怎样运行','## 怎样运行历史 P4')
    text=replace_once(text,'## 一次决策怎样产生','## 历史 P4 的决策过程')
    text=replace_once(text,'## 当前适用范围','## 历史 P4 适用范围')
    text=replace_once(text,'bash scripts/with_legacy_paths.sh python "$exp/run_cell.py" --case GHO_Q03 \\\n',
        'bash scripts/with_legacy_paths.sh python "$exp/run_cell.py" --case GHO_Q03 \\\n  --policy-dir "$PWD/experiments/risk_field_decision" \\\n')
    text=paragraph(text,'启用 `run_cell.py --l2-field` 运行车路融合预测',
        '当前联合规划、历史 r19/旧 L2 的目录选择与回放统一见[风险场规划使用说明]'
        '(风险场规划使用说明.md)。网页诊断另加 `--view-port 0`。旧双栏窗口和 CARLA 三维回放见 '
        '[历史 L2 显示说明](l2_field/README.md)，其中旧参数和结果不作为当前验收。')
    anchor2='  --l2-field --no-field-window --show-bev --case RTV_Q08 --condition C0 --port 41000 \\\n'
    text=replace_once(text,anchor2,anchor2+selected_policy_line())
    docs[RESEARCH]=text

    docs[STABLE]=paragraph(docs[STABLE],'本目录保存与原生试验',
        '本目录是 r20a 历史冻结可选策略，通过显式 '
        '`--policy-dir experiments/risk_field_decision/variants/stable_continuation` 使用，'
        '不随当前 L2 默认切换。当前联合规划结果见[最终报告]('+report(STABLE)+')。'
        '复现本页 r19 对照须显式 `--policy-dir experiments/risk_field_decision`；'
        'BEV 等级与实测速度属于公共显示。下方数值与七条件范围均为 r20a 历史记录。')

    # Variant documentation retains the detailed implementation and rejected
    # revisions; change only status, exact running snapshot and current plan.
    text=docs[VARIANT]
    text=replace_once(text,text.split('\n\n')[0],
        '**L2 横纵向联合规划。** '+status(VARIANT)+' 使用冻结策略正式复现；工作副本用于继续研发。'
        '计划见[任务书](L2联合规划任务书.md)，实际逐格证据与局限以最终报告为准。')
    text=replace_once(text,'当前 P11 队列运行期间先等待其退出。','确认没有其他评测占用该专用实例。')
    text=replace_once(text,'运行冻结的 P11 策略','运行冻结的 '+revision+' 策略')
    text=replace_once(text,'results/progressive_l2_20261117/policies/p11',policy)
    text=replace_once(text,'选轨后由 L2 几何控制器持续负责路径；',ownership_note)
    text=replace_once(text,'无法选出通过检查的移动轨迹时，保持最后实际转向并全刹。',
        '专用控制为物理曲率前馈与几何追踪；速度无积分，油门为 '
        '`min(0.75,max(0,(target-speed)/(8*0.2)))`，制动保持原分支。'
        'P13 仅将 P12 的通用油门上限由 0.35 改为 0.75，目标不超过 0.3m/s 时输出不变；'
        '不含场景特例。无法选出通过检查的移动轨迹时，保持最后实际转向并全刹，备份诊断如实保留。')
    text=replace_once(text,'原生 False 诊断单独保留，不改成原生 True。',
        '原生 False 诊断单独保留，不改成原生 True。P12 另严格验证 adaptive-bypass '
        '包装器、闭包母函数及 LaneFootprintMap 身份；派生与原检查共用该包装地图，调用后恢复上下文。')
    if map_resolver:
        text=replace_once(text,'调用后恢复上下文。',
            '调用后恢复上下文。自 P14 起，同一已固定身份的查询器也用于普通联合规划的派生道路检查，'
            '补足 CARLA 原查询为空、但既有方向/Driving 类型/可跨边界/局部车道几何均允许的相邻车道。'
            '仍只使用原有 LaneFootprintMap 规则，不放宽接触或道路余量，不全局启用 adaptive-bypass 候选，'
            '不把任意空查询直接投到最近车道；原生原始 False 诊断保留。')
    if terminal_recovery:
        text=replace_once(text,'不改导航任务终点或两秒预测时域。',
            '不改导航任务终点或两秒预测时域。P15 只在本帧有效 NAV 返回空或不足两点时尝试终点恢复，'
            '不捕获或洗掉 stale/invalid 异常；自车距固定发布终点须不超过 2m、方向与原末段夹角不超过 20°。'
            '参考来自原路线最后 16m 附近的原始后缀和既有最多 15m 唯一同向非路口地图后继，'
            '按自车对该公开折线的最近投影裁去背后点，再在原折线段内插向前采样；分支、路口或坏锚点整次拒绝。'
            '恢复只补空间支持，所有建场、接触、四项道路、执行与审计检查继续运行。')
    if full_body_surface:
        text=replace_once(text,'原生原始 False 诊断保留。',
            '原生原始 False 诊断保留。'+(physical_surface_note if initial_margin_recovery else
            'P16 独立检查完整有效车身的 Driving 面覆盖，'
            '同两秒密集几何前缀、名义/慢/快时序姿态与接触模型共用朝向；'
            '查询精确四角、中心和间距 ≤0.1m 的边界点，内部采用固定世界 XY 坐标的 0.1m 格点，'
            '按有向矩形包含关系（含边界、无额外容差）筛选，不量化或移动查询点。'
            '即使旧道路检查返回 True，完整车身证书 False 仍必须拒绝移动及 NAV 交还；'
            '制动/应急也保存同证书，False 备份不冒称安全。允许同高合法 Driving 面跨路口/非路口，'
            '不放宽既有边界权限或实线检查；采样覆盖不等于连续多边形包含证明。'))
    if command_prefix:
        text=replace_once(text,'这是采样覆盖证据，不是连续多边形包含或动力学保证。',
            '这是采样覆盖证据，不是连续多边形包含或动力学保证。'+command_prefix_note)
    if preview_ranking:
        text=replace_once(text,'原两秒接触、四项道路与物理车身复合检查不变；30 分支与已校准误差不是连续动力学或所有车辆工况保证。',
            '原两秒接触、四项道路与物理车身复合检查不变；30 分支与已校准误差不是连续动力学或所有车辆工况保证。'+preview_note)
    text=paragraph(text,'历史失败全部保留：',
        '历史失败原件保留：[P2](../../../../results/progressive_l2_20261117/P2_REJECTED.json) '
        '碰撞；P4/P5/P6/P7 阻塞或审计失败，P7 停在 92.405% 是有限公开路线不足以生成最小 6m 过渡，'
        '并非该次证据审计失败。P8 未形成全条件通过；'
        '[P9](../../../../results/progressive_l2_20261117/P9_REJECTED.json) 发生事前管越界；'
        '[P10](../../../../results/progressive_l2_20261117/P10_REJECTED.json) 窄框组场错误；'
        '[P11](../../../../results/progressive_l2_20261117/P11_REJECTED.json) R3 道路包装器身份拒绝，'
        '开发中止不算成功。[P13](../../../../results/progressive_l2_20261117/P13_REJECTED.json) '
        '在 CUT 加速后遇道路查询空缝，部分运行中止，不计任务成功且未跑完七条件。'
        '[P14](../../../../results/progressive_l2_20261117/P14_REJECTED.json) 原生虽完成 100% 路线，'
        '但末帧参考耗尽导致证书缺失，evidence/task 失败，仍不计安全规定任务成功。'
        '[P15](../../../../results/progressive_l2_20261117/P15_REJECTED.json) 的 CUT 单格通过，'
        '但 RTV 出现实际车身越界并开发中止；执行管内并不等于道路内，该版未通过全部七条件。'
        'P12 七条件安全里程碑单独归档于 '
        '[P12 报告](../../../../results/progressive_l2_20261117/analysis_freeze/p12_final/report_p12.md)，'
        '其 CUT/RTV 通行变慢是后续通用油门限幅优化的开发依据。不同版本结果不拼接、不追认旧失败。')
    if initial_margin_recovery:
        text=replace_once(text,'P12 七条件安全里程碑单独归档于 ',
            '[P16](../../../../results/progressive_l2_20261117/P16_REJECTED.json) '
            'RTV 在当前有效车身余量已接触道路边界时停滞，开发中止于 57.39%，'
            '该部分运行无实际碰撞/越界但任务未完成，不计成功；P17 的受限恢复仍需新七条件验收。'
            'P12 七条件安全里程碑单独归档于 ')
    if command_prefix:
        text=replace_once(text,'P17 的受限恢复仍需新七条件验收。','该版未通过七条件验收。')
        text=replace_once(text,'P12 七条件安全里程碑单独归档于 ',
            '[P17](../../../../results/progressive_l2_20261117/P17_REJECTED.json) '
            '未完成 RTV，物理车身侧边越界暴露了后轴到车身原点运动与路径证书的差异；'
            '该失败保留为 P18 开发及前置误差校准来源，不计成功。P12 七条件安全里程碑单独归档于 ')
    if preview_ranking:
        text=replace_once(text,'P12 七条件安全里程碑单独归档于 ',
            '[P18](../../../../results/progressive_l2_20261117/P18_REJECTED.json) '
            'RTV 后段反复低速启停、未完成路线而开发中止，不作为完整通行或七条件成功；'
            'P19 的移动出口仅有离线开发证据，仍须新原生验收。P12 七条件安全里程碑单独归档于 ')
    if final_command:
        text=replace_once(text,'P19 的移动出口仅有离线开发证据，仍须新原生验收。',
            '[P19](../../../../results/progressive_l2_20261117/P19_REJECTED.json) '
            'RTV 部分运行在第464步发现轻刹车被原执行器归零，规划与实际控制身份不一致；开发中止，未计成功。'+
            ('P20 增加了最终命令归一化。P20 的 R3 绕行超出了规定车道，P21 的 GHO_Q08/C1 低估了制动初段的车身前移。当前使用 P22 的独立评测记录。'
             if args.revision=='p22' else 'P20 使用最终归一化控制并重新完成全部七条件验收。'))
    text=paragraph(text,'通过全部安全及任务检查后，才由',
        '实际轨迹由[只读统计器](../../../../results/progressive_l2_20261117/trajectory_metrics.py)'
        '从 50ms 自车记录提取，只对双方安全完整通行做配对；完整路线与 SAFE_HOLD 分开。'
        '不输出未经验证的 jerk，不把转向命令当真实轮角；准确效果和退步见[最终报告]('+report(VARIANT)+')。')
    docs[VARIANT]=text

    text=docs[TASK]
    text=replace_once(text,text.split('\n\n')[0],
        '**目标：在 TrustRisk L2 中积极联合规划横纵向运动，以原项目 CARLA 的实际任务、道路、'
        '控制和执行证据验收，减少无效等待。** '+status(TASK)+' 运行方法见[README](README.md)。')
    text=replace_once(text,'规划和 L2 几何控制共用 NAV 安装时真实自车转向物理缓存。',
        '规划和 L2 几何控制共用 NAV 安装时真实自车转向物理缓存。'
        'P13 仅将通用油门上限 0.35→0.75，保持无积分 `error/(8*0.2)` 限速、制动及全部规划界；'
        '目标 ≤0.3m/s 输出不变。同状态对照不能代替新原生验证。')
    text=replace_once(text,'可选 NAV 交还须原生 L0/L1、',ownership_note+'可选 NAV 交还须原生 L0/L1、')
    if map_resolver:
        text=replace_once(text,'后续原检查继续执行。',
            '后续原检查继续执行。P14 将同一固定身份的既有 LaneFootprintMap 复用于普通派生道路检查，'
            '只解析原查询为空但合法相邻 Driving 车道方向、边界权限及局部几何均合格的空缝；'
            '不修改原生诊断、不减余量、不全局启用 adaptive 候选。')
    if full_body_surface:
        text=replace_once(text,'不修改原生诊断、不减余量、不全局启用 adaptive 候选。',
            '不修改原生诊断、不减余量、不全局启用 adaptive 候选。'+
            (physical_surface_note if initial_margin_recovery else
            'P16 以独立完整有效车身 Driving 面证书作附加硬条件，覆盖同两秒几何前缀和接触同源姿态，'
            '检查精确四角、中心、间距 ≤0.1m 的边界点，以及固定世界 XY 坐标中格距 0.1m、'
            '满足有向矩形包含关系（含边界、无额外容差）的格点，不量化或移动任意查询点；'
            '旧原生 True 或 straddling 恢复不能容忍完整车身失败。'
            '同高合法 Driving 面可跨路口边界，原车道权限/实线仍硬检查；'
            '移动与 NAV 交还必须该证书 True，制动/应急 False 如实单列。'))
    if command_prefix:
        text=replace_once(text,'这是采样覆盖证据，不是连续多边形包含或动力学保证。',
            '这是采样覆盖证据，不是连续多边形包含或动力学保证。'+command_prefix_note)
    if preview_ranking:
        text=replace_once(text,'原两秒接触、四项道路与物理车身复合检查不变；30 分支与已校准误差不是连续动力学或所有车辆工况保证。',
            '原两秒接触、四项道路与物理车身复合检查不变；30 分支与已校准误差不是连续动力学或所有车辆工况保证。'+preview_note)
    if terminal_recovery:
        text=replace_once(text,'不外推直线、不改评测终点；',
            'P15 对本帧有效 NAV 的空/不足两点参考，仅在自车距固定终点 ≤2m、'
            '与原末段同向（夹角 ≤20°）时，从原后缀与上述合法地图延伸恢复；'
            '先按自车最近投影裁掉背后支撑，只在已知折线内插向前采样。'
            'stale/invalid 不转入恢复，分支、路口、坏终点锚点整次拒绝。'
            '不外推直线、不改评测终点；')
    text=replace_once(text,'碰撞、阻塞、越界、时钟、控制或证书缺失即拒绝该版，',
        '碰撞、完整路线任务受阻、越界、时钟、控制或证书缺失即拒绝该版；'
        'SAFE_HOLD 按预定安全等待端点判定，不以原生 Agent got blocked 名称单独否决，也不冒充完整路线。')
    start=text.index('本轮覆盖 6 个既有实例、7 个已声明条件，')
    end=text.index('\n\n**硬验收：**',start)
    order_path='results/progressive_l2_20261117/'+revision+'_ORDER.json'
    order=json.loads((ROOT/order_path).read_text())['cells']
    focus={'CUT_Q01':'横向跟踪、合法车道查询、终点支持与高油门后制动事前管',
        'RTV_Q08':'转弯、低速控制、窄框及 BEV 对齐',
        'R3A_F01':'左绕行、合法包装地图与终点空间支持',
        'GHO_Q09':'冲突区等待与仿真交付时钟',
        'GHO_Q08':'另一实例延迟回归','R2A_F01':'停止位置、观察窗口及无危险释放'}
    lines=['本轮覆盖 6 个既有实例、7 个已声明条件，属于开发与回归。'+revision+
        ' 使用同一冻结源码重新运行全部条件，不拼接 P12 或中止版本成绩。顺序见 ['+
        revision+'_ORDER.json]('+link(TASK,order_path)+')。','',
        '| 顺序 | 场景 | 条件 | 重点 | 任务终点 |','|---|---|---|---|---|']
    for number,(case,condition) in enumerate(order,1):
        endpoint='协议 SAFE_HOLD，不冒充完成路线' if case=='R2A_F01' else '完整路线'
        lines.append('| {} | {} | {} | {} | {} |'.format(number,case,condition,focus[case],endpoint))
    table='\n'.join(lines)
    text=text[:start]+table+text[end:]
    text=replace_once(text,'所有原始数据和固定源码保留。P11 的',
        '[P11](../../../../results/progressive_l2_20261117/P11_REJECTED.json) 在 R3 因包装器身份失败而中止；'
        '[P13](../../../../results/progressive_l2_20261117/P13_REJECTED.json) 仅 CUT 部分中止，不计成功；'
        '[P14](../../../../results/progressive_l2_20261117/P14_REJECTED.json) 原生完成但末帧参考耗尽、'
        '证书不完整，evidence/task 失败，不计规定任务成功；'
        '[P15](../../../../results/progressive_l2_20261117/P15_REJECTED.json) CUT 单格通过但 RTV 实际越界，'
        '执行管采样检查未违例仍不能替代完整车身道路约束，未完成七条件；'
        '[P12 安全里程碑](../../../../results/progressive_l2_20261117/analysis_freeze/p12_final/report_p12.md)'
        '七条件通过但 CUT/RTV 通行变慢，保持独立归档。所有原始数据和固定源码保留。P11 的')
    if initial_margin_recovery:
        text=replace_once(text,'[P12 安全里程碑]',
            '[P16](../../../../results/progressive_l2_20261117/P16_REJECTED.json) '
            '在 RTV 当前跟踪余量已贴近道路边界时停滞，57.39% 开发中止，不计成功；'
            'P17 必须使用新完整七条件结果，不拼接该部分运行。[P12 安全里程碑]')
    if command_prefix:
        text=replace_once(text,'P17 必须使用新完整七条件结果，不拼接该部分运行。',
                          'P18 必须使用新完整七条件结果，不拼接该部分运行。')
        text=replace_once(text,'[P12 安全里程碑]',
            '[P17](../../../../results/progressive_l2_20261117/P17_REJECTED.json) '
            'RTV 未完成，侧边越界揭示首控制车身运动未被路径车身覆盖；失败仅作 P18 开发/校准来源，'
            '不追认为成功。[P12 安全里程碑]')
    if preview_ranking:
        text=replace_once(text,'[P12 安全里程碑]',
            '[P18](../../../../results/progressive_l2_20261117/P18_REJECTED.json) '
            'RTV 反复启停后开发中止，未完成路线或七条件，不计成功；P19 必须使用独立新原生结果。'
            '[P12 安全里程碑]')
    if final_command:
        text=replace_once(text,'P19 必须使用独立新原生结果。',
            '[P19](../../../../results/progressive_l2_20261117/P19_REJECTED.json) '
            '因末级小刹车归零导致实际命令不匹配而拒绝，部分路线不计成功；P20 必须使用独立新原生结果。')
    if int(args.revision[1:])>=21:
        text=replace_once(text,'P20 必须使用独立新原生结果。','P20 的 R3 绕行超出规定车道，未通过验收。P21 的结果取自新一轮原生仿真。')
    if args.revision=='p22':
        text=replace_once(text,'P21 的结果取自新一轮原生仿真。',
            'P21 在 GHO_Q08/C1 的油门切换后低估了实际前移距离，第六项未通过。P22 的验收单独使用本版七项原生运行。')
    docs[TASK]=text
    return docs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--revision',default='p22')
    p.add_argument('--final',action='store_true')
    p.add_argument('--report-json');p.add_argument('--report-md');p.add_argument('--release-receipt')
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if not re.fullmatch(r'p[1-9][0-9]*',args.revision):
        raise ValueError('Expected a numeric progressive revision such as p16')
    before={name:(ROOT/name).read_text() for name in EXPECTED}
    for name,h in EXPECTED.items():
        if sha(ROOT/name)!=h:
            raise ValueError('A reviewed document changed; rebase the patch: '+name)
    values=final_values(args);after=build(args,values,before)
    if args.final and any('__PENDING_' in s or '〔待填：' in s for s in after.values()):
        raise ValueError('Unresolved release placeholders')
    bash_checks=0
    for name,text in after.items():
        for block in re.findall(r'```bash\n(.*?)\n```',text,re.S):
            subprocess.run(['bash','-n'],input=block,text=True,check=True)
            bash_checks+=1
    chunks=[]
    for name in EXPECTED:
        for line in difflib.unified_diff(before[name].splitlines(True),after[name].splitlines(True),
                fromfile='a/'+name,tofile='b/'+name):
            # difflib omits the marker needed by git/patch when a reviewed
            # existing Markdown file lacks a final newline.
            chunks.append(line if line.endswith('\n') else line+'\n\\ No newline at end of file\n')
    patch=''.join(chunks)
    default_name='release_docs_'+args.revision+('.final.patch' if args.final else '.pending.patch')
    out=(args.output or HERE/default_name).resolve()
    if HERE not in out.parents:
        raise ValueError('Write the prepared artifact inside this research root')
    if out.exists():
        raise ValueError('Preserve existing prepared artifact: '+str(out))
    out.write_text(patch)
    manifest=dict(status='FINAL_PATCH_PREPARED_NOT_APPLIED' if args.final else 'PENDING_NOT_APPLIED',
        revision=args.revision,current_default_unchanged=True,never_writes_guides=True,
        source_script_sha256=sha(Path(__file__)),patch_sha256=sha(out),
        evidence_variables=values,bash_blocks_syntax_checked=bash_checks,
        documents={n:dict(before_sha256=EXPECTED[n],prepared_sha256=hashlib.sha256(after[n].encode()).hexdigest()) for n in EXPECTED},
        root_apply_note='Apply only after the final report, actual default switch and new default-entry native smoke. Historical r19/legacy/non-L2 commands remain explicit. No guide/default is modified by this generator.')
    out.with_suffix(out.suffix+'.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    for n,h in EXPECTED.items():
        if sha(ROOT/n)!=h:
            raise ValueError('Unexpected document mutation: '+n)
    print(out);print(json.dumps(dict(status=manifest['status'],documents=len(EXPECTED),bash_blocks=bash_checks)))


if __name__=='__main__':
    main()
