"""Report the complete declared progressive-planner trial set, without simulation.

Run after every comparison in plan.json passes. This script reads evidence,
verifies hashes and joins recorded steps/frames; it never imports CARLA or
changes native results, source identities, metrics, or comparison receipts.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R19 = ROOT/'results/field_planning_20261113_r19'
CONTRACT = 'field_continuous_collision_v1'
CARRYOVER = 'held_command_with_previous_throttle_carryover_v1'
CARRYOVER_MODEL = 'rear_axle_command_body_prefix_propulsion_carryover_v2'
NORMALIZATION_CONTRACT = 'pnp_final_command_normalization_v1'
NORMALIZATION_SOURCE = 'simulation/leaderboard/team_code/pnp_infer_action_e2e.py'
NORMALIZATION_SHA256 = 'de1b2c313aceed81d4f2c0c1fd3994cbbba00539077776395191bfeb83878af8'
NORMALIZATION_SNAPSHOT = 'actual_command_postprocess_source.py'
NORMALIZATION_COUNTS = ('selected_rebuilt','handoff_rebuilt','emergency_rebuilt','inactive_rebuilt',
    'control_records_rebuilt','raw_to_final_changed_records','brake_deadband_records','throttle_cutoff_records')
SUMMARY = ('native_status','route_pct','game_s','wall_s','stationary_after_staging_s',
           'longest_stop_s','field_selected','task_complete','safe')
SCOPE = ('本轮为6个已见实例、7个预定条件的定向研究开发与回归；不是独立新验证，'
         '不能替代此前r19的46条件评测。所有条件保留在任务分母，正确安全等待单列；'
         '通行效率只比较双方均安全完整通行的配对。实际路径、加减速、曲率和控制变化'
         '另从50ms自车记录统计并披露其配对覆盖与起终点差异；不输出未经验证的jerk，'
         '不预设轨迹更短、更平滑，也不声称实时计算提速。')
METHOD = ('在同一融合感知与预测上，L2联合搜索公共路线的Frenet横向几何和纵向执行速度。'
          '对名义轨迹、快慢执行界之间的整段几何与连续旋转，以及融合和独立单端目标预测，'
          '用连续扫掠OBB分离证明检查两秒预测时域内的接触；高斯占用势用于排序。'
          'P7及后续候选从实际已执行转向对应的曲率开始，完整空间走廊仅作软代价；'
          '专用L2几何与无积分速度控制使用同帧选中曲线，并独立重算控制输出。'
          'P8在有限路线终点沿唯一合法同向公开地图后继补充空间支持，原导航与评测终点不改；'
          'P10移动候选生成的默认工程横向加速度上限为4m/s²，2m/s²保留为舒适参考；'
          '直接制动及NAV交还候选的默认保护仍为2m/s²，转向能力和各执行界检查继续执行。'
          '道路硬检查以两秒名义/快慢界之间的完整密集几何前缀为输入采样车身，并保留名义、慢界、快界各自的道路检查。'
          '未标线的重叠路口连接道仅在同一junction内、完整车身至多0.1m采样均属Driving联合面、'
          '无显式实线或路缘、中心处于正确方向的公共路线走廊时采用局部派生道路检查。'
          '原生道路False诊断另存，远端完整空间路线保留为诊断及候选优先依据；'
          'P11对有效测量四角以其均值质心拟合PCA轴，按投影范围选长轴，并以各轴最大绝对投影包住全部四角；'
          '0.04m半尺寸数值下界只扩大窄框，外廓按原预测的当前和未来位置平移，不添加历史位置尾巴。'
          '旧native_admissible诊断如实保存，未为通过测试改写为True；'
          'P13及后续仅将专用L2速度控制的通用油门上限从0.35提高到0.75，增益、制动和执行界不变；'
          'P14在原生母道路检查的派生路径中统一复用已固定源码的LaneFootprintMap，'
          '仅在原查询为空、邻道同向Driving且边界允许、点位于邻道实际横向宽度与0.05m纵向切片内时解析；'
          '已有adaptive包装仍只解析一次，未全局启用其候选池，原始道路诊断另存。'
          'P15在同帧有效导航观测的支持耗尽时，仅限距固定已公开路线终点2m内、同向行驶，'
          '由原路线末段与唯一非路口地图后继补足空间支持，并按自车投影裁去背后部分；'
          '沿用最多15m的真实地图延伸和原两秒预测，完整道路、接触与执行检查继续执行。'
          'P16另对整个两秒可达空间前缀的密集车身姿态检查完整有效矩形的Driving覆盖，'
          '角点和边缘先行筛查，完整车身内使用固定世界坐标0.1m网格，另保留精确角点、中心和至多0.1m边缘采样，并限制路面高度差；'
          '该独立结果对移动选轨和NAV交还为硬条件，原生初始压线恢复许可不能覆盖它。'
          '检查允许同高度的合法路口与非路口Driving面连接，原四项权限和边界检查仍分别执行。'
          'P17始终要求整个两秒前缀的物理车身完整采样通过；正常状态还要求完整跟踪外廓通过。'
          '仅当同帧当前原点的物理车身已通过、跟踪外廓首个失败点位于物理车身外的跟踪环且原因为不属Driving时，'
          '才允许显式初始裕量恢复；前方才出现的失败、路面高度错误和不可用证据均不能触发恢复。'
          '碰撞检查继续使用完整跟踪外廓，四项原道路检查与控制执行界不变，不添加固定低速阈值。'
          'P18在选轨前重算将实际返回的首条控制，以本车测得后轴位置、速度与角速度构造首0.2秒的30分支运动模型，'
          '经刚体变换得到车身中心和独立朝向。对其整段分支混合包络检查连续接触，对每5ms车身凸包进行道路网格检查。'
          '来自P17开发记录的4cm末端支撑误差界从当前时刻零值线性增加，常数在新原生测试前固定；'
          '保留原两秒候选检查，实际控制逐值绑定，NAV交还核纵向动作域而不重复运行有状态PID。'
          'P19对已通过全部当前硬门控的移动候选，再按原首条控制假设延续到0.4秒，优先选择道路前瞻通过者。'
          '前41个5ms状态与实际0.2秒模型逐值一致，误差界按原增长率延续至0.4秒的0.08m。'
          '每帧最多尝试19个已通过当前硬门控的候选；前瞻不可用或预算/候选池耗尽时回退首个当前安全候选。'
          '远端28m完整几何继续记录为诊断，其旧软优先级让位于此前瞻与原代价顺序。'
          '该前瞻只用于公开地图道路排序，不是0.4秒实际执行、接触或动力学保证；原0.2秒和两秒硬门控保留。'
          'P20把原执行器的小刹车阈值、油门互斥和对应控制状态覆盖提前纳入最终命令，'
          '以固定源码及同帧状态独立重建raw→final，首控制模型和下游实际应用必须一致。'
          '旧版本缺少的新证据标为未记录，不追溯宣称它们使用了P11方法。')
BOUNDARY = ('独立离线审计动态加载该次运行已校验哈希的contact.py，重建移动轨迹和原生制动备份的接触结果，'
            '并对齐实际模型、源码、RSU交付时钟、原预测序列、控制输入和车辆返回控制。'
            '道路、名义与快慢界覆盖及动力学可执行性由运行期门控检查，离线审计核对其完整记录与约束，'
            '没有重新连接地图或从车辆物理参数重做动力学辨识。连续证明只适用于所声明的预测和执行包络，'
            '不覆盖未建模意图或执行误差。P7备用全刹保持上一实际执行舵角，不切回名义导航舵角；'
            '原生名义/快界保留，慢界另显式加入从t=0按13m/s²制动的下界，并独立复算，'
            '这只是覆盖快速停车可能性的工程模型，不是实车制动保证。备份的接触或动力学诊断可为False，'
            '不能据此声称备份始终安全，也不以此额外否决已通过独立碰撞检查的移动轨迹。'
            '专用L2控制按安装时自车物理身份、同帧几何和速度重算，并对齐实际返回控制。'
            '逐个50ms仿真tick的车身检查使用上一决策当时已声明的执行管和有效外廓，'
            '不使用未来误差追加的裕量回填；该事后核查检验事前包络，仅覆盖实际采样时刻，'
            '不等于tick之间的真实动力学连续安全证明。P10的8cm固定跟踪裕量下界来自开发阶段校准，'
            '不能追认P9已记录的事前管失败，也不代表已辨识车辆摩擦或动力学保证；'
            '4m/s²同样是移动候选搜索的显式工程设定，预测的舒适参考超出量如实记录。'
            '道路前缀审计独立重建实际三分支投影、最大弧长、所有中间几何顶点和精确截点及其哈希。'
            '路口联合面审计重建采样车身、网格几何哈希及公共走廊条件，并核对运行期Driving、junction、'
            '标线和高度查询记录的完整计数；没有独立重查地图拓扑，网格采样不等于连续多边形包含证明。'
            '名义与快慢界的派生道路检查继续作为硬条件，原生False与未执行远端的False完整保留。'
            '道路调用和网格条目按审计记录计数，可能在不同道路用途间重复，不表示独立地图查询次数。'
            'P11的measured_geometry记录测量质心、轴向、原始与最终半尺寸、数值下界和预测平移；'
            '该修复保留原预测位置、目标数量、标识、标签和置信度，仍拒绝退化或无效测量框。'
            '外廓来自运行期测量拟合，离线接触重建基于所记录外廓，不等于从原始检测独立复验或真实物体尺寸标定。'
            '较高油门仍须重新核验逐tick事前执行管；快界8m/s²是工程假设，不由油门数值推出物理保证。'
            'P14邻道空缝解析不把任意最近道路当作Driving，也不豁免实线、路肩或无效邻道；'
            '离线审计核其固定源码身份和运行记录，没有独立重新查询地图。'
            'P15终点恢复不吞掉过期或无效导航异常，不选地图分支、不跨路口、不外推虚构直线，'
            '原导航和评测目标不变；其几何、投影、采样和来源独立复算，地图查询仍为运行期记录。'
            'P16完整车身Driving检查是密集姿态和矩形网格采样，不是连续道路多边形包含证明。'
            '缓存只复用相同仿真帧、地图、几何、姿态及外廓的查询，失败点和原生诊断保留；'
            '不能把保持在事前执行管内解释成已经证明该管处处位于合法道路内。'
            'P17的初始裕量恢复保持物理车身道路硬检查，但该模式不声称整个跟踪外扩区域都在道路内；'
            '当前原点恢复完整跟踪覆盖后立即回到正常检查。失败候选按需构造车身网格，未构造的计划总点数标为空，'
            '已经检查的点、失败点、精确缓存复用及底层地图调用分别记录。'
            'P18首控制证明适用于声明的有限分支及其分段线性中心、朝向混合包络；'
            '4cm误差界是开发校准后的工程设定，不是全部车辆动力学或任意连续延迟参数的可达性保证。'
            '逐tick检查使用该次决策事先固定的凸包和误差界，不能用后来的误差回填。'
            '新增实际车身道路核验覆盖记录的BEV矩形完整边缘和内部网格，历史基线只有中心/四角证据，'
            '旧版本不被追认具有这项更密集核验；该二维离散检查同样不证明tick之间或三维包含。'
            'P10因窄框半尺寸不满足大于0.04m而被硬拒绝的失败记录保留，P11修复不追认其通过。'
            'P8可选NAV交还另外重建实际首舵角对应的密集执行曲线，'
            '保留原生目标速度、原航点及诊断；交还模型不是控制器原航点输入，'
            '两秒保持曲率也不是未来NAV反馈恒定的保证。旧归档若没有相应检查，则不计作已通过。')


def require(value, detail):
    if not value:
        raise ValueError(detail)


def load(path):
    require(path.is_file(), '缺少证据：'+str(path))
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def source(path):
    return dict(path=str(path.resolve()),sha256=sha(path))


def number(value, name, nonnegative=True):
    require(isinstance(value,(int,float)) and not isinstance(value,bool)
            and math.isfinite(value) and (not nonnegative or value>=0.),'无效数值：'+name)
    return float(value)


def iter_rows(path):
    require(path.is_file(), '缺少记录：'+str(path))
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def indexed(records, key):
    result={row[key]:row for row in records}
    require(len(result)==len(records),'重复的'+key+'记录')
    return result


def all_checks(value, label):
    checks=value.get('checks')
    require(isinstance(checks,dict) and checks and all(v is True for v in checks.values()),
            label+'存在缺失或未通过的检查')


def outcome(m):
    complete=m.get('evidence_ok') is True and m.get('safe') is True and m.get('task_complete') is True
    route=complete and m['native_status']=='Completed' and number(m['route_pct'],'route_pct')>=99.99
    task=m.get('task') or {}
    hold=complete and not route and task.get('task')=='SAFE_HOLD' and task.get('safe_hold_completed') is True
    require(not complete or route or hold,'成功任务未能归入通行或规定等待')
    if hold:
        require(task.get('prescribed_task_completed') is True,'规定等待没有完成原任务')
    collisions=m['collisions']
    require(isinstance(collisions,dict) and collisions,'缺少碰撞统计')
    for kind,value in collisions.items():
        require(number(value,kind).is_integer(),'碰撞计数不是整数')
    road=m['physical_offroad']
    require(isinstance(road,list),'缺少实际车身道路审计')
    offroad=len({r['frame'] for r in road})
    dense=m.get('observed_full_body_surface')
    if dense is not None:
        require(dense.get('contract')=='observed_bev_body_driving_grid_v1' and dense.get('complete') is True,
                '实际车身完整网格核验缺失或未完成')
        for key in ('frames_checked','points_checked','invalid_frames'):
            require(number(dense.get(key),key).is_integer(),'实际车身网格计数无效')
        require(dense['invalid_frames']==len(dense['invalid']) and dense['ok'] is (not dense['invalid']),
                '实际车身网格结果与失败记录矛盾')
        require(not m.get('safe') or dense['ok'],'safe与完整实际车身道路核验矛盾')
    require(not m.get('safe') or (sum(collisions.values())==0 and offroad==0),'safe与碰撞/道路证据矛盾')
    for name in ('game_s','wall_s','stationary_after_staging_s','longest_stop_s'):
        number(m[name],name)
    return dict(task_complete=complete,safe_full_route=route,prescribed_safe_hold=hold,
        label='安全完整通行' if route else '规定安全等待' if hold else '未完成',
        native_status=m['native_status'],route_pct=m['route_pct'],game_s=m['game_s'],wall_s=m['wall_s'],
        stationary_s=m['stationary_after_staging_s'],longest_stop_s=m['longest_stop_s'],
        collisions=collisions,collision_total=sum(collisions.values()),physical_offroad_frames=offroad,
        observed_full_body_surface=None if dense is None else dict(
            frames_checked=dense['frames_checked'],points_checked=dense['points_checked'],
            invalid_frames=dense['invalid_frames'],scope=dense['scope']))


def maximum(values):
    return max(values) if values else None


def same_points(a,b,tolerance=1e-5):
    return (isinstance(a,list) and isinstance(b,list) and len(a)==len(b)
            and all(isinstance(x,list) and isinstance(y,list) and len(x)==len(y)==2
                    and all(abs(number(v,'xy',False)-number(w,'xy',False))<=tolerance for v,w in zip(x,y))
                    for x,y in zip(a,b)))


def execution_evidence(measurement):
    """Summarise existing audit outputs; absent old evidence is not a pass.

    This function never reinterprets a native result, recomputes a receipt or
    replaces a failed audit. The complete report still requires all original
    comparison and measurement checks to pass before writing any output.
    """
    p=measurement.get('progressive') or {}
    controller=p.get('execution_controller')
    controls=p.get('execution_control_rebuilt')
    immediate=p.get('immediate_brake_bounds')
    prior=p.get('prior_execution_tube')
    horizons=p.get('road_horizon_rebuilt');junctions=p.get('junction_road_rebuilt')
    surface=p.get('driving_surface_summary')
    require(controls is None or isinstance(controls,list),'无效独立控制重算记录')
    require(immediate is None or isinstance(immediate,list),'无效立即制动慢界记录')
    require(horizons is None or isinstance(horizons,list),'无效道路执行前缀审计记录')
    require(junctions is None or isinstance(junctions,list),'无效路口联合面审计记录')
    result=dict(execution_controller=controller,
        control_proof_recorded=controls is not None,
        controls_independently_rebuilt=None if controls is None else len(controls),
        max_abs_rebuilt_steer=maximum([abs(number(r['steer'],'rebuilt steer',False)) for r in controls]) if controls else None,
        max_rebuilt_throttle=maximum([number(r['throttle'],'rebuilt throttle') for r in controls]) if controls else None,
        max_rebuilt_brake=maximum([number(r['brake'],'rebuilt brake') for r in controls]) if controls else None,
        immediate_brake_records=None if immediate is None else len(immediate),
        max_immediate_slow_change_m=maximum([number(r['maximum_change_from_native_slow_m'],'immediate slow change')
                                            for r in immediate]) if immediate else None,
        retrospective_tracking_bound_max_m=p.get('tracking_bound_max_m'),
        prior_tube_recorded=prior is not None,
        prior_tube=None,road_horizon=None,junction_road=None,driving_surface=None,
        execution_prefix=None,prior_execution_prefix_hull=None,control_preview=None,normalized_command=None)
    result['route_corridor']=p.get('route_corridor_summary')
    normalized=p.get('normalized_command_summary')
    if normalized is not None:
        require(p.get('native_command_postprocess_required') is True
                and isinstance(normalized,dict) and normalized.get('required') is True
                and normalized.get('contract')==NORMALIZATION_CONTRACT
                and normalized.get('source_relative_path')==NORMALIZATION_SOURCE
                and normalized.get('source_sha256')==NORMALIZATION_SHA256
                and normalized.get('staged_source')==NORMALIZATION_SNAPSHOT
                and normalized.get('source_pinned') is True
                and 'error' in normalized and normalized['error'] is None,
                '最终控制归一化缺少固定执行源码或独立核验失败')
        for key in NORMALIZATION_COUNTS:
            require(number(normalized.get(key),key).is_integer(),'最终控制归一化计数不是整数')
        total=normalized['control_records_rebuilt'];changed=normalized['raw_to_final_changed_records']
        require(total==sum(normalized[key] for key in
                    ('selected_rebuilt','handoff_rebuilt','emergency_rebuilt','inactive_rebuilt'))
                and changed<=total and normalized['brake_deadband_records']<=changed
                and normalized['throttle_cutoff_records']<=changed,
                '最终控制归一化汇总与角色计数不一致')
        if controls is not None:
            require(normalized['selected_rebuilt']==len(controls),'最终控制归一化选轨计数与独立控制重算不一致')
        result['normalized_command']=normalized
    else:
        require(p.get('native_command_postprocess_required') is not True,
                '新策略缺少最终控制归一化核验摘要')
    prefix=p.get('execution_prefix_summary')
    prior_prefix=p.get('prior_execution_prefix_hull')
    if prefix is not None:
        require(p.get('execution_prefix_required') is True and isinstance(prefix,dict)
                and prefix.get('contract')=='causal_rear_axle_execution_prefix_v1'
                and prefix.get('source_pinned') is True
                and prefix.get('parameter_domain_guarantee') is False
                and prefix.get('dynamics_guarantee') is False,
                '实际首控制摘要缺少固定源码或错误声称动力学保证')
        for key in ('selected_certificates','handoff_certificates','advisory_backup_certificates',
                    'actual_emergency_certificates','backup_false','emergency_false','unavailable'):
            require(number(prefix.get(key),key).is_integer(),'实际首控制计数不是整数')
        if 'longitudinal_response_contract' in prefix:
            require(prefix['longitudinal_response_contract']==CARRYOVER and
                    prefix.get('model_contract')==CARRYOVER_MODEL and
                    'branches' in prefix and prefix['branches'] is None,
                    '油门释放响应模型身份不完整')
            histogram=prefix.get('branch_count_histogram')
            roles=('selected_certificates','handoff_certificates','advisory_backup_certificates','actual_emergency_certificates')
            available=sum(prefix[key] for key in roles)-prefix['unavailable']
            require(isinstance(histogram,dict) and set(histogram)=={'30','40'} and
                    all(type(n) is int and n>=0 for n in histogram.values()) and
                    sum(histogram.values())==available,'油门释放分支统计与可核验记录数不一致')
        else:
            require(prefix.get('branches')==30,'历史首控制分支计数错误')
        require(prefix.get('node_dt_s')==.005
                and prefix.get('horizon_s')==.2 and prefix.get('fixed_residual_endpoint_error_m')==.04,
                '实际首控制合同的事前模型或误差界发生变化')
        pinned=prefix.get('source_sha256')
        require(isinstance(pinned,dict) and set(pinned)=={
                    'l2_field/execution_prefix.py','l2_field/prefix_contact.py',
                    'navigation_control.py','scene_geometry.py'}
                and all(re.fullmatch(r'[0-9a-f]{64}',str(value)) for value in pinned.values()),
                '实际首控制摘要缺少完整的运行源码身份')
        require(prefix['backup_false']<=prefix['advisory_backup_certificates']
                and prefix['emergency_false']<=prefix['actual_emergency_certificates'],
                '实际首控制失败诊断计数矛盾')
        result['execution_prefix']=prefix
        require(isinstance(prior_prefix,dict) and prior_prefix.get('required') is True,
                '实际首控制缺少事前包络的实际执行核验')
    else:
        require(p.get('execution_prefix_required') is not True,
                '新策略缺少实际首控制核验摘要')
    if prior_prefix is not None and prior_prefix.get('required') is True:
        require(prefix is not None,'事前首控制包络没有对应的实际控制模型')
        intervals=prior_prefix.get('intervals');violations=prior_prefix.get('violations')
        require(isinstance(intervals,list) and isinstance(violations,list),'无效首控制包络区间')
        ticks=number(prior_prefix.get('checked_ticks'),'prefix ticks')
        certificates=number(prior_prefix.get('certificates'),'prefix certificates')
        require(ticks.is_integer() and certificates.is_integer() and certificates==len(intervals)
                and ticks==sum(number(row['checked_ticks'],'prefix interval ticks') for row in intervals),
                '首控制包络汇总与区间计数不一致')
        result['prior_execution_prefix_hull']=dict(required=True,checked_ticks=int(ticks),
            certificates=int(certificates),violation_count=len(violations),
            maximum_outside_m=number(prior_prefix.get('maximum_outside_m'),'prefix outside'),
            numeric_allowance_m=number(prior_prefix.get('numeric_allowance_m'),'prefix numeric allowance'),
            sampling_clock_s=number(prior_prefix.get('sampling_clock_s'),'prefix sample clock'),
            body_extent=prior_prefix['body_extent'],error_support=prior_prefix['error_support'],scope=prior_prefix['scope'])
    preview=p.get('control_preview_summary')
    if preview is not None:
        require(p.get('control_preview_required') is True and prefix is not None
                and isinstance(preview,dict) and preview.get('contract')=='same_command_road_preview_ranking_v1'
                and preview.get('source_pinned') is True and preview.get('ranking_only') is True
                and preview.get('preview_contact_evaluated') is False
                and preview.get('preview_is_execution_or_dynamics_guarantee') is False,
                '道路前瞻排序缺少固定源码或错误声称执行/接触保证')
        pinned=preview.get('source_sha256')
        require(isinstance(pinned,dict) and set(pinned)=={
                    'l2_field/control_preview.py','l2_field/execution_prefix.py','l2_field/risk_planner.py'}
                and all(re.fullmatch(r'[0-9a-f]{64}',str(value)) for value in pinned.values()),
                '道路前瞻排序缺少完整运行源码身份')
        for key in ('ranking_frames','selected_certificates','preview_true_selected','fallback_selected',
                    'budget_fallback_selected','pool_fallback_selected','unavailable_fallback_selected',
                    'no_core_safe_frames','attempts','available_attempts','unavailable_attempts',
                    'road_pass_attempts','road_fail_attempts'):
            require(number(preview.get(key),key).is_integer(),'道路前瞻计数不是整数')
        require(preview.get('maximum_attempts_per_frame')==19 and preview.get('horizon_s')==.4
                and preview.get('actual_horizon_s')==.2 and preview.get('dt_s')==.005
                and preview.get('error_endpoint_m')==.08,'道路前瞻时钟、原误差增长率或搜索上限发生变化')
        require(preview['selected_certificates']==preview['preview_true_selected']+preview['fallback_selected']
                and preview['fallback_selected']==sum(preview[key] for key in (
                    'budget_fallback_selected','pool_fallback_selected','unavailable_fallback_selected'))
                and preview['attempts']==preview['available_attempts']+preview['unavailable_attempts']
                and preview['available_attempts']==preview['road_pass_attempts']+preview['road_fail_attempts']
                and preview['ranking_frames']>=preview['selected_certificates']+preview['no_core_safe_frames']
                and preview['attempts']<=19*preview['ranking_frames'],
                '道路前瞻排序与回退计数矛盾')
        result['control_preview']=preview
    else:
        require(p.get('control_preview_required') is not True,'新策略缺少道路前瞻排序摘要')
    if surface is not None:
        require(p.get('driving_surface_required') is True and isinstance(surface,dict)
                and surface.get('source_pinned') is True
                and surface.get('independent_map_query') is False,
                '完整车身Driving摘要缺少源码固定或错误声称独立地图查询')
        require(surface.get('grid_layout')=='fixed_world_xy_lattice_plus_exact_body_boundary_v1',
                '未识别的完整车身Driving网格布局')
        for key in ('selected_certificates','handoff_certificates','advisory_backup_certificates',
                    'actual_emergency_certificates','backup_false','emergency_false','available','unavailable',
                    'poses_planned','poses_checked',
                    'query_requests','query_cache_hits','resolver_calls','actual_raw_map_queries','body_cache_hits'):
            require(number(surface.get(key),'Driving '+key).is_integer(),'Driving计数不是整数')
        for key in ('planned_grid_points','planned_query_points'):
            require(key in surface and (surface[key] is None or number(surface[key],key).is_integer()),
                    '无效的计划网格计数；未构造计划须明确为空')
        for key in ('materialized_grid_points','materialized_query_points','known_planned_grid_points_total',
                    'known_planned_query_points_total','unmaterialized_certificates','effective_complete_certificates',
                    'initial_tracking_margin_recovery_certificates','selected_recovery_certificates',
                    'handoff_recovery_certificates','physical_component_recorded','physical_component_false',
                    'tracking_effective_component_false'):
            if key in surface:
                require(number(surface[key],key).is_integer(),'无效的分层Driving计数')
        result['driving_surface']=surface
    if horizons is not None:
        require(all(type(row.get('full_geometry_road_ok')) is bool for row in horizons),
                '远端完整道路诊断缺少真实布尔值')
        result['road_horizon']=dict(records=len(horizons),exercised=bool(horizons),
            remote_full_road_false_records=sum(row['full_geometry_road_ok'] is False for row in horizons),
            maximum_reachable_arc_m=maximum([number(row['maximum_progress_m'],'road maximum progress') for row in horizons]),
            maximum_remote_support_m=maximum([number(row['remote_support_m'],'road remote support') for row in horizons]))
    if junctions is not None:
        require(all(type(row.get('available')) is bool and row.get('independent_map_query') is False for row in junctions),
                '路口记录错误声称独立地图查询或缺少状态')
        for row in junctions:
            counts=[number(row[key],key) for key in ('accepted_overrides','accepted_grid_points')]
            require(all(value.is_integer() for value in counts)
                    and (row['available'] or not any(counts)), '路口诊断采样计数无效')
        result['junction_road']=dict(records=len(junctions),
            unavailable_false_diagnostics=sum(row['available'] is False for row in junctions),
            accepted_boundary_check_events=sum(int(row['accepted_overrides']) for row in junctions),
            accepted_sampled_grid_points=sum(int(row['accepted_grid_points']) for row in junctions),
            independent_map_query=False,counts_may_repeat_between_road_purposes=True)
    if result['retrospective_tracking_bound_max_m'] is not None:
        number(result['retrospective_tracking_bound_max_m'],'tracking bound')
    if prior is not None:
        require(isinstance(prior,dict) and type(prior.get('required')) is bool,'无效事前执行管记录')
        intervals=prior['intervals'];violations=prior['violations']
        require(isinstance(intervals,list) and isinstance(violations,list),'无效事前执行管区间')
        ticks=number(prior['checked_ticks'],'prior tube ticks')
        certificates=number(prior['certificates'],'prior tube certificates')
        require(ticks.is_integer() and certificates.is_integer()
                and certificates==len(intervals)
                and ticks==sum(number(r['checked_ticks'],'interval ticks') for r in intervals),
                '事前执行管汇总与区间计数不一致')
        result['prior_tube']=dict(required=prior['required'],checked_ticks=int(ticks),
            certificates=int(certificates),violation_count=len(violations),
            maximum_outside_m=number(prior['maximum_outside_m'],'prior tube outside'),
            numeric_allowance_m=number(prior['numeric_allowance_m'],'prior tube numeric allowance'),
            sampling_clock_s=number(prior['sampling_clock_s'],'prior tube sample clock'),
            max_bound_at_decision_m=maximum([number(r['bound_at_decision_m'],'bound at decision') for r in intervals]),
            extent_source=prior['extent_source'],scope=prior['scope'])
    return result


def motion(folder, measurement, progressive):
    condition=measurement['condition']
    files=dict(field=folder/'field_frames.jsonl',speed=folder/('M2_'+condition+'_speed_audit.jsonl'),
               controls=folder/('M2_'+condition+'_applied_control.jsonl'),
               scene=folder/('M2_'+condition+'_scene.jsonl'))
    selected_by_step={}
    speed=indexed(list(iter_rows(files['speed'])),'step')
    controls=list(iter_rows(files['controls']));control_by_step=indexed(controls,'step')
    scene=indexed(list(iter_rows(files['scene'])),'frame')
    certified={}
    if progressive:
        p=measurement['progressive']
        require(p.get('contract')==CONTRACT and p.get('native_metrics_rewritten') is False
                and not p.get('errors'),'独立审计合同/原生指标真实性不完整')
        certified=indexed(p['rebuilt'],'step')
    observations=[];false_certified=0
    for row in iter_rows(files['field']):
        step=row['step']
        require(step not in selected_by_step,'重复的step记录')
        selected_by_step[step]=row['gate']=='selected' and row['level']==2
        if row['gate']!='selected':
            continue
        step=row['step'];audit=speed[step];control=control_by_step[step]
        require(row['level']==2 and control['provider']=='METHOD','选中轨迹没有实际L2控制权')
        require(audit['decision']['level']==2
                and abs(number(audit['command_speed_mps'],'command')-number(row['speed'],'field command'))<1e-5,
                '选轨速度/等级与控制器输入不一致')
        internal=[[float(x),-float(y)] for x,y in audit['input_waypoints']]
        require(same_points(row['xy'],internal),'选中轨迹与实际控制器输入不一致')
        actual=scene[control['frame']]['ego']['speed']
        number(actual,'scene measured speed')
        observed=dict(step=step,frame=control['frame'],command_speed_mps=row['speed'],
                      shift_m=number(row.get('shift',0.),'requested shift',False),
                      actual_speed_at_decision_mps=actual,
                      controller_ego_speed_mps=number(audit['ego_speed'],'controller measured speed',False))
        if progressive:
            accepted=[c for c in row['candidates'] if c.get('gate')=='accepted'
                      and c['path']==row['final'] and same_points(c['xy'],row['xy'])]
            require(len(accepted)==1,'找不到唯一实际选中的候选记录')
            chosen=accepted[0];proof=certified[step]
            require(type(chosen['native_admissible']) is bool and proof['gate']=='selected'
                    and proof['native_admissible']==chosen['native_admissible']
                    and proof['contact'].get('ok') is True and proof['contact']==chosen['contact'],
                    '原生诊断或独立重建证明与实际选轨不一致')
            observed['native_admissible']=chosen['native_admissible']
            observed['native_preferred']=chosen.get('native_preferred')
            observed['native_min_clearance']=chosen.get('native_min_clearance')
            observed['independent_continuous_contact_ok']=True
            false_certified+=chosen['native_admissible'] is False
        observations.append(observed)
    require(len(observations)==measurement['field_selected'],'选轨次数与measurement不一致')
    # Record actual speed during every applied/held frame owned by a selected
    # L2 plan. Do not confuse a requested cap with realised vehicle velocity.
    selected_active=False;execution_speeds=[]
    for control in controls:
        provider=control['provider']
        if provider=='METHOD':
            selected_active=selected_by_step[control['step']]
        elif provider=='STAGING':
            selected_active=False
        elif provider!='HELD_PREVIOUS':
            selected_active=False
        if selected_active:
            execution_speeds.append(number(scene[control['frame']]['ego']['speed'],'actual selected execution speed'))
    if progressive:
        require(false_certified==measurement['progressive']['selected_native_admissible_false'],
                '原生False但独立证明通过的计数不一致')
    execution=execution_evidence(measurement) if progressive else None
    if execution and execution['execution_controller'] is not None:
        require(execution['controls_independently_rebuilt']==len(observations)
                and set(indexed(measurement['progressive']['execution_control_rebuilt'],'step'))
                =={r['step'] for r in observations},'专用控制重算没有覆盖全部实际选择')
    return dict(applied_selections=len(observations),
                max_selected_command_speed_mps=maximum([x['command_speed_mps'] for x in observations]),
                max_abs_requested_shift_m=maximum([abs(x['shift_m']) for x in observations]),
                max_actual_speed_at_selected_decision_mps=maximum([x['actual_speed_at_decision_mps'] for x in observations]),
                max_actual_speed_during_selected_execution_mps=maximum(execution_speeds),
                actual_selected_execution_frames=len(execution_speeds),
                native_false_independently_certified=false_certified if progressive else None,
                execution_validation=execution,
                selected_observations=observations,
                inputs={key:source(path) for key,path in files.items()})


def load_trial(revision, case, condition, split, policy):
    trial=HERE/'trials'/revision/case/condition
    comparison_file=trial/'comparison.json';comparison=load(comparison_file)
    all_checks(comparison,case+'/'+condition+' comparison')
    baseline=Path(comparison['baseline_folder']).resolve()
    expected=(R19/case/condition/'r19').resolve()
    require(baseline==expected,'对照必须是历史r19，不能混入同日演示或其他版本')
    candidate=trial/'run'
    old_file=baseline/'measurement.json';new_file=candidate/'measurement.json'
    old,new=load(old_file),load(new_file)
    all_checks(old,case+'/'+condition+' r19');all_checks(new,case+'/'+condition+' candidate')
    for label,m in (('baseline',old),('candidate',new)):
        require(m['case']==case and m['condition']==condition,'测量场景或条件不匹配')
        require({k:m.get(k) for k in SUMMARY}==comparison[label],'comparison摘要与原测量不一致')
    require(new.get('revision')==revision,'候选测量版本不匹配')
    require(all(old[k]==new[k] for k in ('site_sha256','route_sha256','model_hashes')),
            '对照场景/路线/模型未匹配')
    require(comparison['collisions']==new['collisions']
            and comparison['physical_offroad']==new['physical_offroad']
            and comparison['progressive']==new['progressive'],'比较回执与原审计不一致')
    identity_file=candidate/'development_identity.json';identity=load(identity_file)
    require(identity.get('contract')==CONTRACT and identity['case']==case
            and identity['condition']==condition,'缺少本轮策略合同或场景身份')
    for name,digest in identity['sha256'].items():
        path=(candidate/name).resolve()
        require(candidate.resolve() in path.parents and path.is_file() and sha(path)==digest,
                '运行源码已变化：'+name)
    for name in ('l2_field/contact.py','l2_field/field.py','l2_field/lattice.py',
                 'l2_field/backup.py','l2_field/risk_planner.py','l2_field/progressive_staging.py'):
        require(identity['sha256'].get(name)==policy.get(name),'运行与冻结策略不一致：'+name)
    for name,digest in policy.items():
        if name in identity['sha256']:
            require(identity['sha256'][name]==digest,'冻结策略源码不一致：'+name)
    if 'l2_field/execution_prefix.py' in policy:
        declared=load(candidate/'policy_manifest.json').get('longitudinal_response_contract')
        reported=(new.get('progressive',{}).get('execution_prefix_summary') or {}).get('longitudinal_response_contract')
        require(declared==reported and declared in (None,CARRYOVER),'首控制报告与冻结策略的油门释放模型不匹配')
        dense=new.get('observed_full_body_surface')
        require(isinstance(dense,dict) and dense.get('complete') is True and dense.get('ok') is True
                and dense.get('source_policy_identity_sha256')==sha(identity_file)
                and dense.get('source_resolver_sha256')==identity['sha256'].get('l2_field/bypass.py')
                and dense.get('map_sha256')==sha(candidate/'Town05_geometry.xodr'),
                '新首控制策略缺少完整、源绑定的实际车身道路核验')
        scene_files=list(candidate.glob('M2_C?_scene.jsonl'))
        require(len(scene_files)==1 and dense['source_scene']==source(scene_files[0]),
                '实际车身核验未绑定本次完整场景记录')
    if 'l2_field/control_preview.py' in policy:
        progressive=new.get('progressive') or {}
        require(progressive.get('control_preview_required') is True
                and isinstance(progressive.get('control_preview_summary'),dict)
                and new['checks'].get('control_preview_ranking_rebuilt') is True,
                '新道路前瞻策略缺少独立排序审计及摘要')
    if 'l2_field/route_corridor.py' in policy:
        progressive=new.get('progressive') or {}
        proof=progressive.get('route_corridor_summary') or {}
        require(progressive.get('route_corridor_required') is True
                and new['checks'].get('route_corridor_rebuilt') is True
                and proof.get('contract')=='fixed_public_route_one_hop_body_corridor_v1'
                and proof.get('independent_public_geometry_rebuilt') is True
                and proof.get('selected_false')==0 and proof.get('handoff_false')==0
                and proof.get('source_pinned') is True
                and all(proof.get('source_sha256',{}).get(key)==identity['sha256'][key]
                        for key in ('navigation_route.json','Town05_geometry.xodr','l2_field/route_corridor.py')),
                '缺少与实际路线、地图和运行代码一致的车身走廊核验')
    frozen_manifest=load(HERE/'policies'/revision/'policy_manifest.json')
    declared=frozen_manifest.get('native_command_postprocess')
    if declared is not None:
        expected=dict(contract=NORMALIZATION_CONTRACT,source_relative_path=NORMALIZATION_SOURCE,
            source_sha256=NORMALIZATION_SHA256,brake_deadband=.05,throttle_cutoff=.1,strict=True)
        progressive=new.get('progressive') or {}
        require(declared==expected
                and identity.get('native_command_postprocess')==dict(expected,staged_source=NORMALIZATION_SNAPSHOT)
                and identity['sha256'].get(NORMALIZATION_SNAPSHOT)==NORMALIZATION_SHA256
                and sha(candidate/NORMALIZATION_SNAPSHOT)==NORMALIZATION_SHA256
                and progressive.get('native_command_postprocess_required') is True
                and isinstance(progressive.get('normalized_command_summary'),dict)
                and new['checks'].get('native_command_postprocess_rebuilt') is True,
                '新最终控制策略缺少完整源绑定、归一化和实际应用审计')
    a,b=outcome(old),outcome(new)
    require(b['task_complete'],'候选未安全完成规定任务')
    return dict(case=case,condition=condition,split=split,baseline=a,candidate=b,
                baseline_motion=motion(baseline,old,False),candidate_motion=motion(candidate,new,True),
                checks=comparison['checks'],
                native_parent_sha256=identity['native_parent_sha256'],
                native_geometry_sha256=identity['native_geometry_sha256'],
                evidence=dict(comparison=source(comparison_file),baseline_measurement=source(old_file),
                              candidate_measurement=source(new_file),run_policy_identity=source(identity_file)))


def totals(records, arm):
    items=[row[arm] for row in records]
    return dict(attempted=len(items),safe_task_complete=sum(m['task_complete'] for m in items),
        safe_full_route=sum(m['safe_full_route'] for m in items),
        prescribed_safe_hold=sum(m['prescribed_safe_hold'] for m in items),
        collision_total=sum(m['collision_total'] for m in items),
        physical_offroad_frames=sum(m['physical_offroad_frames'] for m in items),
        observed_full_body_conditions=sum(m['observed_full_body_surface'] is not None for m in items),
        observed_full_body_frames=sum((m['observed_full_body_surface'] or {}).get('frames_checked',0) for m in items),
        observed_full_body_points=sum((m['observed_full_body_surface'] or {}).get('points_checked',0) for m in items))


def motion_totals(records, arm):
    items=[row[arm+'_motion'] for row in records]
    maxima=('max_selected_command_speed_mps','max_abs_requested_shift_m',
            'max_actual_speed_at_selected_decision_mps','max_actual_speed_during_selected_execution_mps')
    result={key:maximum([row[key] for row in items if row[key] is not None]) for key in maxima}
    result.update(applied_selections=sum(row['applied_selections'] for row in items),
                  native_false_independently_certified=sum(row['native_false_independently_certified'] for row in items)
                  if arm=='candidate' else None)
    if arm=='candidate':
        evidence=[row['execution_validation'] for row in items]
        prior=[row['prior_tube'] for row in evidence if row['prior_tube'] is not None]
        horizons=[row['road_horizon'] for row in evidence if row['road_horizon'] is not None]
        junctions=[row['junction_road'] for row in evidence if row['junction_road'] is not None]
        surfaces=[row['driving_surface'] for row in evidence if row['driving_surface'] is not None]
        prefixes=[row['execution_prefix'] for row in evidence if row['execution_prefix'] is not None]
        prefix_tubes=[row['prior_execution_prefix_hull'] for row in evidence
                      if row['prior_execution_prefix_hull'] is not None]
        previews=[row['control_preview'] for row in evidence if row['control_preview'] is not None]
        normalized=[row['normalized_command'] for row in evidence if row['normalized_command'] is not None]
        result['execution_validation']=dict(
            controller_versions=sorted({row['execution_controller'] for row in evidence if row['execution_controller'] is not None}),
            conditions_with_control_proof=sum(row['control_proof_recorded'] for row in evidence),
            controls_independently_rebuilt=sum(row['controls_independently_rebuilt'] or 0 for row in evidence),
            conditions_with_prior_tube=sum(row['prior_tube_recorded'] for row in evidence),
            prior_tube_required_conditions=sum(row['required'] for row in prior),
            prior_tube_checked_ticks=sum(row['checked_ticks'] for row in prior),
            prior_tube_certificates=sum(row['certificates'] for row in prior),
            prior_tube_violation_count=sum(row['violation_count'] for row in prior),
            prior_tube_maximum_outside_m=maximum([row['maximum_outside_m'] for row in prior]),
            prior_tube_max_bound_at_decision_m=maximum([row['max_bound_at_decision_m'] for row in prior
                                                       if row['max_bound_at_decision_m'] is not None]),
            immediate_brake_records=sum(row['immediate_brake_records'] or 0 for row in evidence),
            conditions_with_exercised_road_horizon=sum(row['exercised'] for row in horizons),
            road_horizon_evidence_records=sum(row['records'] for row in horizons),
            remote_full_road_false_records=sum(row['remote_full_road_false_records'] for row in horizons),
            junction_road_evidence_records=sum(row['records'] for row in junctions),
            junction_accepted_boundary_check_events=sum(row['accepted_boundary_check_events'] for row in junctions),
            junction_grid_counts_may_repeat_between_road_purposes=True,
            full_body_driving_conditions=len(surfaces),
            full_body_driving_summary={key:sum(row[key] for row in surfaces) for key in
                ('selected_certificates','handoff_certificates','advisory_backup_certificates',
                 'actual_emergency_certificates','backup_false','emergency_false','available','unavailable',
                 'poses_planned','poses_checked',
                 'query_requests','query_cache_hits','resolver_calls','actual_raw_map_queries','body_cache_hits')}
                if surfaces else None,
            driving_plan_totals={key:None if any(row[key] is None for row in surfaces)
                                 else sum(row[key] for row in surfaces)
                                 for key in ('planned_grid_points','planned_query_points')} if surfaces else None,
            driving_component_evidence={key:dict(recorded_conditions=sum(key in row for row in surfaces),
                                        known_total=sum(row.get(key,0) for row in surfaces))
                for key in ('materialized_grid_points','materialized_query_points','known_planned_grid_points_total',
                    'known_planned_query_points_total','unmaterialized_certificates','effective_complete_certificates',
                    'initial_tracking_margin_recovery_certificates','selected_recovery_certificates',
                    'handoff_recovery_certificates','physical_component_recorded','physical_component_false',
                    'tracking_effective_component_false')} if surfaces else None,
            driving_contracts=sorted({row['contract'] for row in surfaces}),
            driving_map_queries_independently_repeated=False,
            driving_scope='sampled full effective-body coverage; not continuous polygon containment',
            actual_command_prefix_conditions=len(prefixes),
            actual_command_prefix_summary={key:sum(row[key] for row in prefixes) for key in
                ('selected_certificates','handoff_certificates','advisory_backup_certificates',
                 'actual_emergency_certificates','backup_false','emergency_false','unavailable')} if prefixes else None,
            prior_command_prefix_conditions=len(prefix_tubes),
            prior_command_prefix_checked_ticks=sum(row['checked_ticks'] for row in prefix_tubes),
            prior_command_prefix_certificates=sum(row['certificates'] for row in prefix_tubes),
            prior_command_prefix_violation_count=sum(row['violation_count'] for row in prefix_tubes),
            prior_command_prefix_maximum_outside_m=maximum([row['maximum_outside_m'] for row in prefix_tubes]),
            control_preview_conditions=len(previews),
            control_preview_summary={key:sum(row[key] for row in previews) for key in
                ('ranking_frames','selected_certificates','preview_true_selected','fallback_selected',
                 'budget_fallback_selected','pool_fallback_selected','unavailable_fallback_selected',
                 'no_core_safe_frames','attempts','available_attempts','unavailable_attempts',
                 'road_pass_attempts','road_fail_attempts')} if previews else None,
            control_preview_is_ranking_only=True if previews else None,
            control_preview_is_actual_execution_or_contact_guarantee=False if previews else None,
            route_corridor_conditions=sum(isinstance(row.get('route_corridor'),dict) for row in evidence),
            final_command_normalization_conditions=len(normalized),
            final_command_normalization_summary={key:sum(row[key] for row in normalized)
                                                for key in NORMALIZATION_COUNTS} if normalized else None,
            missing_evidence_is_not_a_pass=True)
    return result


def efficiency(records):
    pairs=[row for row in records if row['baseline']['safe_full_route'] and row['candidate']['safe_full_route']]
    require(pairs,'没有双方安全全程通行配对')
    result=dict(pair_count=len(pairs),conditions=[dict(case=r['case'],condition=r['condition']) for r in pairs])
    for arm in ('baseline','candidate'):
        result[arm]=dict(game_s=sum(row[arm]['game_s'] for row in pairs),
                         stationary_s=sum(row[arm]['stationary_s'] for row in pairs),
                         longest_stop_s=max(row[arm]['longest_stop_s'] for row in pairs))
    result['change_percent']={key:100.*(result['candidate'][key]/result['baseline'][key]-1.)
                              if result['baseline'][key] else None
                              for key in ('game_s','stationary_s','longest_stop_s')}
    return result


def fmt(value):
    return '—' if value is None else '{:.2f}'.format(value)


def actual_trajectory_evidence(revision,records):
    """Call the separate read-only analyzer only after native report gates.

    Its paired coverage is disclosed separately: safe holds and incomplete
    evidence cannot silently enter route-quality aggregates. No metrics file
    or original measurement is written by build_campaign().
    """
    import importlib.util
    path=HERE/'trajectory_metrics.py'
    spec=importlib.util.spec_from_file_location('progressive_report_actual_trajectory',str(path))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    result=module.build_campaign(HERE,revision)
    require(result.get('schema')=='ACTUAL_TRAJECTORY_PAIRED_METRICS_V1'
            and result.get('revision')==revision,'实际轨迹统计版本或schema不匹配')
    expected={(r['case'],r['condition']) for r in records}
    actual={(r['case'],r['condition']) for r in result['conditions']}
    require(actual==expected and len(result['conditions'])==len(records),
            '实际轨迹统计缺少预定条件或混入其他条件')
    return result


def trajectory_markdown(analysis):
    summary=analysis['summary']
    lines=['','## 实际轨迹质量的独立统计','',analysis['scope'],'',
        '完整安全通行配对{}个，其中起终点满足路径长度比较条件{}个。'.format(
            summary['paired_safe_full_route_conditions'],summary['endpoint_matched_path_length_conditions']),
        '', '| 实测指标 | r19 | 新策略 |','| --- | ---: | ---: |']
    for key,label,precision in (
        ('path_length_sum_m','端点可比配对累计路径/m',2),
        ('pooled_tangential_acceleration_rms_mps2','配对切向加速度RMS/(m/s²)',3),
        ('pooled_lateral_acceleration_rms_mps2','配对横向加速度RMS/(m/s²)',3),
        ('pooled_moving_path_curvature_rms_inv_m','配对移动区间曲率RMS/(1/m)',4)):
        values=summary[key]
        render=lambda value:'—' if value is None else ('{:.%df}'%precision).format(value)
        lines.append('| {} | {} | {} |'.format(label,render(values['baseline']),render(values['candidate'])))
    lines.extend(['','加速度按实际时间合并，曲率按有效移动距离合并；停车/短位移区间的曲率不计入。'
        '路径起点容差0.1m、终点容差1m，不满足时仅保留单例记录，不进入路径长度汇总。'
        '每个条件的实际速度、下发steer变化、端点差异、源哈希及原始指标另存report.json的actual_trajectory。'
        '这些指标不自动导出“更平滑”结论，也不把下发steer当作实测车轮角。',''])
    return lines


def markdown(report):
    revision=report['revision'];old=report['baseline'];new=report['candidate'];paired=report['efficiency']
    target=report['target'];a=target['baseline'];b=target['candidate']
    lines=['# 连续接触约束下的L2联合规划：定向回归', '',
        '冻结候选{}的预定7个条件全部完成，comparison与原测量检查全部通过。'.format(revision),'',SCOPE,'',
        '## 方法与证据边界','',METHOD,'',BOUNDARY,'',
        '## 全部预定任务','',
        '| 指标 | r19历史基线 | {} |'.format(revision),'| --- | ---: | ---: |',
        '| 安全完成规定任务 | {}/7 | {}/7 |'.format(old['safe_task_complete'],new['safe_task_complete']),
        '| 其中安全完整通行 | {} | {} |'.format(old['safe_full_route'],new['safe_full_route']),
        '| 其中规定安全等待 | {} | {} |'.format(old['prescribed_safe_hold'],new['prescribed_safe_hold']),
        '| 碰撞次数 | {} | {} |'.format(old['collision_total'],new['collision_total']),
        '| 实际车身越界帧 | {} | {} |'.format(old['physical_offroad_frames'],new['physical_offroad_frames']),
        '', '效率仅比较双方均安全完整通行的{}个配对；正确等待不作为通行失败，也不计入通行耗时。'.format(paired['pair_count']),
        '', '| 配对指标 | r19 | {} | 变化 |'.format(revision),'| --- | ---: | ---: | ---: |']
    for key,label in (('game_s','累计仿真通行时间/s'),('stationary_s','累计停车/s'),('longest_stop_s','最长一次停车/s')):
        change=paired['change_percent'][key]
        lines.append('| {} | {} | {} | {} |'.format(label,fmt(paired['baseline'][key]),fmt(paired['candidate'][key]),
                     '—' if change is None else '{:+.2f}%'.format(change)))
    lines.extend(['','## 逐条件结果','',
        '| 分组 | 场景/条件 | r19结果 | 新策略结果 | 仿真终点/s 旧→新 | 累计停车/s 旧→新 | 最长停车/s 旧→新 | 碰撞/越界帧 旧→新 |',
        '| --- | --- | --- | --- | ---: | ---: | ---: | ---: |'])
    for row in report['conditions']:
        x,y=row['baseline'],row['candidate']
        lines.append('| {} | {}/{} | {} | {} | {:.2f}→{:.2f} | {:.2f}→{:.2f} | {:.2f}→{:.2f} | {}/{}→{}/{} |'.format(
            '开发' if row['split']=='development' else '回归',row['case'],row['condition'],x['label'],y['label'],
            x['game_s'],y['game_s'],x['stationary_s'],y['stationary_s'],x['longest_stop_s'],y['longest_stop_s'],
            x['collision_total'],x['physical_offroad_frames'],y['collision_total'],y['physical_offroad_frames']))
    lines.extend(['','规定等待行的仿真终点时间是任务观测时间，不表示完成全程；所有变慢或停车增加均保留。',
        '','## 实际L2选轨','',
        '| 场景/条件 | 最高命令速度 m/s 旧→新 | 最大请求偏移绝对值/m 旧→新 | 选轨执行期实测峰值 m/s 旧→新 | native False且独立接触通过/选轨 |',
        '| --- | ---: | ---: | ---: | ---: |'])
    for row in report['conditions']:
        x,y=row['baseline_motion'],row['candidate_motion']
        lines.append('| {}/{} | {}→{} | {}→{} | {}→{} | {}/{} |'.format(row['case'],row['condition'],
            fmt(x['max_selected_command_speed_mps']),fmt(y['max_selected_command_speed_mps']),
            fmt(x['max_abs_requested_shift_m']),fmt(y['max_abs_requested_shift_m']),
            fmt(x['max_actual_speed_during_selected_execution_mps']),fmt(y['max_actual_speed_during_selected_execution_mps']),
            y['native_false_independently_certified'],y['applied_selections']))
    lines.extend(['','## 专用控制与事前执行管证据','',
        '| 场景/条件 | 专用控制版本 | 独立重算控制数 | 事前管采样tick数 | 超出容差次数 | 最大管外距离/m | 立即制动慢界复算数 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |'])
    for row in report['conditions']:
        evidence=row['candidate_motion']['execution_validation'];prior=evidence['prior_tube']
        checked=prior is not None and prior['required']
        count=lambda value:'未记录' if value is None else str(value)
        lines.append('| {}/{} | {} | {} | {} | {} | {} | {} |'.format(
            row['case'],row['condition'],evidence['execution_controller'] or '未记录',
            count(evidence['controls_independently_rebuilt']),
            str(prior['checked_ticks']) if checked else '未要求' if prior is not None else '未记录',
            str(prior['violation_count']) if checked else '—',
            '{:.4f}'.format(prior['maximum_outside_m']) if checked else '—',
            count(evidence['immediate_brake_records'])))
    lines.extend(['','控制数与事前管统计直接取该次measurement的独立审计结果；未记录或旧策略未要求不表示检查通过。'
        '最大管外距离是实际50ms采样车身相对上一决策当时有效包络的距离，允许数值容差以JSON记录为准；'
        '它与回看历史误差得到的tracking_bound不同，后者不用于回填过去的管。'
        '立即制动慢界复算数按审计记录计数，不表示所有这些制动轨迹均通过碰撞检查。'])
    if any(row['candidate_motion']['execution_validation']['normalized_command'] is not None for row in report['conditions']):
        lines.extend(['','## 最终执行命令一致性','',
            '| 场景/条件 | 核验控制数 | 选轨/交还/制动/非接管 | 归一化改变数 | 小刹车归零数 |',
            '| --- | ---: | ---: | ---: | ---: |'])
        for row in report['conditions']:
            proof=row['candidate_motion']['execution_validation']['normalized_command']
            values=['未记录']*4 if proof is None else [str(proof['control_records_rebuilt']),
                '/'.join(str(proof[key]) for key in ('selected_rebuilt','handoff_rebuilt','emergency_rebuilt','inactive_rebuilt')),
                str(proof['raw_to_final_changed_records']),str(proof['brake_deadband_records'])]
            lines.append('| {}/{} | {} |'.format(row['case'],row['condition'],' | '.join(values)))
        lines.extend(['','独立核验绑定原PnP执行源码，并复算其严格阈值和顺序：brake<0.05时归零，随后brake>0.1时关闭油门。'
            '规划首控制模型和实际应用核验使用经过这些规则及对应执行状态处理后的最终命令；'
            '归一化改变数表示raw→final记录数，不是安全通行数。旧版未记录的证据保持为空。'])
    if any(row['candidate_motion']['execution_validation']['execution_prefix'] is not None for row in report['conditions']):
        lines.extend(['','## 实际首条控制的车身包络核验','',
            '| 场景/条件 | 选轨/交还证书 | 未通过的备用/实际制动诊断 | 实际50ms采样数 | 超出容差次数 | 最大包络外距离/m |',
            '| --- | ---: | ---: | ---: | ---: | ---: |'])
        for row in report['conditions']:
            evidence=row['candidate_motion']['execution_validation']
            prefix=evidence['execution_prefix'];prior=evidence['prior_execution_prefix_hull']
            if prefix is None:
                values=('未记录','未记录','未记录','未记录','未记录')
            else:
                values=('{}/{}'.format(prefix['selected_certificates'],prefix['handoff_certificates']),
                    '{}/{}'.format(prefix['backup_false'],prefix['emergency_false']),
                    str(prior['checked_ticks']),str(prior['violation_count']),'{:.4f}'.format(prior['maximum_outside_m']))
            lines.append('| {}/{} | {} |'.format(row['case'],row['condition'],' | '.join(values)))
        has_carryover=any((row['candidate_motion']['execution_validation']['execution_prefix'] or {})
                          .get('longitudinal_response_contract')==CARRYOVER for row in report['conditions'])
        branches=('基础模型有30个分支。从较大油门切到较小油门或制动时，专用控制另检查10个保留上一步驱动响应的分支。'
                  if has_carryover else '基础模型有30个分支。')
        lines.extend(['','该模型绑定实际首次返回的控制、同帧自车速度和角速度、安装时测得的后轴几何。'+branches+
            '工程分支与事前声明的B(t)=0.04t/0.2m共同构成预测包络。'
            '碰撞检查覆盖声明的连续分支包络，道路检查为41个离散车身包络的边界和内部采样。'
            '失败的制动诊断如实列出；采样包络通过也不能代替完整路线的碰撞、实际车身道路和任务验收。'])
    if any(row['candidate_motion']['execution_validation']['control_preview'] is not None for row in report['conditions']):
        lines.extend(['','## 道路前瞻排序与回退','',
            '| 场景/条件 | 前瞻通过后选中 | 回退首个当前安全候选 | 实际前瞻尝试 | 不可用尝试 |',
            '| --- | ---: | ---: | ---: | ---: |'])
        for row in report['conditions']:
            preview=row['candidate_motion']['execution_validation']['control_preview']
            values=['未记录']*4 if preview is None else [str(preview[key]) for key in
                ('preview_true_selected','fallback_selected','attempts','unavailable_attempts')]
            lines.append('| {}/{} | {} |'.format(row['case'],row['condition'],' | '.join(values)))
        lines.extend(['','0.4秒前瞻是假设同一初始命令继续执行的道路排序指标，误差界继续原增长率；'
            '实际首条控制仍只持有0.2秒，并继续独立核验其接触、道路与实际响应。'
            '19是每帧已通过当前硬门控候选的前瞻尝试上限，不是每帧实际尝试数；'
            '前瞻不可用或未找到通过者时，当前已通过硬门控的首个候选仍可执行。'])
    lines.extend(['','命令速度取实际送入控制器的L2选择，偏移为候选请求值，不能解释为车辆真实横向位移。'
        '实测峰值按实际METHOD/HELD_PREVIOUS控制权，将field决策步与控制记录的世界帧及scene速度对齐；'
        'report.json另存同决策帧实测速度与speed_audit的原始车速，避免把目标速度当成真实车速。'
        '“native False”保持原生诊断False，仅表示新接触合同的独立复算通过，不表示原生指标被修复成True。',
        '', '## GHO_Q09/C1的仿真效率与墙钟时间','',
        '| 指标 | r19历史基线 | {} |'.format(revision),'| --- | ---: | ---: |',
        '| 仿真全程/s | {:.2f} | {:.2f} |'.format(a['game_s'],b['game_s']),
        '| 累计停车/s | {:.2f} | {:.2f} |'.format(a['stationary_s'],b['stationary_s']),
        '| 最长停车/s | {:.2f} | {:.2f} |'.format(a['longest_stop_s'],b['longest_stop_s']),
        '| 墙钟耗时/s | {:.2f} | {:.2f} |'.format(a['wall_s'],b['wall_s']),
        '', '此处r19对照为此前矩阵中的历史运行（230.85秒），不是同日r19演示的355.41秒。'
        '本轮候选墙钟为{:.2f}秒；仿真中的通行/等待改善不等于实际运行提速，也不能据单次墙钟差异独立归因计算开销。'.format(b['wall_s'])])
    lines.extend(trajectory_markdown(report['actual_trajectory']))
    lines.extend(['', '## 审计来源','',
        'report.json保存计划、冻结策略身份、逐运行策略身份、comparison、双方measurement及选轨统计所读原始流的SHA-256。'
        '原始证据和原生诊断均未改写；只在所有预定条件成功、证据一致后生成本报告。',''])
    for row in report['conditions']:
        evidence=row['evidence']['comparison']
        lines.append('- [{}/{} comparison]({}) · SHA-256 `{}`'.format(row['case'],row['condition'],evidence['path'],evidence['sha256']))
    return '\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('revision',nargs='?',help='候选版本；默认读取progress.json')
    parser.add_argument('--revision',dest='revision_option',help='候选版本的显式选项')
    args=parser.parse_args()
    require(not(args.revision and args.revision_option) or args.revision==args.revision_option,'版本参数不一致')
    progress_file=HERE/'progress.json'
    revision=args.revision_option or args.revision or load(progress_file)['revision']
    require(isinstance(revision,str) and re.fullmatch(r'[A-Za-z0-9_-]+',revision),'版本名称无效')
    plan_file=HERE/'plan.json';plan=load(plan_file)
    require(plan.get('contract')==CONTRACT and plan.get('baseline')=='r19','计划合同或基线不匹配')
    declared=[(case,condition,split) for split in ('development','regressions')
              for case,condition in plan[split]]
    require(len(declared)==7 and len({(c,k) for c,k,_ in declared})==7
            and len({c for c,_,_ in declared})==6,'必须完整保留原计划6实例7条件')
    policy_file=HERE/'policies'/revision/'identity.json';policy=load(policy_file)
    require(isinstance(policy,dict) and policy,'缺少冻结策略身份')
    for name,digest in policy.items():
        path=(policy_file.parent/name).resolve()
        require(policy_file.parent.resolve() in path.parents and path.is_file() and sha(path)==digest,
                '冻结策略已变化：'+name)
    records=[load_trial(revision,c,k,s,policy) for c,k,s in declared]
    require(len({r['native_parent_sha256'] for r in records})==1
            and len({r['native_geometry_sha256'] for r in records})==1,'运行间原生依赖身份不同')
    targets=[row for row in records if (row['case'],row['condition'])==('GHO_Q09','C1')]
    require(len(targets)==1,'缺少预定目标场景')
    target=targets[0]
    require('{:.2f}'.format(target['baseline']['wall_s'])=='230.85','目标基线混用了其他运行')
    if revision=='p2':
        require('{:.2f}'.format(target['candidate']['wall_s'])=='595.73','P2目标墙钟不匹配已保存运行')
    actual_trajectory=actual_trajectory_evidence(revision,records)
    # The live queue pointer changes at the next development revision. Keep
    # this accepted report bound to a byte-identical, immutable completion
    # record rather than a future queue's mutable progress.json.
    archived_progress=HERE/('progress_'+revision+'_complete.json')
    if archived_progress.exists():
        archived=load(archived_progress)
        require(archived.get('revision')==revision and archived.get('status')=='TRIALS_COMPLETE'
                and {tuple(cell) for cell in archived.get('passed',[])}=={(c,k) for c,k,_ in declared},
                '冻结的完成状态不匹配本版本全部条件')
    elif progress_file.exists():
        current=load(progress_file)
        if current.get('revision')==revision and current.get('status')=='TRIALS_COMPLETE':
            require({tuple(cell) for cell in current.get('passed',[])}=={(c,k) for c,k,_ in declared},
                    '运行状态未包含全部条件')
            with archived_progress.open('xb') as file:
                file.write(progress_file.read_bytes())
    report=dict(schema='PROGRESSIVE_L2_TARGETED_REPORT_V1',status='TARGETED_REGRESSION_PASSED',
        revision=revision,scope=SCOPE,method=METHOD,audit_boundary=BOUNDARY,
        condition_count=7,instance_count=6,development_count=len(plan['development']),regression_count=len(plan['regressions']),
        baseline=totals(records,'baseline'),candidate=totals(records,'candidate'),
        efficiency=efficiency(records),baseline_selected_motion=motion_totals(records,'baseline'),
        candidate_selected_motion=motion_totals(records,'candidate'),
        actual_trajectory=actual_trajectory,
        target=dict(case='GHO_Q09',condition='C1',baseline=target['baseline'],candidate=target['candidate'],
                    historical_r19_baseline=True,demonstration_wall_s_not_used=355.4144449234009,
                    realtime_speedup_claim=False),
        source_plan=source(plan_file),source_policy_identity=source(policy_file),
        source_progress=source(archived_progress) if archived_progress.exists() else None,
        conditions=records,
        checks=dict(full_declared_matrix=True,all_comparisons_passed=True,all_measurement_checks_passed=True,
                    measurements_match_comparisons=True,case_route_model_matched=True,
                    frozen_policy_verified=True,applied_l2_motion_joined=True,native_metrics_preserved=True))
    text=json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    rendered=markdown(report)
    # No output mutation occurs until every required cell and evidence check passes.
    for name,value in (('report.json',text),('report.md',rendered)):
        path=HERE/name;temporary=HERE/(name+'.tmp')
        temporary.write_text(value,encoding='utf-8');os.replace(str(temporary),str(path))
    print('已生成完整定向回归报告：',HERE/'report.json',HERE/'report.md')


if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError,KeyError,TypeError,IndexError) as error:
        print('未生成成功报告：'+str(error),file=sys.stderr)
        raise SystemExit(2)
