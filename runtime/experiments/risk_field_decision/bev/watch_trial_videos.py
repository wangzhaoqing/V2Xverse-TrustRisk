"""Export one synchronized video per native TrustRisk trial without ticking the test server."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT/'results'
OUTPUT = RESULTS/'trustrisk_trial_videos'
REPLAY_PORT = 41880
SCENE_NAMES = {
    'GHO': '鬼探头', 'CUT': '相邻车切入', 'IVI': '路口横向来车',
    'ULT': '无保护左转', 'RTV': '右转遇骑行者', 'R1A': '行人让行',
    'R2A': '规定安全等待', 'R3A': '静止障碍绕行',
}


@dataclass
class Recording:
    folder: Path
    method: str
    case: str
    condition: str
    attempt: int
    output: Path
    started: float
    native_ready: bool
    native_failed: bool

    @property
    def log(self):
        return self.output.with_suffix('.log')

    @property
    def family(self):
        return self.case.split('_', 1)[0]


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def discover():
    if (OUTPUT/'historical_videos_disabled.json').exists():
        return
    for path in RESULTS.glob('p[0-9]*_*/cells/*/*/P*_attempt_*/evaluator_process.json'):
        folder = path.parent
        campaign, _, case, condition, attempt = folder.relative_to(RESULTS).parts
        match = re.fullmatch(r'(P(\d+))_attempt_(\d+)',attempt)
        if not match or not campaign.startswith(match[1].lower()+'_'):
            continue
        receipt = read(path)
        if '41000' not in receipt.get('command',[]):
            continue
        method, rank = match[1], int(match[3])
        stem = '{}_{}_attempt_{}_CARLA和BEV.mp4'.format(case,condition,rank)
        attempted = read(folder.parent/(attempt+'_launch.json'))
        exited = receipt.get('status') == 'EXITED'
        yield Recording(folder, method, case, condition, rank, OUTPUT/method/stem,
            attempted.get('start',path.stat().st_mtime), exited and receipt.get('returncode')==0,
            exited and receipt.get('returncode')!=0)


def revision(record):
    return int(record.method[1:])


def remove_old_videos(latest_revision):
    """Remove rendered MP4s from superseded revisions in the worker output only."""
    for folder in OUTPUT.iterdir():
        match = re.fullmatch(r'P(\d+)', folder.name)
        if not match or int(match[1]) >= latest_revision or folder.is_symlink() or not folder.is_dir():
            continue
        for video in folder.glob('*_attempt_*_CARLA和BEV*.mp4'):
            try:
                video.unlink()
            except FileNotFoundError:
                pass


def index(recordings):
    details = {record.output: read(record.output.with_suffix('.json'))
               for record in recordings if record.output.is_file()}
    available = [record for record in recordings if details.get(record.output)]
    lines = ['# TrustRisk 原生测试录像','']
    research = RESULTS/'decision_research_20261202'
    if (research/'研究记录.md').is_file():
        lines.extend(['[风险场修复研究与原生复测录像]({})'.format(research/'研究记录.md'), ''])
    revised = RESULTS/'scenario_diversity_20261128/fixture_regression_v3'
    if (revised/'plan.json').is_file():
        lines.extend(diversity_video_index(revised, '修复后全场景复测'))
    lines.extend(diversity_video_index())
    follow = RESULTS / 'scenario_diversity_20261128/follow_route_retest'
    if (follow / 'plan.json').exists():
        lines.extend(['## 跟车路线修复复测', '', '| 方法 | 原生结果 | CARLA + BEV |',
                      '|---|---|---|'])
        for method in ('M2', 'P26'):
            folder = follow / 'Scenario2_FollowLeadingVehicle' / method / 'attempt_1'
            result = read(folder / 'result.json')
            receipt = read(folder / 'video_receipt.json')
            video = folder / (method + '_CARLA和BEV.mp4')
            ready = (video.is_file() and receipt.get('coverage_verified')
                     and receipt.get('presentation_quality') == 'HIGH_720P_V1'
                     and not any(receipt.get(k) for k in ('error', 'black_frames', 'white_frames')))
            lines.append('| {} | {} | {} |'.format(method, result.get('native_status', '待结果'),
                         '[播放]({})'.format(video) if ready else '待完整高画质出片'))
        lines.append('')
    temporal=RESULTS/'scenario_diversity_20261128/level_persistence_20261128'
    if (temporal/'plan.json').exists():
        lines.extend(['## 等级稳定策略原生复测（候选）','',
            '有风险场，L2连续安全3秒才退出；紧急L3保留。项目41000独立验证，未通过前不替换主队列。','',
            '| 场景 | 原生结果 | CARLA + BEV |','|---|---|---|'])
        for job in read(temporal/'plan.json'):
            folder=temporal/job['case']/'P26/attempt_1'
            result=read(folder/'result.json');receipt=read(folder/'video_receipt.json')
            video=folder/'P26_CARLA和BEV.mp4'
            valid=(video.exists() and receipt.get('presentation_quality')=='HIGH_720P_V1'
                and receipt.get('coverage_verified') and not receipt.get('error')
                and not receipt.get('black_frames') and not receipt.get('white_frames'))
            lines.append('| {} | {} | {} |'.format(job['kind'],result.get('native_status','原生验证中'),
                '[播放]({})'.format(video) if valid else '待完整高画质出片'))
        lines.append('')
    if (OUTPUT/'historical_videos_disabled.json').exists():
        path = OUTPUT/'录像目录.md'
        path.write_text('\n'.join(lines)+'\n')
        return
    lines.extend(['## P26 回归录像','',
        '已出片 {} 段，覆盖 {} 类场景。'.format(len(available), len({record.family for record in available})),
        '左侧为 CARLA，右侧为同帧 BEV。L2 一栏记录首次触发时刻，风险热图按当时的决策记录显示。',
        'C0 为零附加路侧时延，C1 为 400 ms。目录只保留最新测试版本的录像，新测试结束后自动出片。','',
        '| 场景类别 | 版本 | 场景条件 | 尝试 | 原生运行 | 首次 L2（片内） | 录像 |',
        '|---|---|---|---:|---|---|---|'])
    family_order = {family: order for order, family in enumerate(SCENE_NAMES)}
    for record in sorted(recordings, key=lambda entry: (
        family_order.get(entry.family, len(SCENE_NAMES)), -int(entry.method[1:]),
        entry.case, entry.condition, entry.attempt,
    )):
        receipt = details.get(record.output)
        l2 = '—'
        if receipt:
            status = receipt['native_status']
            outcome = '{} · {:.1f}%'.format(
                '受阻' if 'blocked' in status.lower() else '完成' if status=='Completed' else status,
                receipt['native_route_pct'])
            link = '[MP4 · {:.1f} 秒]({})'.format(receipt['duration_s'],record.output.relative_to(OUTPUT).as_posix())
            first_l2 = receipt['first_l2_s']
            l2 = '未触发' if first_l2 is None else '{:.1f} 秒'.format(first_l2)
            verdict = read(record.folder.parent/(record.method+'_receipt.json'))
            if verdict.get('source','').endswith(record.folder.name):
                if verdict.get('safe_hold'):
                    outcome = '规定安全等待通过'
                elif verdict.get('safe_full_passage'):
                    outcome = '安全完整通行'
                else:
                    outcome += ' · 安全完整通行未达标'
        elif record.native_failed:
            outcome, link = '原生运行中断', '待完整录制'
        else:
            outcome = '原生仿真结束' if record.native_ready else '原生仿真中'
            link = '待导出' if record.native_ready else '等待仿真结束'
            if record.log.exists():
                link += ' · [导出日志]({})'.format(record.log.relative_to(OUTPUT).as_posix())
        lines.append('| {} | {} | {}/{} | {} | {} | {} | {} |'.format(
            SCENE_NAMES.get(record.family, record.family), record.method, record.case, record.condition,
            record.attempt, outcome, l2, link))
    value = '\n'.join(lines)+'\n'
    path = OUTPUT/'录像目录.md'
    if not path.exists() or path.read_text() != value:
        temporary = path.with_suffix('.tmp')
        temporary.write_text(value)
        temporary.replace(path)


def diversity_video_index(paired=None, title='全部交互类型配对测试'):
    folder = RESULTS/'scenario_diversity_20261128'
    work=read(folder/'CURRENT_WORK.json')
    paired=paired or Path(work.get('active_campaign',str(folder/'paired')))
    if (paired/'plan.json').exists():
        lines = ['## '+title,'',
            '21 类交互各一个配置，共 42 次原生测试。M2 保留 TrustRisk、关闭风险场；P26 启用风险场。',
            '画面标注实时等级、车速及 RiskField 开关与介入状态。未结束的录像不作为可播放成片。',
            '当前阶段：'+str(read(paired/'state.json').get('stage','待运行'))+'。完整交互要求事件实际结束并继续观察3秒；原生路线完成不能替代这一标准。','',
            '| 交互类型 | 方法 | 原生结果 | CARLA + BEV MP4 |','|---|---|---|---|']
        for job in read(paired/'plan.json'):
            for method in ('M2','P26'):
                directory = paired/job['case']/method/'attempt_1'
                result=read(directory/'result.json')
                details=read(directory/'video_receipt.json')
                path=directory/(method+'_CARLA和BEV.mp4')
                link='待录制'
                if (details.get('frames',0) and path.exists() and
                        details.get('presentation_quality')=='HIGH_720P_V1' and details.get('coverage_verified') and
                        not details.get('error') and not details.get('black_frames') and not details.get('white_frames')):
                    link='[播放]({})'.format(path)
                    if details.get('error'):link+=' · 完整性异常'
                    if details.get('black_frames') or details.get('white_frames'):link+=' · 相机异常帧'
                elif details.get('error'):link='录像不完整，正在重新出片'
                elif details.get('frames',0):link='低画质预览，待高画质完整出片'
                elif directory.exists():link='运行或出片中'
                lines.append('| {} | {} | {} | {} |'.format(job['kind'],method,
                    (result.get('native_status','待运行')+(' · 交互完成已核验' if result.get('safe_complete_interaction') else ' · 完整交互未核验' if result else '')),link))
        state=read(paired/'state.json')
        pilot=state.get('pilot')
        if pilot:
            pilot=Path(pilot)
            lines.extend(['','### 完整交互与平顺控制对照验证','',
                '正在先验证同一场景的原控制与平顺控制，验证通过后自动进行21类配对。',
                '| 方法 | 状态 | 视频 |','|---|---|---|'])
            for job in read(pilot/'plan.json') or []:
                for method in ('M2','P26'):
                    directory=pilot/job['case']/method/'attempt_1'
                    result=read(directory/'result.json');receipt=read(directory/'video_receipt.json')
                    path=directory/(method+'_CARLA和BEV.mp4')
                    valid=(path.exists() and receipt.get('coverage_verified') and
                        receipt.get('presentation_quality')=='HIGH_720P_V1' and not receipt.get('error'))
                    lines.append('| {} | {} | {} |'.format(method,result.get('native_status','原生验证中'),
                        '[播放]({})'.format(path) if valid else '待完整高画质出片'))
        lines.append('')
        return lines
    names = {
        'ChangeLane':'变道交互','ConstructionSetupCrossing':'施工区横穿',
        'CutIn':'车辆切入','FollowLeadingVehicle':'前车制动跟随',
        'FollowLeadingVehicleWithObstacle':'跟车遇障碍',
        'HighRiskUnprotectedLeftTurn':'危险无保护左转',
        'HighRiskIllegalJunctionIntrusion':'违规路口侵入',
        'HighRiskForcedCutIn':'近距离强制切入',
        'SignalJunctionCrossingRoute':'信号路口交互',
        'NoSignalJunctionCrossingRoute':'无信号路口背景交互',
        'ManeuverOppositeDirection':'借道绕障遇对向车',
        'NoSignalJunctionCrossing':'无信号路口横向来车',
        'VehicleTurningRight':'右转遇横穿者','VehicleTurningLeft':'左转遇横穿者',
        'VehicleTurningRoute':'转弯遇横穿者','StationaryObjectCrossing':'静止障碍',
        'DynamicObjectCrossing':'动态横穿',
        'OppositeVehicleRunningRedLight':'闯红灯来车',
        'OtherLeadingVehicle':'多前车交互',
        'SignalizedJunctionLeftTurn':'有信号路口左转',
        'SignalizedJunctionRightTurn':'有信号路口右转',
    }
    clips = {}
    receipts = list(folder.glob('*/junction_attempt_*/video_receipt.json'))
    receipts += list(folder.glob('*/hud_attempt_*/video_receipt.json'))
    for receipt in receipts:
        details = read(receipt)
        video = receipt.with_name('M2_CARLA和BEV.mp4')
        if not video.is_file() or details.get('frames',0)<20:
            continue
        case = receipt.parent.parent.name
        kind = case.split('_',1)[1]
        attempt = int(receipt.parent.name.rsplit('_',1)[1])
        previous = clips.get(kind)
        if previous is None or video.stat().st_mtime>previous[2].stat().st_mtime:
            clips[kind] = attempt,case,video,details,receipt.parent
    lines = ['## 新增交互场景','',
        '当前视频来自 M2 原生预验证。CARLA 与 BEV 已录制，录像完整性核验状态逐段列出。','',
        '| 新增交互 | 场景与方法 | 原生结果 | 录像状态 | MP4 |',
        '|---|---|---|---|---|']
    for kind in sorted(names,key=lambda key:key not in clips):
        if kind not in clips:
            lines.append('| {} | M2 | — | 待录制或导出 | — |'.format(names[kind]))
            continue
        attempt,case,video,details,directory = clips[kind]
        native = read(directory/'native_receipt.json').get('native_records',[])
        outcome = native[0]['status'] if native else '终点待核验'
        verdict = '末帧同步待复核' if details.get('error') else '完整性待复核'
        link = Path(os.path.relpath(video,OUTPUT)).as_posix()
        lines.append('| {} | {} / M2 / 尝试 {} | {} | {} | [播放 · {:.1f} 秒]({}) |'.format(
            names[kind],case,attempt,outcome,verdict,details['frames']/20.,link))
    lines.append('')
    return lines


def export(record):
    record.output.parent.mkdir(parents=True,exist_ok=True)
    env = dict(os.environ,SDL_VIDEODRIVER='dummy',SDL_AUDIODRIVER='dummy',
               OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2')
    with record.log.open('a') as log:
        print('Starting native replay export',time.strftime('%Y-%m-%d %H:%M:%S'),file=log,flush=True)
        return subprocess.run([sys.executable,'-u','-m','bev.render_trial_video',
            str(record.folder),str(record.output)],cwd=str(ROOT/'experiments/risk_field_decision'),
            env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1200).returncode


def main():
    OUTPUT.mkdir(exist_ok=True)
    retry_at = {}
    while True:
        observed = list(discover())
        if not observed:
            index([])
            time.sleep(15)
            continue
        current = max(map(revision, observed))
        jobs = sorted((record for record in observed if revision(record)==current), key=lambda record:record.started)
        remove_old_videos(current)
        index(jobs)
        now = time.monotonic()
        job = next((record for record in jobs if record.native_ready
                    and not (record.output.is_file() and record.output.with_suffix('.json').is_file())
                    and now >= retry_at.get(record.folder,0)),None)
        if job is None:
            time.sleep(15)
            continue
        try:
            with socket.create_connection(('127.0.0.1',REPLAY_PORT),timeout=2):
                pass
            if export(job) != 0:
                raise RuntimeError('See '+str(job.log))
            print('Encoded',job.output,flush=True)
        except (OSError,RuntimeError,subprocess.TimeoutExpired) as error:
            print('Replay retry for',job.folder,':',error,flush=True)
            retry_at[job.folder] = time.monotonic()+90


if __name__ == '__main__':
    main()
