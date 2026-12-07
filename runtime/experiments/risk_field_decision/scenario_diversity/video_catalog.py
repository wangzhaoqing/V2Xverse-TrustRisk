"""One user-facing video per interaction and method; evaluation evidence stays put."""
import fcntl
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

RUNTIME = Path(__file__).resolve().parents[3]
RESULTS = RUNTIME / 'results'
DIRECTORY = RUNTIME.parent / '录像'
METADATA = RESULTS / 'video_catalog'
MANIFEST = METADATA / 'manifest.json'
PLAN = RESULTS / 'scenario_diversity_20261128/fixture_regression_v3/plan.json'
ROOTS = (RESULTS / 'scenario_diversity_20261128', RESULTS / 'decision_research_20261202')
LABELS = {'M2': '无风险场', 'P26': '有风险场'}
SCENE_NAMES = {
    'FollowLeadingVehicle': '跟车', 'CutIn': '相邻车辆切入',
    'DynamicObjectCrossing': '动态目标横穿', 'ConstructionSetupCrossing': '施工区域绕行',
    'ChangeLane': '变道', 'FollowLeadingVehicleWithObstacle': '前车遇障碍',
    'HighRiskForcedCutIn': '高风险强制切入',
    'HighRiskIllegalJunctionIntrusion': '高风险路口违规闯入',
    'HighRiskUnprotectedLeftTurn': '高风险无保护左转',
    'ManeuverOppositeDirection': '借道遇对向来车',
    'NoSignalJunctionCrossing': '无信号路口交叉',
    'NoSignalJunctionCrossingRoute': '无信号路口交叉（路线型）',
    'OppositeVehicleRunningRedLight': '来车闯红灯', 'OtherLeadingVehicle': '其他前车交互',
    'SignalJunctionCrossingRoute': '信号路口交叉（路线型）',
    'SignalizedJunctionLeftTurn': '信号路口左转',
    'SignalizedJunctionRightTurn': '信号路口右转',
    'StationaryObjectCrossing': '静止障碍', 'VehicleTurningLeft': '左转遇横穿目标',
    'VehicleTurningRight': '右转遇横穿目标', 'VehicleTurningRoute': '转弯交互（路线型）',
}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    temporary = path.with_name(path.name + '.{}.tmp'.format(os.getpid()))
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def enabled():
    return MANIFEST.is_file()


def write_index(state):
    lines=['# 场景录像总入口', '',
           '21 类场景，每类两段同步 CARLA + BEV 录像。点击表格中的“播放”即可打开。', '',
           '每个位置保留该场景、该方法最新的已核验成片，新录像完成后自动替换。尚未重测的场景保留上一轮录像；不同位置可能来自不同批次，这不是同一候选的全量评测成绩。失败录像也保留，不能将“有录像”当作通过。', '',
           '| 序号 | 场景 | 无风险场 | 有风险场 |', '|---|---|---|---|']
    for number, job in enumerate(read(PLAN), 1):
        cells=[]
        for method in LABELS:
            entry=state['entries'].get(job['case']+'/'+method)
            if not entry:
                cells.append('待完整录像');continue
            result=read(Path(entry['source_trial'])/'result.json')
            status=str(result.get('native_status',''))
            outcome=('发生碰撞' if result.get('collision_count',0)>0 else
                     '安全完整通行' if result.get('safe_complete_interaction') else
                     '受阻' if 'blocked' in status.lower() else
                     '超时' if 'timed out' in status.lower() else '未完成安全交互')
            cells.append('[播放]({}) · {}'.format(entry['video'],outcome))
        lines.append('| {:02d} | {}（{}） | {} | {} |'.format(number,
            SCENE_NAMES.get(job['kind'],job['kind']),job['kind'],*cells))
    lines.extend(['', '两组均保留 TrustRisk；“无风险场”关闭风险场，“有风险场”为对应录像时的完整研究方法。', '',
                  '[录像来源、批次及校验记录]({})'.format(MANIFEST), ''])
    path=DIRECTORY/'总入口.md'
    temporary=path.with_name(path.name+'.{}.tmp'.format(os.getpid()))
    temporary.write_text('\n'.join(lines));temporary.replace(path)


def resolve_video(folder, method):
    """Never lend a newer trial's video to an older trial's acceptance gate."""
    folder = Path(folder).resolve()
    local = folder / (method + '_CARLA和BEV.mp4')
    if local.is_file() or not enabled():
        return local
    key = folder.parent.parent.name + '/' + method
    entry = read(MANIFEST).get('entries', {}).get(key, {})
    video = Path(entry.get('video', str(local)))
    if entry.get('source_trial') != str(folder) or not video.is_file():
        return local
    stat = video.stat()
    if stat.st_size != entry['size_bytes'] or stat.st_mtime_ns != entry['mtime_ns']:
        return local
    for name, expected in entry['evidence_sha256'].items():
        path = folder / name
        if not path.is_file() or digest(path) != expected:
            return local
    return video


def order(folder):
    campaign = folder.parents[2]
    manifest = campaign / 'candidate_manifest.json'
    frozen = read(manifest).get('frozen_at') if manifest.is_file() else None
    if frozen:
        return datetime.fromisoformat(frozen.replace('Z', '+00:00')).timestamp()
    return (folder / 'result.json').stat().st_mtime


def synchronize(initialize=False):
    """Called after HQ receipt validation, before evaluation/index gates."""
    if (METADATA/'current_round.json').is_file():
        from round_runner import refresh_catalog
        return refresh_catalog()
    if not initialize and not enabled():
        return None
    from shared_pair_gate import video_verified
    METADATA.mkdir(parents=True, exist_ok=True)
    with (METADATA / 'catalog.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read(MANIFEST) if enabled() else {'entries': {}, 'schema': 1}
        cases = {job['case']: job['kind'] for job in read(PLAN)}
        entries = state['entries']
        candidates = {}
        for root in ROOTS:
            for video in root.rglob('*_CARLA和BEV.mp4'):
                folder = video.parent
                method = folder.parent.name
                case = folder.parent.parent.name
                if method not in LABELS or case not in cases:
                    continue
                result = folder / 'result.json'
                if not result.is_file() or not read(result).get('native_records'):
                    continue
                if not video_verified(folder, method):
                    continue
                key = case + '/' + method
                rank = order(folder)
                if key not in candidates or rank > candidates[key][0]:
                    candidates[key] = (rank, video, folder, case, method)
        if initialize and set(candidates) | set(entries) != {
                case + '/' + method for case in cases for method in LABELS}:
            raise RuntimeError('Refusing cleanup: not all 42 slots have verified videos')
        for key, (rank, video, folder, case, method) in sorted(candidates.items()):
            old = entries.get(key)
            if old and rank < old['order']:
                continue
            destination = DIRECTORY / cases[case] / (LABELS[method] + '.mp4')
            destination.parent.mkdir(parents=True, exist_ok=True)
            record = dict(source_trial=str(folder.resolve()), video=str(destination),
                          campaign=folder.parents[2].name, case=case, kind=cases[case],
                          method=method, order=rank, sha256=digest(video),
                          evidence_sha256={name: digest(folder / name) for name in
                              ('result.json', 'video_receipt.json', 'video_quality.json')})
            # Journal the replacement before deleting any prior video bytes.
            with (METADATA / 'publication_history.jsonl').open('a') as out:
                out.write(json.dumps(dict(previous=old, replacement=record), ensure_ascii=False) + '\n')
            video.replace(destination)
            record.update(size_bytes=destination.stat().st_size,
                          mtime_ns=destination.stat().st_mtime_ns)
            entries[key] = record
            atomic_json(MANIFEST, state)
        state.update(directory=str(DIRECTORY), planned_types=len(cases), planned_videos=2*len(cases),
                     note='Latest verified video per method/type, possibly different campaigns. Not a pooled evaluation cohort.')
        atomic_json(MANIFEST, state)
        write_index(state)
        return state


if __name__ == '__main__':
    import sys
    state = synchronize(initialize='--initialize' in sys.argv)
    print(json.dumps({'directory': str(DIRECTORY), 'videos': len(state['entries'])}, ensure_ascii=False))
