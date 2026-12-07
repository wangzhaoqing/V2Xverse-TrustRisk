"""Dispatch a complete, paired 42-trial round across isolated CARLA worlds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
import fcntl
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
VIDEO = ROOT.parent/'录像'
CATALOG = ROOT/'results/video_catalog'
TZ = timezone(timedelta(hours=8))
METHODS = ('M2', 'P26', 'MPPI_NO_FIELD', 'V2X_ORIGINAL')
LABELS = {'M2':'无风险场', 'P26':'有风险场', 'MPPI_NO_FIELD':'TrustRisk＋L2 MPPI（无风险场）', 'V2X_ORIGINAL':'V2XVerse原始策略'}
LOCK = threading.RLock()


def now():
    return datetime.now(TZ).isoformat(timespec='seconds')


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, ValueError):
        return default


def methods(campaign):
    configured=tuple(read(Path(campaign)/'round.json',{}).get('methods',METHODS))
    if not configured or any(m not in METHODS for m in configured):raise ValueError('Invalid round methods')
    return configured

def denominator(campaign):
    return len(read(Path(campaign)/'plan.json'))*len(methods(campaign))


def planned_folder(campaign, case, method):
    attempt=read(Path(campaign)/'supplement.json',{}).get('reruns',{}).get(case+'/'+method,{}).get('attempt','attempt_1')
    return Path(campaign)/case/method/attempt


def passing(result):
    # User-defined arrival acceptance, distinct from event-closure audit.
    return bool(result and result.get('native_records') and result.get('collision_count') == 0
                and (result.get('arrival_success') or result.get('safe_complete_interaction')))


def selected_folder(campaign, case, method):
    original=Path(campaign)/case/method/'attempt_1'
    config=read(Path(campaign)/'supplement.json',{}).get('reruns',{}).get(case+'/'+method,{})
    if config.get('selection_mode')=='verified_video':
        chosen=original.parent/config.get('selected_attempt','attempt_1')
        if chosen != original and passing(read(chosen/'result.json')) and read(chosen/'video_quality.json',{}).get('ok'):
            return chosen
        return original
    target=planned_folder(campaign,case,method)
    if target != original and passing(read(target/'result.json')):
        return target
    return original


def save(path, obj):
    path = Path(path)
    temporary = path.with_name(path.name+'.{}.{}.tmp'.format(os.getpid(), threading.get_ident()))
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def summarize(campaign):
    plan = read(campaign/'plan.json')
    totals = {m:dict(planned=len(plan), finished=0, native_terminal=0, safe=0,
                    collision_conditions=0, collision_events=0, missing_terminal=0, arrival_success=0) for m in methods(campaign)}
    rows = []
    for job in plan:
        for method in methods(campaign):
            folder = selected_folder(campaign,job['case'],method)
            result = read(folder/'result.json')
            if result is None:
                continue
            rows.append(dict(case=job['case'], method=method, result=result,
                             result_sha256=digest(folder/'result.json')))
            group = totals[method]
            group['finished'] += 1
            terminal = bool(result.get('native_records'))
            group['native_terminal'] += int(terminal)
            group['missing_terminal'] += int(not terminal)
            group['arrival_success'] += int(result.get('arrival_success', result.get('safe_complete_interaction',False)))
            group['safe'] += int(passing(result))
            collisions = result.get('collision_count') or 0
            group['collision_conditions'] += int(collisions > 0)
            group['collision_events'] += collisions
    report = dict(round=campaign.name, fixed_denominator=denominator(campaign), types=len(plan),
                  finished=sum(g['finished'] for g in totals.values()), totals=totals,
                  updated_at=now(), results=rows,
                  acceptance='Zero-collision arrival; native interaction closure and traffic violations separately audited')
    first_totals={}
    retries=[]
    for method in methods(campaign):
        first=[read(campaign/job['case']/method/'attempt_1/result.json') for job in plan]
        first=[r for r in first if r]
        first_totals[method]=dict(finished=len(first),safe=sum(passing(r) for r in first),
            collision_conditions=sum((r.get('collision_count') or 0)>0 for r in first))
        for job in plan:
            config=read(campaign/'supplement.json',{}).get('reruns',{}).get(job['case']+'/'+method,{})
            attempts=config.get('attempts',[config.get('attempt','attempt_1')])
            for attempt in attempts:
                if attempt=='attempt_1':continue
                target=campaign/job['case']/method/attempt
                result=read(target/'result.json')
                retries.append(dict(case=job['case'],method=method,attempt=target.name,
                    finished=bool(result),passed=passing(result),native_status=result.get('native_status') if result else None,
                    original_result=str(campaign/job['case']/method/'attempt_1/result.json'),retry_result=str(target/'result.json')))
    report.update(first_attempt_totals=first_totals,retests=retries,
        selected_after_retest=True if retries else False)
    save(campaign/'round_report.json', report)
    return report


def video_quality(folder, method, campaign):
    path = folder/(method+'_CARLA和BEV.mp4')
    receipt = read(folder/'video_receipt.json', {})
    expected = []
    for line in (folder/'decision_hud.jsonl').read_text().splitlines() if (folder/'decision_hud.jsonl').is_file() else []:
        row = json.loads(line)
        if row.get('level') is not None or (row.get('trustrisk_enabled') is False and row.get('plan')):
            expected.append(int(row['frame']))
    actual = []
    for line in (folder/'video_frames.jsonl').read_text().splitlines() if (folder/'video_frames.jsonl').is_file() else []:
        row = json.loads(line)
        if row['camera_frame'] != row['bev_frame']:
            raise ValueError('Camera and BEV frame mismatch')
        actual.append(row['camera_frame'])
    missing = sorted(set(expected)-set(actual))
    ok = bool(path.is_file() and expected and not missing and not receipt.get('error')
              and not receipt.get('black_frames') and not receipt.get('white_frames')
              and receipt.get('presentation_quality') == 'HIGH_720P_NATIVE')
    quality = dict(ok=ok, round=campaign.name, checked_at=now(),
        renderer='native High720P, same world frame; no replay actor birth ambiguity',
        expected_frames=len(expected), encoded_frames=len(actual), missing_frames=missing,
        first_native_frame=min(expected) if expected else None,
        last_native_frame=max(expected) if expected else None,
        black_frames=receipt.get('black_frames'), white_frames=receipt.get('white_frames'),
        error=receipt.get('error'), sha256=digest(path) if path.is_file() else None)
    save(folder/'video_quality.json', quality)
    return quality


def refresh_catalog():
    """Only this round can populate the sole public video folder."""
    from video_catalog import SCENE_NAMES
    with LOCK:
        pointer = read(CATALOG/'current_round.json')
        if not pointer:
            return None
        campaign = Path(pointer['campaign'])
        meta = read(campaign/'round.json')
        video_dir = Path(meta.get('video_directory', str(VIDEO)))
        plan = read(campaign/'plan.json')
        state = read(CATALOG/'manifest.json', {'entries':{}})
        if state.get('round') != campaign.name:
            state = dict(entries={}, round=campaign.name)
        for job in plan:
            for method in methods(campaign):
                key = job['case']+'/'+method
                folder = selected_folder(campaign,job['case'],method)
                quality = read(folder/'video_quality.json', {})
                source = folder/(method+'_CARLA和BEV.mp4')
                if not quality.get('ok') or (key in state['entries'] and state['entries'][key].get('source_trial')==str(folder)) or not source.is_file():
                    continue
                destination = video_dir/job['kind']/(LABELS[method]+'.mp4')
                destination.parent.mkdir(parents=True, exist_ok=True)
                old=state['entries'].get(key)
                if old:
                    history=read(campaign/'replaced_video_history.json',[])
                    history.append(dict(old=old,replaced_at=now(),new_trial=str(folder)))
                    save(campaign/'replaced_video_history.json',history)
                source.replace(destination)
                state['entries'][key] = dict(case=job['case'], kind=job['kind'], method=method,
                    source_trial=str(folder), campaign=campaign.name, video=str(destination),
                    sha256=quality['sha256'], size_bytes=destination.stat().st_size,
                    mtime_ns=destination.stat().st_mtime_ns,
                    evidence_sha256={name:digest(folder/name) for name in ('result.json','video_receipt.json','video_quality.json')})
        state.update(directory=str(video_dir), round=campaign.name, planned_types=len(plan),
                     planned_videos=denominator(campaign), round_started_at=meta['started_at'],
                     round_finished_at=meta.get('finished_at'))
        save(CATALOG/'manifest.json', state)
        lines = ['本轮测试时间：{}；结束：{}'.format(meta['started_at'], meta.get('finished_at') or '进行中'), '',
                 '路径规划方法：{}'.format(meta.get('parameters',{}).get('planner_method','C2横向路径与离散速度搜索')), '',
                 '方法记录：{}'.format(meta.get('method_summary','风险场联合规划；具体配置见本轮统一方法与参数。')), '',
                 '# 场景录像总入口', '', '**本轮：{}** · {}类，共{}个方法×场景结果格；方法：{}。'.format(campaign.name,len(plan),denominator(campaign),'、'.join(LABELS[m] for m in methods(campaign))), '',
                 '仅显示本轮录像。待测位置不使用旧轮次补齐；失败和受阻录像照实保留。', '',
                 meta.get('comparison_description','L0使用无风险场代价的MPPI，L2启用风险场；保留紧急L3。'), '',
                 '通过口径：完成路线或满足统一终点容差且全程零碰撞。交互结束证据、交通违规与首次/重测结果另列；重测成功展示不冒充首次成功率。', '',
                 '|序号|场景|'+'|'.join(LABELS[m] for m in methods(campaign))+'|', '|---|---|'+'---|'*len(methods(campaign))]
        for number, job in enumerate(plan, 1):
            cells = []
            for method in methods(campaign):
                folder = selected_folder(campaign,job['case'],method)
                result = read(folder/'result.json')
                entry = state['entries'].get(job['case']+'/'+method)
                status = '待测'
                if result:
                    status = ('安全完整通过' if passing(result) else
                              '碰撞' if (result.get('collision_count') or 0)>0 else
                              str(result.get('native_status','失败')))
                elif folder.is_dir():
                    status = '运行中'
                if result and any(result.get('native_records',[{}])[0].get('infractions',{}).get(k) for k in ('red_light','stop_infraction','outside_route_lanes')):
                    status += '（交通违规另列）'
                target=planned_folder(campaign,job['case'],method)
                if target != folder and folder.name=='attempt_1':
                    status += '；重测'+('仍未通过' if (target/'result.json').exists() else '中')
                if folder.name != 'attempt_1':status += '（重测通过）'
                if entry:
                    cells.append('[播放]({}) · {}'.format(entry['video'], status))
                else:
                    cells.append(status+' · 待完整录像')
            lines.append('|{:02d}|{}（{}）|'.format(number,SCENE_NAMES.get(job['kind'],job['kind']),job['kind'])+'|'.join(cells)+'|')
        summary=summarize(campaign)
        if summary.get('retests'):
            lines += ['', '补充测试开始：{}；另有{}次重测计划，不计成新增场景。'.format(meta.get('supplement_started_at','—'),len(summary['retests']))]
        lines += ['', '统计：'+'；'.join('{} {}/{}安全完整通过'.format(LABELS[m],summary['totals'][m]['safe'],len(plan)) for m in methods(campaign)),
                  '首次结果与重测记录分别保存在实时统计中；替换后的展示表含重测结果。']
        lines += ['', '[本轮实时统计]({})'.format(campaign/'round_report.json'),
                  '[本轮统一方法与参数]({})'.format(campaign/'round.json'), '']
        index = video_dir/(video_dir.name+'_录像入口.md')
        temporary = index.with_name('总入口.{}.tmp'.format(os.getpid()))
        temporary.write_text('\n'.join(lines)); temporary.replace(index)
        save(video_dir/'测试记录.json', dict(started_at=meta['started_at'],
            finished_at=meta.get('finished_at'), method=meta.get('parameters',{}).get('planner_method'),
            planned=denominator(campaign), published_videos=len(state['entries']), campaign=str(campaign), index=str(index)))
        roots = ['# 按时间查看测试轮次', '', '## 完整场景轮次（含保留的V8、V9）']
        pilots = []
        for record in sorted(VIDEO.glob('*/测试记录.json'), reverse=True):
            item=read(record,{})
            link='[{} — {}]({})'.format(item.get('started_at'),item.get('method'),item.get('index'))
            if item.get('planned',21)<21:
                pilots.append(link+' · {}项研发先导，不计入21场景结果'.format(item.get('planned')))
            else:
                roots.append(link)
        if pilots:
            roots += ['## 研发先导（独立统计）']+pilots
        (VIDEO/'总入口.md').write_text('\n\n'.join(roots)+'\n')
        return state


def initialize_catalog(campaign):
    CATALOG.mkdir(parents=True, exist_ok=True)
    VIDEO.mkdir(parents=True, exist_ok=True)
    meta=read(campaign/'round.json')
    stamp=datetime.fromisoformat(meta['started_at']).strftime('%Y-%m-%d_%H-%M-%S')
    video_dir=VIDEO/stamp
    video_dir.mkdir(exist_ok=True)
    meta['video_directory']=str(video_dir)
    save(campaign/'round.json',meta)
    for job in read(campaign/'plan.json'):
        (video_dir/job['kind']).mkdir(exist_ok=True)
    save(CATALOG/'manifest.json', dict(round=campaign.name, entries={}))
    save(CATALOG/'current_round.json', dict(campaign=str(campaign), round=campaign.name))
    refresh_catalog()


def write_units(ports):
    units = []
    directory = Path.home()/'.config/systemd/user'
    executable = ROOT/'carla/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping'
    for port in ports:
        name = 'v2xverse-round-carla-{}.service'.format(port)
        text = '[Unit]\nDescription=V2XVerse isolated round lane {}\n[Service]\nWorkingDirectory={}\n'.format(port,ROOT)
        text += 'ExecStart=/usr/bin/env -u LD_LIBRARY_PATH -u LD_PRELOAD CUDA_VISIBLE_DEVICES=0 {} CarlaUE4 -opengl -RenderOffScreen -carla-port={} -nosound -quality-level=Epic\n'.format(executable,port)
        text += 'TimeoutStopSec=10\nKillMode=control-group\nMemoryHigh=infinity\nMemoryMax=infinity\n'
        (directory/name).write_text(text)
        units.append(name)
    subprocess.check_call(['systemctl','--user','daemon-reload'])
    return units


def gpu_fault():
    result = subprocess.run(['journalctl','-k','-b','-o','cat','--no-pager'], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, universal_newlines=True)
    return [s for s in result.stdout.splitlines() if 'NVRM: Xid' in s or 'Error while waiting for GPU progress' in s]


def fixture_pair_mismatch(campaign):
    """Compare actual initial actor models once both paired fixtures exist."""
    for job in read(campaign/'plan.json'):
        arms = {}
        for method in methods(campaign):
            value = read(campaign/job['case']/method/'attempt_1/scenario_instantiation.json')
            if value is not None:
                arms[method] = [[dict(name=s['name'],actor_types=[a['type'] for a in s['actors']])
                                 for s in group] for group in value]
        if 'M2' in arms and 'P26' in arms and arms['M2'] != arms['P26']:
            return dict(case=job['case'],M2=arms['M2'],P26=arms['P26'],
                reason='Actual paired actor models differ; no comparable-pair claim is permitted.')
    return None


def dispatch_jobs(campaign):
    """Evaluation order only; preserve every fixed planned case/method pair."""
    jobs = [(job,method) for job in read(campaign/'plan.json') for method in methods(campaign)]
    order = read(campaign/'dispatch_order.json',{}).get('priority',[])
    rank = {key:i for i,key in enumerate(order)}
    if len(rank)!=len(order):
        raise ValueError('Duplicate evaluation dispatch priority')
    known = {job['case']+'/'+method for job,method in jobs}
    if not set(order).issubset(known):
        raise ValueError('Dispatch priority contains an unplanned pair')
    jobs.sort(key=lambda pair:rank.get(pair[0]['case']+'/'+pair[1],len(rank)))
    save(campaign/'dispatch_receipt.json',dict(fixed_denominator=len(jobs),
        jobs=[job['case']+'/'+method for job,method in jobs],
        scope='Evaluation order only; no scene identifiers enter the driving method'))
    return jobs


def worker(campaign, port, unit, pending, active, stop):
    complete_round = read(campaign/'execution_policy.json', {}).get('complete_all_conditions', False)
    while not stop.is_set():
        try:
            job, method = pending.get_nowait()
        except queue.Empty:
            return
        key = job['case']+'/'+method
        if (planned_folder(campaign,job['case'],method)/'result.json').exists():
            pending.task_done()
            continue
        active[str(port)] = dict(case=job['case'], method=method, started_at=now())
        env = dict(os.environ, V2X_ROUND_SERVER_UNIT=unit, V2X_ROUND_PORT=str(port),
                   V2X_ROUND_LANE=str(port), V2X_VIDEO_NATIVE_HQ='1')
        command = [sys.executable, '-u', str(HERE/'run_pairs.py'), '--port',str(port),
            '--campaign-dir',str(campaign), '--complete-interaction','--smooth-l0',
            '--level-persistence','--common-policy',str(campaign/'policy'),
            '--fixture-policy',str(campaign/'fixture_policy'),'--cell',job['case'],method,
            '--attempt',planned_folder(campaign,job['case'],method).name]
        started = time.time()
        with (campaign/'logs'/('{}_{}.log'.format(job['case'],method))).open('a') as output:
            process = subprocess.Popen(command, cwd=str(ROOT), env=env, stdout=output,
                stderr=subprocess.STDOUT,start_new_session=True)
            active[str(port)]['pid'] = process.pid
            while process.poll() is None:
                if stop.wait(5):
                    try:
                        os.killpg(process.pid,signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    break
                failure = read(planned_folder(campaign,job['case'],method)/'planning_failure.json') if method=='P26' else None
                if failure and complete_round:
                    if not (campaign/job['case']/method/'attempt_1/planning_failure_retained.json').exists():
                        save(campaign/job['case']/method/'attempt_1/planning_failure_retained.json',
                             dict(at=now(), evidence=failure, action='Continue to native terminal; retain failure in fixed42'))
                if failure and not complete_round and not stop.is_set():
                    save(campaign/'critical_stop.json',dict(at=now(),case=job['case'],method=method,
                        native_status='INTERRUPTED_CRITICAL_PLANNING_FAILURE',planning_failure=failure,
                        reason='Stop this round on repeated actual planner failure before waiting for a native blocked timeout.'))
                    stop.set()
                    continue
                if time.time()-started > 3600:
                    try:
                        os.killpg(process.pid,signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    active[str(port)]['error'] = 'One-hour trial wall timeout'
                    break
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
        folder = planned_folder(campaign,job['case'],method)
        if (folder/'result.json').exists():
            try:
                if not (folder/'video_quality.json').exists():
                    video_quality(folder, method, campaign)
            except Exception as error:
                save(folder/'video_quality.json', dict(ok=False, error=repr(error), at=now()))
            result = read(folder/'result.json',{})
            # Use the same user-defined zero-collision arrival criterion as
            # summaries and pilot promotion. Behavior-tree closure remains
            # a separate recorded metric, not a second hidden stop policy.
            critical = bool(not complete_round and method == 'P26' and not passing(result))
            critical = critical or bool(result.get('stage_error') or
                result.get('native_status') == 'NO_NATIVE_TERMINAL' or
                'Agent crashed' in result.get('native_status',''))
            if critical and not stop.is_set():
                save(campaign/'critical_stop.json',dict(at=now(),case=job['case'],method=method,
                    native_status=result.get('native_status'),collision_count=result.get('collision_count'),
                    result=str(folder/'result.json'),
                    reason='Stop this round at a critical candidate failure; diagnose the common method before restarting all42.'))
                stop.set()
        else:
            folder.mkdir(parents=True, exist_ok=True)
            save(folder/'result.json', dict(case=job['case'], kind=job['kind'], method=method,
                native_status='NO_NATIVE_TERMINAL', stage_error='Worker interrupted; inspect original logs',
                wall_seconds=time.time()-started))
        active.pop(str(port), None)
        pending.task_done()
        if os.environ.get('V2X_EXTRA_LANE') != '1':
            with LOCK:
                summarize(campaign)
                refresh_catalog()
        subprocess.run(['systemctl','--user','stop',unit])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--campaign',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--extra-port',type=int)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    if args.extra_port:
        if gpu_fault():
            raise RuntimeError('Current boot has GPU fault; extra lane not started')
        os.environ['V2X_EXTRA_LANE'] = '1'
        pending = queue.Queue()
        for job in reversed(read(campaign/'plan.json')):
            for method in methods(campaign):
                pending.put((job,method))
        unit = write_units([args.extra_port])[0]
        active, stop = {}, threading.Event()
        from signal import signal, SIGTERM, SIGINT
        signal(SIGTERM,lambda *_:stop.set())
        signal(SIGINT,lambda *_:stop.set())
        try:
            worker(campaign,args.extra_port,unit,pending,active,stop)
        finally:
            subprocess.run(['systemctl','--user','stop',unit])
        return
    ports = [43000+200*i for i in range(args.workers)]
    faults = gpu_fault()
    if faults:
        save(campaign/'state.json',dict(stage='GPU_FAULT_STOPPED', evidence=faults, at=now()))
        return
    guard = (ROOT/'results/video_catalog/round_queue.lock').open('w')
    fcntl.flock(guard, fcntl.LOCK_EX|fcntl.LOCK_NB)
    (campaign/'logs').mkdir(exist_ok=True)
    meta = read(campaign/'round.json')
    if not meta.get('started_at'):
        meta.update(started_at=now(), workers=args.workers, ports=ports)
        save(campaign/'round.json', meta)
        initialize_catalog(campaign)
    units = write_units(ports)
    pending = queue.Queue()
    for job,method in dispatch_jobs(campaign):
        pending.put((job,method))
    active, stop = {}, threading.Event()
    from signal import signal, SIGTERM, SIGINT
    signal(SIGTERM,lambda *_:stop.set())
    signal(SIGINT,lambda *_:stop.set())
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(worker,campaign,p,u,pending,active,stop) for p,u in zip(ports,units)]
            while not all(f.done() for f in futures):
                report = summarize(campaign)
                save(campaign/'state.json',dict(stage='RUNNING_ROUND', round=campaign.name,
                    started_at=meta['started_at'], fixed_denominator=denominator(campaign), finished=report['finished'],
                    active=dict(active), queued=pending.qsize(), updated_at=now()))
                refresh_catalog()
                if gpu_fault():
                    stop.set()
                    save(campaign/'gpu_fault.json',dict(at=now(), evidence=gpu_fault()))
                time.sleep(5)
            for future in futures:
                future.result()
    finally:
        for unit in units:
            subprocess.run(['systemctl','--user','stop',unit])
    report = summarize(campaign)
    meta = read(campaign/'round.json')
    meta.update(finished_at=now(), status=('CRITICAL_STOPPED' if (campaign/'critical_stop.json').is_file()
                else 'PAUSED' if stop.is_set() else 'ROUND_FINISHED'),
                finished_attempts=report['finished'],
                native_terminal_results=sum(g['native_terminal'] for g in report['totals'].values()))
    save(campaign/'round.json',meta)
    save(campaign/'state.json',dict(stage=meta['status'], fixed_denominator=denominator(campaign),
                                   finished=report['finished'], updated_at=now()))
    refresh_catalog()


if __name__ == '__main__':
    main()
