"""P22 memory admission and per-cell usage receipts on the project host."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
UNIT = 'v2xverse-p22.service'
GIB = 1 << 30
HIGH = 10 * GIB
CAP = 11 * GIB
DESKTOP_RESERVE = 2 * GIB
POLL_S = 15


def cgroup():
    entries = Path('/proc/self/cgroup').read_text().splitlines()
    rel = next(line[3:] for line in entries if line.startswith('0::'))
    group = Path('/sys/fs/cgroup') / rel.lstrip('/')
    if (group.name != UNIT or int((group/'memory.max').read_text()) != CAP or
            int((group/'memory.high').read_text()) != HIGH or
            (group/'memory.swap.max').read_text().strip() != '0' or
            int(Path('/proc/self/oom_score_adj').read_text()) < 700):
        raise RuntimeError('Use guarded_p22.sh to dispatch the transient P22 memory-limited unit')
    return group


def available():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    raise RuntimeError('Kernel MemAvailable unavailable')


def save(path, data):
    temporary = path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    temporary.write_text(json.dumps(data, indent=2)+'\n')
    temporary.replace(path)


def counters(group):
    return {name:int(value) for name,value in
            (line.split() for line in (group/'memory.events').read_text().splitlines())}


def sample_memory(group, cell_dir, condition):
    stats = dict(line.split() for line in (group/'memory.stat').read_text().splitlines())
    scene = cell_dir/'run'/('M2_'+condition+'_scene.jsonl')
    return dict(unix_s=time.time(), host_available_bytes=available(),
                cgroup_current_bytes=int((group/'memory.current').read_text()),
                cgroup_anon_bytes=int(stats['anon']), cgroup_file_bytes=int(stats['file']),
                memory_pressure=(group/'memory.pressure').read_text().splitlines(),
                events=counters(group), scene_log_bytes=scene.stat().st_size if scene.is_file() else 0)


def run(arguments):
    if len(arguments) != 4 or arguments[0] != 'p22' or arguments[-1] != '--show-bev':
        raise ValueError('Expected p22 CASE CONDITION --show-bev')
    group = cgroup()
    case, condition = arguments[1:3]
    if [case, condition] not in json.loads((HERE/'P22_ORDER.json').read_text())['cells']:
        raise ValueError('Undeclared P22 case')
    output = HERE/'p22_resource.json'
    cell_dir = HERE/'trials/p22'/case/condition
    if cell_dir.exists():
        raise RuntimeError('Preserve existing trial: '+str(cell_dir))
    before = counters(group)
    details = dict(revision='p22', cell=[case,condition], unit=UNIT, cgroup=str(group),
                   limit_bytes=CAP, high_bytes=HIGH, desktop_reserve_bytes=DESKTOP_RESERVE,
                   minimum_start_available_bytes=CAP + DESKTOP_RESERVE)
    while True:
        mem = available()
        ready = mem >= CAP + DESKTOP_RESERVE
        details.update(status='RUNNING' if ready else 'WAITING_FOR_MEMORY',
                       mem_available_bytes=mem, updated_unix_s=time.time())
        save(output, details)
        progress_path = HERE/'progress.json'
        progress = json.loads(progress_path.read_text())
        if (progress.get('revision') == 'p22' and progress.get('remaining', [])[:1] == [[case, condition]]
                and progress.get('status') != details['status']):
            progress.update(status=details['status'], current=[case,condition], resource=output.name)
            save(progress_path, progress)
        if ready:
            break
        time.sleep(POLL_S)
    with subprocess.Popen([sys.executable, '-u', str(HERE/'trial.py')] + arguments) as process:
        while process.poll() is None:
            try:
                process.wait(timeout=POLL_S)
            except subprocess.TimeoutExpired:
                pass
            if cell_dir.is_dir():
                sample=sample_memory(group,cell_dir,condition)
                with (cell_dir/'host_memory_samples.jsonl').open('a') as stream:
                    stream.write(json.dumps(sample)+'\n')
                details.update(updated_unix_s=sample['unix_s'],
                               mem_available_bytes=sample['host_available_bytes'],
                               cgroup_current_bytes=sample['cgroup_current_bytes'])
                save(output,details)
    after = counters(group)
    events = {key:after[key] - before.get(key,0) for key in after}
    oom = events.get('oom_kill',0) > 0 or events.get('oom_group_kill',0) > 0
    code = process.returncode or (137 if oom else 0)
    peak = group/'memory.peak'
    details.update(status='RESOURCE_OOM' if oom else 'EXITED', returncode=code,
                   trial_returncode=process.returncode, cgroup_event_deltas=events,
                   cgroup_peak_since_unit_start_bytes=int(peak.read_text()) if peak.is_file() else None,
                   updated_unix_s=time.time())
    save(output, details)
    if cell_dir.is_dir():
        temporary = cell_dir/'host_memory.ready'
        save(temporary, details)
        os.link(str(temporary), str(cell_dir/'host_memory.json'))
        temporary.unlink()
    return code


if __name__ == '__main__':
    raise SystemExit(run(sys.argv[1:]))
