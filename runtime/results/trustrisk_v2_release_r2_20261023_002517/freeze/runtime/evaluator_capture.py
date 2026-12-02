"""Capture the current evaluator only; retain exit status and original native logs."""
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding='utf8')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def launch(root, out, resultroot, command, env):
    root, out, resultroot = Path(root).resolve(), Path(out).resolve(), Path(resultroot).resolve()
    if resultroot.parent != root/'results' or resultroot.exists():
        raise ValueError('Evaluator result directory must be new and inside project results')
    run_env = dict(env, PYTHONUNBUFFERED='1')
    receipt = dict(command=command, cwd=str(root), result_root=str(resultroot),
                   python_unbuffered=True, status='STARTED', returncode=None)
    write(out/'evaluator_process.json', receipt)
    with (out/'evaluator.log').open('x', encoding='utf8') as stream:
        process = subprocess.run(command, cwd=str(root), env=run_env,
                                 stdout=stream, stderr=subprocess.STDOUT)
    receipt.update(status='EXITED', returncode=process.returncode,
                   stdout_sha256=digest(out/'evaluator.log'))
    # Save status before parsing or copying anything else, including failed runs.
    write(out/'evaluator_process.json', receipt)
    text = (out/'evaluator.log').read_text(encoding='utf8', errors='replace')
    copies = []
    for index, source in enumerate(sorted(resultroot.rglob('log.log'))):
        if source.parent.name != 'log':
            continue
        if resultroot not in source.resolve().parents:
            raise ValueError('Native log escaped the current result directory')
        target = out/('native_evaluator_log_'+str(index)+'.txt')
        with target.open('xb') as destination:
            destination.write(source.read_bytes())
        copies.append(dict(source=str(source), file=target.name, sha256=digest(target)))
        native = target.read_text(encoding='utf8', errors='replace')
        # Native Logger prefixes individual write() calls, including arguments
        # within a print call. Remove only that timestamp for audit parsing;
        # the original bytes and their hashes remain available above.
        normalized = re.sub(r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}  ', '', native)
        text += '\n[NATIVE_LOG_COPY '+target.name+']\n'+normalized
    write(out/'native_log_sources.json', dict(result_root=str(resultroot), files=copies))
    (out/'evaluator_audit.log').write_text(text, encoding='utf8')
    return process, text


def logging_probe(root, out):
    """Exercise the pinned native Logger in a subprocess, without CARLA imports."""
    root, out = Path(root), Path(out)
    source = root/'simulation/leaderboard/leaderboard/leaderboard_evaluator_parameter.py'
    expected = json.loads((Path(__file__).parent/'TERMINAL_SOURCE_LOCK.json').read_text(encoding='utf8'))
    relative = source.relative_to(root).as_posix()
    if digest(source) != expected[relative]:
        raise ValueError('Native Logger source identity mismatch')
    text = source.read_text(encoding='utf8')
    tree = ast.parse(text)
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Logger')
    following = min([n.lineno for n in tree.body if n.lineno > node.lineno]+[len(text.splitlines())+1])
    logger_source = '\n'.join(text.splitlines()[node.lineno-1:following-1])
    folder = out/'logging_probe'
    folder.mkdir(exist_ok=True)
    native = folder/'native.log'
    if native.exists():
        # A resumed batch retains the previous probe; never append a new probe to it.
        prior = json.loads((folder/'receipt.json').read_text(encoding='utf8'))
        if prior.get('passed') and prior.get('source_sha256') == digest(source) and prior.get('native_sha256') == digest(native) and prior.get('stdout_sha256') == digest(folder/'stdout.log'):
            return prior
        raise ValueError('Existing logging probe evidence changed or failed')
    program = 'import sys,time\n'+logger_source+'\n' + "sys.stdout=Logger(sys.argv[1])\nprint('[TRUSTRISK_LOG_CAPTURE_PROBE] ok',flush=True)\nsys.stdout.log.flush()\n"
    (folder/'probe.py').write_text(program, encoding='utf8')
    proc = subprocess.run([sys.executable, '-u', str(folder/'probe.py'), str(native)],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          env=dict(os.environ, PYTHONUNBUFFERED='1'))
    (folder/'stdout.log').write_bytes(proc.stdout)
    passed = proc.returncode == 0 and b'[TRUSTRISK_LOG_CAPTURE_PROBE] ok' in proc.stdout and native.exists() and '[TRUSTRISK_LOG_CAPTURE_PROBE] ok' in native.read_text()
    receipt = dict(passed=passed, returncode=proc.returncode, source_sha256=digest(source),
                   stdout_sha256=digest(folder/'stdout.log'), native_sha256=digest(native) if native.exists() else None,
                   carla_started=False, scope='Logging transport only; not algorithm mode evidence')
    write(folder/'receipt.json', receipt)
    if not passed:
        raise RuntimeError('Native stdout capture probe failed; no CARLA/model run started')
    return receipt
