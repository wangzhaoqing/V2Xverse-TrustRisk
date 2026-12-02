"""Finalize declared benchmark terminals through native criteria; never edit scores."""
import hashlib
import json
import os
import runpy
import shlex
import sys
from pathlib import Path

VERSION = 'NATIVE_CRITERIA_BENCHMARK_TERMINAL_V1'
ALLOWED = {'COLLISION', 'EGO_ROLLOVER', 'BLOCKED_30S', 'TIME_BUDGET_120S', 'OBSERVATION_END_60S'}

def stage_launcher(root, out, script, here):
    locks = json.loads((here/'TERMINAL_SOURCE_LOCK.json').read_text(encoding='utf8'))
    for rel, expected in locks.items():
        if hashlib.sha256((root/rel).read_bytes()).hexdigest() != expected:
            raise RuntimeError('Terminal integration source mismatch: '+rel)
    import shutil
    shutil.copyfile(here/'native_terminal.py', out/'native_terminal.py')
    shutil.copyfile(here/'public_route_adapter.py', out/'public_route_adapter.py')
    old = 'python ${LEADERBOARD_ROOT}/leaderboard/leaderboard_evaluator_parameter.py'
    if script.count(old) != 1:
        raise RuntimeError('Evaluator entry point differs from reviewed source')
    return script.replace(old, 'python -u '+shlex.quote(str(out/'native_terminal.py'))+
                          ' ${LEADERBOARD_ROOT}/leaderboard/leaderboard_evaluator_parameter.py')

def terminal_cause(exc):
    """Only our exact diagnostic exception is a benchmark terminal."""
    seen = set()
    while isinstance(exc, BaseException) and id(exc) not in seen:
        seen.add(id(exc))
        if type(exc).__name__ == 'PilotEnd' and type(exc).__module__ in ('gho_scene', 'recovery_scene'):
            prefix = 'TRUSTRISK_PILOT_TERMINAL:'
            return str(exc)[len(prefix):] if str(exc).startswith(prefix) else None
        exc = exc.args[0] if exc.args and isinstance(exc.args[0], BaseException) else exc.__cause__
    return None

def make_tick(original, agent_error, get_frame, trace_path):
    def tick(manager, timestamp):
        try:
            return original(manager, timestamp)
        except agent_error as exc:
            reason = terminal_cause(exc)
            if reason not in ALLOWED:
                raise
            trace = Path(trace_path())
            terminal_path = trace.with_name(trace.stem.replace('_timing', '')+'_terminal.json')
            terminal = json.loads(terminal_path.read_text(encoding='utf8'))
            if terminal.get('reason') != reason or terminal.get('frame') != get_frame():
                raise RuntimeError('Terminal receipt does not match current simulator frame') from exc
            if reason == 'COLLISION' and not terminal.get('events'):
                raise RuntimeError('Collision terminal lacks callback evidence') from exc
            # The exception occurred before this frame's normal tree tick. Consume
            # actual criterion callback buffers, then use the normal stop/statistics
            # lifecycle. No world advance, replacement control, fabricated event,
            # status assignment, or score rewrite occurs here.
            updated = []
            for i, tree in enumerate(manager.scenario_tree):
                tree.tick_once()
                updated.append(i)
            if not updated:
                raise RuntimeError('No native scenario tree to finalize') from exc
            manager._running = False
            receipt = dict(version=VERSION, reason=reason, frame=get_frame(),
                           criteria_ticked=updated, scores_rewritten=False,
                           world_ticks_added=0, ego_controls_added=0,
                           scope='Native criteria under declared benchmark terminal; not unmodified leaderboard protocol')
            (trace.parent/'native_terminal_receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf8')
            print('[TRUSTRISK_NATIVE_TERMINAL] '+reason, flush=True)
    return tick

def main():
    entry = Path(sys.argv[1]).resolve()
    sys.argv = [str(entry)] + sys.argv[2:]
    sys.path.insert(0, str(entry.parent))
    import public_route_adapter
    public_route_adapter.install()
    from leaderboard.scenarios.scenario_manager import ScenarioManager, AgentError
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    ScenarioManager._tick_scenario = make_tick(
        ScenarioManager._tick_scenario, AgentError,
        lambda: CarlaDataProvider.get_world().get_snapshot().frame,
        lambda: os.environ['TRUSTRISK_RSU_TRACE'])
    original_stdout = sys.stdout
    try:
        runpy.run_path(str(entry), run_name='__main__')
    finally:
        # The pinned evaluator replaces sys.stdout with Logger.flush(), which is
        # a no-op. Flush its last file write and the underlying original stream.
        last_file = getattr(sys.stdout, 'log', None)
        if last_file is not None and not last_file.closed:
            last_file.flush()
        original_stdout.flush()

if __name__ == '__main__':
    main()
