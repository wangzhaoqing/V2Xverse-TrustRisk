"""Commit newly spawned physical actors before the first scenario observation.

Spawn RPC success does not mean the last world snapshot contains the new actors.
This bootstrap tick precedes, and does not replace, the scenario's 40 settling ticks.
"""


def commit_spawned_actors(world, actors):
    ids = [a.id for a in actors if a is not None]
    if not ids or len(ids) != len(set(ids)):
        raise RuntimeError('Invalid physical actor inventory at startup')
    before = world.get_snapshot()
    audit = dict(revision='SPAWN_COMMIT_V1',actor_ids=ids,before_frame=before.frame,
                 missing_before=[i for i in ids if before.find(i) is None],
                 success=False,bootstrap_ticks=0,scenario_settling_ticks=40)
    try:
        tick_frame = world.tick()
        after = world.get_snapshot()
        audit.update(tick_frame=tick_frame,after_frame=after.frame,bootstrap_ticks=1,
                     missing_after=[i for i in ids if after.find(i) is None])
        if tick_frame != after.frame or after.frame != before.frame + 1:
            raise RuntimeError('Startup tick/frame mismatch or another world tick owner')
        if abs(after.timestamp.elapsed_seconds-before.timestamp.elapsed_seconds-.05) > .001:
            raise RuntimeError('Startup simulation step differs from 0.05 seconds')
        if audit['missing_after']:
            raise RuntimeError('Spawned actors absent after commit: '+str(audit['missing_after']))
        audit['success'] = True
    except Exception as exc:
        audit['error'] = repr(exc)
    return audit


def fatal_probe_error(report):
    """Infrastructure failures must not masquerade as completed candidate tests."""
    if report.get('restoration_errors'):
        return 'WORLD_RESTORATION_FAILURE'
    if report.get('frames', 0) == 0:
        return 'NO_SCENE_FRAMES'
    if report.get('frame_gaps'):
        return 'FRAME_CLOCK_GAP'
    if report.get('errors') or report.get('terminal') == 'EXECUTION_FAILURE':
        return 'PROBE_EXECUTION_FAILURE'
    if report.get('terminal') == 'INVALID_TARGET_MISSING_WITHOUT_COLLISION':
        return 'TARGET_DISAPPEARED'
    return None
