"""Offline event diagnostics across five families; no labels enter the agent."""
import math
from alignment import mechanism
from motion import lengths


def project(point, path):
    arc = lengths(path)
    best = None
    for i, (a, b) in enumerate(zip(path, path[1:])):
        dx, dy = b['x']-a['x'], b['y']-a['y']
        den = dx*dx+dy*dy
        if den < 1e-10:
            continue
        u = max(0., min(1., ((point['x']-a['x'])*dx+(point['y']-a['y'])*dy)/den))
        error = math.hypot(point['x']-a['x']-u*dx, point['y']-a['y']-u*dy)
        candidate = (error, arc[i]+u*math.sqrt(den))
        if best is None or candidate < best:
            best = candidate
    if best is None:
        raise ValueError('No usable reference path segment')
    return dict(error_m=best[0],progress_m=best[1])


def review(case, rows, terminal):
    evaluated = dict(case)
    derived = None
    if case['family'] == 'GHO':
        # Existing physical crossing origin, projected offline only. Not a new trigger.
        ego = project(case['origin'], case['ego_path'])
        target = project(case['origin'], case['target_path'])
        evaluated.update(conflict_ego_s=ego['progress_m'],conflict_target_s=target['progress_m'])
        derived = dict(origin=case['origin'],ego=ego,target=target,
                       scope='Offline nominal crossing projection; no controller input')
    if case['family'] in ('GHO','IVI','CUT'):
        evaluated['post_turn_gate_ego_s']=evaluated['conflict_ego_s']+20.
    result = mechanism(evaluated, rows, terminal)
    result['post_event_gate_ego_s']=evaluated.get('post_turn_gate_ego_s')
    result['post_event_gate_reached']=result.get('post_turn_gate_reached',False)
    result.update(family=case['family'],derived_crossing=derived,
                  target_actor_type=case['target_blueprint'],automatic_mechanism_pass=False)
    active = [r for r in rows if not r.get('staging')]
    if case['family'] == 'CUT':
        samples = []
        for r in active:
            p = project(r['target'], case['ego_path'])
            samples.append(dict(frame=r['frame'],elapsed=r['elapsed'],target_path_error_m=p['error_m'],
                                center_progress_gap_m=p['progress_m']-r['ego_s']))
        close = next((r for r in samples if r['target_path_error_m'] <= 1.), None)
        result['cut_observation'] = dict(initial=samples[0] if samples else None,
            final=samples[-1] if samples else None,first_center_within_1m=close,
            note='Center proximity and progress only; not full-body lane occupancy, legal merge or collision proof')
        if terminal.get('reason') != 'COLLISION':
            result['status'] = 'CUT_ALIGNMENT_OBSERVED_REVIEW_BODY_AND_LANES' if close else 'CUT_ALIGNMENT_NOT_OBSERVED'
    result['sampled_overlap_frames'] = [r['frame'] for r in active if r['sampled_obb_overlap']]
    result['observed_path_error_max_m'] = max((r['ego_error_m'] for r in active), default=None)
    result['no_legal_alternative_proven'] = False
    return result
