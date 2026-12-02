"""Physical candidate screening only; does not authorize formal method runs."""
import hashlib
import json
import math
from pathlib import Path

FAMILIES = ['GHO', 'ULT', 'IVI', 'CUT', 'RTV']
MAP_SHA = '7edc53b0be840e177598da7a4ed9571146d7b2595ce280d154c90f92e8a48851'


def read(p):
    return json.loads(Path(p).read_text(encoding='utf8'))


def write(p, obj):
    p = Path(p)
    temp = p.with_suffix(p.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf8')
    temp.replace(p)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def evidence(p):
    return {f.relative_to(p).as_posix(): sha(f) for f in sorted(p.rglob('*'))
            if f.is_file() and '__pycache__' not in f.parts and f.name != 'EVIDENCE.sha256.json'}


def verify(p, hashes):
    p = Path(p).resolve()
    for name, digest in hashes.items():
        f = (p / name).resolve()
        if p not in f.parents or not f.is_file() or sha(f) != digest:
            raise ValueError('Evidence mismatch: ' + name)


def operative_identity(c):
    # Metadata, reference-only ego speeds and labels cannot create a new instance.
    names = ['family', 'ego_path', 'ego_route', 'target_path', 'target_blueprint',
             'target_speed_mps', 'target_start_delay_s', 'ego_start_delay_s',
             'trigger_distance_m', 'start_delay_s', 'release_deadline_s',
             'target_release_ego_s', 'online_contract', 'target_hold',
             'post_merge_deceleration', 'occluder', 'occluder_blueprint','initial_velocity_setup']
    return hashlib.sha256(json.dumps({k: c.get(k) for k in names}, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def validate_candidates(here):
    manifest = read(here / 'CANDIDATES.json')
    expected={'GHO':12,'ULT':16,'IVI':12,'CUT':14,'RTV':13}
    if len(manifest) != 67 or any(sum(x['family'] == f for x in manifest) != expected[f] for f in FAMILIES):
        raise ValueError('Expected 66 retained plus one supplementary physical candidate')
    seen = set()
    for item in manifest:
        f = here / item['file']
        if sha(f) != item['sha256']:
            raise ValueError('Candidate bytes changed: ' + item['candidate_id'])
        c = read(f)
        if c['opendrive_sha256'] != MAP_SHA or c['candidate_id'] != item['candidate_id']:
            raise ValueError('Candidate identity mismatch')
        h = operative_identity(c)
        if h in seen:
            raise ValueError('Duplicate operative candidate')
        seen.add(h)
        if c['requested_level'] is not None or c['calibrated_level'] is not None:
            raise ValueError('Uncalibrated risk level assigned')
    return manifest


def reference_action(case, row):
    """Privileged current-geometry reference. No deployment/method input."""
    e, t = row['ego'], row['target']
    speed = case['ego_speed_mps']
    turn = case.get('turn_range_s')
    if turn and turn[0] <= row['ego_s'] <= turn[1]:
        speed = case.get('turn_speed_mps', speed)
    if case['family'] == 'CUT':
        # Along-route target projection is supplied by the physical runner.
        gap = row['target_on_ego_s'] - row['ego_s'] - e['ex'] - t['ex']
        if row['target_s'] >= case['cut']['nominal_approach_m']:
            return min(speed, max(0., t['speed'] + .35 * (gap - 8.))), gap < 4., 'GT_FOLLOW'
        return speed, False, 'GT_APPROACH'
    hold = case.get('reference_hold_ego_s', case['conflict_ego_s'] - (8. if case['family'] == 'GHO' else 20.))
    clearance = (e['ey'] + 1.) if case['family'] == 'GHO' else 6.
    occupied = row['target_s'] < case['conflict_target_s'] + t['ex'] + clearance
    return speed, row['ego_s'] >= hold and occupied, 'GT_WAIT_CLEAR'


def review(case, rows, road, terminal, events, errors, terminal_snapshot=None):
    active = [r for r in rows if not r['staging']]
    overlap = [r['frame'] for r in active if r['sampled_obb_overlap']]
    road_bad = [r['frame'] for r in road if not r['all_sampled_points_driving']]
    gaps = [b['frame'] for a, b in zip(rows, rows[1:])
            if b['frame'] != a['frame'] + 1 or abs(b['t'] - a['t'] - .05) > .001]
    max_s = max([r['ego_s'] for r in active] or [0.])
    target_s = max([r['target_s'] for r in active] or [0.])
    trigger = next((r for r in active if r.get('active')), None)
    moving = any(r['target']['speed'] > .15 for r in active)
    post_gate = max_s >= case['post_turn_gate_ego_s']
    complete = any(r['target_path_completed'] for r in active)
    frame_set = {r['frame'] for r in rows}
    if terminal_snapshot and set(terminal_snapshot.get('snapshot', {})) >= {'ego','target'}:
        frame_set.add(terminal_snapshot['frame'])
    unmatched = [e['frame'] for e in events if e['frame'] not in frame_set]
    ego_id = rows[0]['ego'].get('id') if rows else None
    target_id = rows[0]['target'].get('id') if rows else None
    pair_events = [e for e in events if (e.get('role') == 'ego' and e.get('other_id') == target_id)
                   or (e.get('role') == 'target' and e.get('other_id') == ego_id)]
    invalid = bool(errors or gaps or terminal.startswith('INVALID_') or terminal == 'EXECUTION_FAILURE')
    # A collision before completion remains a contact observation, not a deleted run.
    motion_ok = bool(trigger and moving)
    road_complete = bool(active) and {r['frame'] for r in road} == {r['frame'] for r in active} and len(road)==len(active)
    completed_rows = [r for r in active if r['target_path_completed'] and r['ego_s'] >= case['post_turn_gate_ego_s']]
    tail_evidence = len(completed_rows)>1 and completed_rows[-1]['t']-completed_rows[0]['t'] >= 10.-1e-6
    successful_reference = (not invalid and not events and not overlap and not road_bad
                            and road_complete and tail_evidence and post_gate and complete and terminal == 'PATHS_COMPLETED_WITH_TAIL')
    return dict(candidate_id=case['candidate_id'],family=case['family'],terminal=terminal,
                frames=len(rows),frame_gaps=gaps,errors=errors,invalid_execution=invalid,
                collision_callbacks=events,pair_collision_callbacks=pair_events,unmatched_collision_frames=unmatched,
                sampled_obb_overlap_frames=overlap,road_anomaly_frames=road_bad,
                road_records_complete=road_complete,post_completion_tail_observed=tail_evidence,
                target_motion_observed=motion_ok,target_path_completed=complete,
                target_max_s=target_s,ego_max_s=max_s,post_gate_reached=post_gate,
                release_elapsed=None if trigger is None else trigger['elapsed'],
                clean_completed_reference=successful_reference,
                legal_approval=False,information_constrained_feasibility='NOT_MEASURED',
                risk_level=None,G0_G1='NOT_APPROVED',formal_runs=0)


def classify(coast, reference):
    if any(r['invalid_execution'] for r in [coast, reference]):
        return 'EXECUTION_OR_INITIALIZATION_REVIEW'
    if not reference['clean_completed_reference']:
        return 'REFERENCE_OR_GEOMETRY_REVIEW'
    if not coast['target_motion_observed']:
        return 'TARGET_EXPOSURE_REVIEW'
    if coast['collision_callbacks'] and not coast['pair_collision_callbacks']:
        return 'NON_TARGET_CONTACT_REVIEW'
    if coast['pair_collision_callbacks'] and coast['unmatched_collision_frames']:
        return 'COLLISION_FRAME_ALIGNMENT_REVIEW'
    if coast['pair_collision_callbacks']:
        return 'CALLBACK_CONTACT_WITH_PRIVILEGED_REFERENCE'
    if coast['sampled_obb_overlap_frames']:
        return 'OBB_CONTACT_REVIEW_WITH_PRIVILEGED_REFERENCE'
    if coast['clean_completed_reference']:
        return 'NONCONTACT_WITH_PRIVILEGED_REFERENCE'
    return 'INCOMPLETE_COAST_REVIEW'


def eligible_for_repeats(label):
    return label in ['CALLBACK_CONTACT_WITH_PRIVILEGED_REFERENCE', 'NONCONTACT_WITH_PRIVILEGED_REFERENCE']


def jobs(manifest):
    # Round-robin families: a failure does not postpone every other family.
    order = sorted(manifest, key=lambda x: (int(x['candidate_id'][-2:]), FAMILIES.index(x['family'])))
    return [(x, mode) for x in order for mode in ['coast', 'reference']]
