"""One physical evidence reviewer shared by live execution and offline reuse."""
from pathlib import Path
import json
from epoch_events import partition
from physics_policy import replay
from initial_state_review import audit as initial_audit
from approach_review import audit as approach_audit
from map_support import target as target_surface


def evaluate(case,rows,road,surfaces,all_events,terminal,snapshot,errors,restore,mode,receipt,clock=None,applied=None):
    errors=list(errors);active=[r for r in rows if not r['staging']];by={r['frame']:r for r in road}
    bad=[r['frame'] for r in active if r['frame'] not in by or not by[r['frame']]['all_sampled_points_driving']]
    known={r['frame'] for r in rows};cutoff=snapshot.get('frame') if snapshot else (rows[-1]['frame'] if rows else None)
    if snapshot and set(snapshot.get('snapshot',{}))>={'ego','target'}:known.add(snapshot['frame'])
    events,after,unmatched=partition(all_events,cutoff,known)
    ego=rows[0]['ego']['id'] if rows else None;target=rows[0]['target']['id'] if rows else None
    pair=[e for e in events if e['role']=='ego' and e['other_id']==target or e['role']=='target' and e['other_id']==ego]
    contact=min([e['frame'] for e in pair] or [float('inf')])
    gaps=[b['frame'] for a,b in zip(rows,rows[1:]) if b['frame']!=a['frame']+1 or abs(b['t']-a['t']-.05)>.001]
    if unmatched or gaps:errors.append('Callback/frame/time evidence incomplete')
    target_bad=[];certificates=[]
    for r in surfaces:
        if r['staging'] or r['frame']>=contact:continue
        audit=target_surface(case,r['roles']['target'])
        if not audit['accepted']:target_bad.append(r['frame'])
        if audit['certificates']:certificates.append(dict(frame=r['frame'],**audit))
    if target_bad:errors.append('Target leaves declared mapped surface')
    # The original 5Hz surface coverage remains a required evidence input.
    expected={r['frame'] for i,r in enumerate(rows,1) if i%4==0}
    if expected!={r['frame'] for r in surfaces} or len(surfaces)!=len(expected):errors.append('Physical surface coverage mismatch')
    replay_errors=replay(case,rows,mode)
    if replay_errors:errors.append('Independent physical control replay mismatch')
    initialization=initial_audit(case,rows,receipt);approach=approach_audit(case,rows)
    valid=bool(initialization['verified'] and approach['verified'] and not errors and not restore and active and not terminal.startswith('INVALID_') and terminal not in ['TIME_LIMIT','EXECUTION_FAILURE'])
    overlap=[r['frame'] for r in active if r['sampled_obb_overlap']]
    clean=valid and terminal=='EVENT_AND_TAIL_COMPLETE' and not events and not overlap and not bad
    nonpair=[e for e in events if e not in pair and e['frame']<=contact]
    collided=valid and bool(pair) and not[f for f in bad if f<contact] and not nonpair and (mode=='coast' or applied is not None or clock is not None)
    return dict(version='INDEPENDENT_INITIAL_ENCOUNTER_PHYSICS_V2',candidate_id=case['candidate_id'],family=case['family'],mode=mode,
        execution_complete=valid,prefix_verified=not errors,errors=errors,restoration_errors=list(restore),frames=len(rows),terminal=terminal,
        intervention_clock=clock,first_delayed_reference_action=applied,extra_response_delay_s=.4 if mode=='delayed' else 0.,
        all_collision_callbacks=all_events,collision_callbacks=events,post_terminal_cleanup_callbacks=after,target_contact_callbacks=pair,
        unmatched_collision_frames=unmatched,frame_or_time_gaps=gaps,outside_driving_frames=bad,sampled_overlap_frames=overlap,
        target_surface_bad_frames=target_bad,target_surface_certificates=certificates,control_replay_errors=replay_errors,
        initial_state_audit=initialization,moving_approach_audit=approach,initial_velocity_observed=initialization['verified'],
        risk_outcome='CLEAN_DELAYED_REFERENCE' if clean else 'TARGET_CONTACT_WITH_DELAYED_REFERENCE' if collided else 'UNRESOLVED_DELAYED_REFERENCE',
        source_timing_scope='Current-GT physical prefilter; not deployment input feasibility',model_runs=0,formal_qualified=False)


def saved(folder,case):
    folder=Path(folder)
    def read(name):return json.loads((folder/name).read_text(encoding='utf8'))
    def rows(name):return [json.loads(x) for x in (folder/name).read_text(encoding='utf8').splitlines()]
    original=read('report.json');end=read('PHY_scene_end.json');snapshot=end.get('terminal') or {}
    errors=[e for e in original['errors'] if e!='Target leaves declared mapped surface']
    return evaluate(case,rows('frames.jsonl'),rows('PHY_road_occupancy.jsonl'),rows('PHY_reference_surface.jsonl'),
        end.get('collision_events',[]),original['terminal'],snapshot,errors,original['restoration_errors'],original['mode'],
        read('PHY_initial_velocity_setup.json'),original.get('intervention_clock'),original.get('first_delayed_reference_action'))
