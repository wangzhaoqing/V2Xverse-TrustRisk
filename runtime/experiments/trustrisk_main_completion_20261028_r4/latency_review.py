"""Independent current-input/control replay; keep post-terminal observations."""
import sys
from pathlib import Path
from suite_io import read
from risk_rules import rows
from epoch_events import partition
HERE=Path(__file__).resolve().parent

def assess(stage,case,code=0,require_delay=True):
    stage=Path(stage);s=read(stage/'smoke_summary.json');v=(s.get('results') or [{}])[0]
    sys.path.insert(0,str(HERE/'reference_runtime'))
    from reference_review import evaluate,equal
    from initial_state_review import audit as initial_state_audit
    from approach_review import audit as approach_audit
    from map_support import target as target_support
    label='B_PHY_C0';rr=lambda name:rows(stage/(label+'_'+name+'.jsonl'))
    scene=rr('scene');controls=rr('applied_control');end=read(stage/(label+'_scene_end.json'))
    replay=evaluate(case,scene,rr('perception'),rr('timing'),controls,rr('reference_surface'),rr('road_occupancy'),end,v.get('outcome'),read(stage/'REFERENCE_MODE.json'))
    sys.path.pop(0)
    replay_ok=not replay['errors'] and equal(replay,v.get('information_reference',{}),1e-7)
    terminal=end.get('terminal') or {};cutoff=terminal.get('frame');known={r['frame'] for r in scene}
    if cutoff is not None:known.add(cutoff)
    primary,after,unmatched=partition(end.get('collision_events',[]),cutoff,known)
    ego=scene[0]['ego']['id'] if scene else None;target=scene[0]['target']['id'] if scene else None
    pair=[e for e in primary if (e['role']=='ego' and e['other_id']==target) or (e['role']=='target' and e['other_id']==ego)]
    contact=min([e['frame'] for e in pair] or [float('inf')]);road_bad=[r['frame'] for r in rr('road_occupancy') if not r['all_sampled_points_driving']]
    clocks=[r['hazard_clock'] for r in controls if r.get('hazard_clock')];clock=clocks[0] if clocks else None
    released=[r for r in controls if r.get('latency_phase')=='AFTER_DELAY']
    delay_ok=bool(clock and all(c==clock for c in clocks) and ((released and released[0]['gate']['elapsed']-clock['elapsed']>=.4-1e-6) or (pair and any(r.get('latency_phase')=='DELAY' for r in controls))))
    if not require_delay:delay_ok=True
    initial=[r for r in scene if not r['staging']];spec=case.get('initial_velocity_setup')
    receipt=stage/(label+'_initial_velocity_setup.json')
    initialization=initial_state_audit(case,scene,read(receipt) if receipt.exists() else {})
    moving_approach=approach_audit(case,scene)
    initial_ok=initialization['verified'] and moving_approach['verified']
    surface_bad=[];surface_certificates=[]
    if spec:
        for r in rr('reference_surface'):
            if r['staging'] or r['frame']>=contact:continue
            support=target_support(case,r['roles']['target'])
            if not support['accepted']:surface_bad.append(r['frame'])
            if support['certificates']:surface_certificates.append(dict(frame=r['frame'],**support))
    valid=bool(code==0 and v.get('evidence_complete') and replay_ok and delay_ok and initial_ok and not unmatched and not surface_bad)
    clean=valid and replay.get('physical_reference_succeeded')
    collided=valid and bool(pair) and not [f for f in road_bad if f<contact] and not[e for e in primary if e not in pair and e['frame']<=contact]
    return dict(version='ACTUAL_LIVE_RESPONSE_LATENCY_V4',candidate_id=case['candidate_id'],family=case['family'],execution_complete=valid,prefix_verified=valid,
        prefix_scope='Within-run replay of actual current perception/controls; not historical cross-run equivalence',reference_control_replay_verified=replay_ok,
        risk_outcome='CLEAN_DELAYED_REFERENCE' if clean else 'TARGET_CONTACT_WITH_DELAYED_REFERENCE' if collided else 'UNRESOLVED_DELAYED_REFERENCE',
        intervention_clock=clock,extra_response_delay_s=.4 if require_delay else 0.,reference_role='DELAYED' if require_delay else 'BASELINE',collision_callbacks=primary,all_collision_callbacks=end.get('collision_events',[]),post_terminal_cleanup_callbacks=after,
        unmatched_primary_collision_frames=unmatched,outside_driving_frames=road_bad,target_surface_bad_frames=surface_bad,target_surface_certificates=surface_certificates,initial_velocity_observed=initial_ok,initial_state_audit=initialization,moving_approach_audit=moving_approach,
        information_reference=replay,errors=[] if valid else list(replay['errors'])+['CURRENT_REFERENCE_EVIDENCE_INCOMPLETE'],model_runs=1,formal_qualified=False)
