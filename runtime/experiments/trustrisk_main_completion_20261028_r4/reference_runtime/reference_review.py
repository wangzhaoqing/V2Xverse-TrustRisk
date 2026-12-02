"""Post-run checks. Never used for selecting a reference action online."""
import math
from collections import Counter
from pathlib import Path
from opportunity_audit import rows, audit
from qualification import read, write
from witness_driver import Driver


def equal(a,b,tolerance=1e-7):
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(equal(v,b[k],tolerance) for k,v in a.items())
    if isinstance(a,list):return isinstance(b,list) and len(a)==len(b) and all(equal(x,y,tolerance) for x,y in zip(a,b))
    if isinstance(a,(int,float)) and not isinstance(a,bool):return isinstance(b,(int,float)) and math.isfinite(a) and math.isfinite(b) and abs(a-b)<=tolerance
    return a==b


def prefix_comparison(current,previous,release_frame):
    # elapsed is relative to post-settling start, not arbitrary world time.
    old={round(r['elapsed']*20):r for r in previous}
    prefix=[r for r in current if r['elapsed']>0 and (release_frame is None or r['frame']<=release_frame)]
    missing=[];distance=[];target_controls=[];yaw=[]
    for r in prefix:
        q=old.get(round(r['elapsed']*20))
        if q is None:missing.append(r['frame']);continue
        for role in ['ego','target']:
            x,y=r[role],q[role]
            distance.append(math.hypot(x['x']-y['x'],x['y']-y['y']))
            yaw.append(abs((x['yaw']-y['yaw']+180)%360-180))
        target_controls.append(equal(r['target_control'],q['target_control'],1e-4))
    maximum=max(distance,default=None)
    return dict(samples=len(prefix),missing_frames=missing,max_position_difference_m=maximum,
        max_yaw_difference_degrees=max(yaw,default=None),target_command_equal_samples=sum(target_controls),
        compatible_position_prefix=bool(prefix) and not missing and maximum<=.25,
        scope='Pre-first-reference-action sampled position comparison; not complete input/control equivalence')


def evaluate(case,scene,perception,timing,controls,surface,road,end,outcome,driver_settings=None):
    errors=[];observations={o['context']['frame']:o for o in perception}
    commands={c['frame']:c for c in controls}
    if len(commands)!=len(controls):errors.append('Duplicate control frame')
    derived=audit(scene,perception,timing)
    errors.extend(derived['errors']);driver=Driver(case,driver_settings);released=None;interventions=[]
    for row in scene:
        record=commands.get(row['frame'])
        if record is None:
            if row is scene[-1] and (end.get('terminal') or {}).get('frame')==row['frame']:
                continue  # Terminal snapshot was observed, then no action issued.
            errors.append('Missing frame control');continue
        expected,info=driver.command(row,observations.get(row['frame']))
        actual=record['returned_controls'][0]
        if any(abs(actual.get(k,0)-v)>1e-6 for k,v in expected.items()):errors.append('Applied reference command differs from replay')
        if not equal(record.get('gate'),info['gate']):errors.append('Live gate differs from offline replay')
        if record.get('target_input_used')!=info['reference_target_input_used']:errors.append('Target-control authority mismatch')
        if record.get('reference_rule')!=info['reference_rule']:errors.append('Reference rule mismatch')
        if info['reference_target_input_used']:
            if released is None:released=row
            interventions.append(row['frame'])
    opened=driver.gate.opened;confirmed=derived['first_two_observation_confirmation']
    if (opened is None)!=(confirmed is None) or (opened and opened['frame']!=confirmed['frame']):errors.append('Independent confirmation-frame mismatch')
    active=[r for r in scene if not r['staging']]
    if not active:errors.append('No active scene rows')
    gaps=[b['frame'] for a,b in zip(scene,scene[1:]) if b['frame']!=a['frame']+1 or abs(b['t']-a['t']-.05)>.001]
    if gaps:errors.append('Frame or clock gap')
    active_frames={r['frame'] for r in active};roads={r['frame']:r for r in road}
    if not active_frames<=set(roads):errors.append('Missing ego road samples')
    surface_index={r['frame']:r for r in surface}
    expected_surface={r['frame'] for i,r in enumerate(scene,1) if r['frame'] in commands and (i%4==0 or (opened and r['frame']==opened['frame']))}
    if set(surface_index)!=expected_surface or len(surface_index)!=len(surface):errors.append('Surface coverage mismatch')
    callback=end.get('collision_events',[]);overlap=[r['frame'] for r in active if r['sampled_obb_overlap']]
    road_bad=[r['frame'] for r in road if r['frame'] in active_frames and not r['all_sampled_points_driving']]
    body_summary={}
    for role in ['ego','target']:
        rr=[r for r in surface if not r['staging']]
        counts=Counter((q.get('lane') or {}).get('type','NONE') for r in rr for q in r['roles'][role]['ground_samples'])
        body_summary[role]=dict(sample_frames=len(rr),outside_driving_frames=[r['frame'] for r in rr if not r['roles'][role]['all_samples_driving']],lane_type_counts=dict(counts))
    # Actual target passage station, then retained driving tail. CUT is following
    # after merge, not an empty-corridor recovery claim. All are geometry-only.
    clearance=(active[0]['ego']['ey']+1.) if active and case['family']=='GHO' else 6.
    def passed(r):
        return r['target_s'] >= case['conflict_target_s'] + (0. if case['family']=='CUT' else r['target']['ex']+clearance)
    clear=[r for r in active if passed(r)]
    clear_contiguous=bool(clear) and all(passed(r) for r in active if r['t']>=clear[0]['t'])
    tail_time=clear[-1]['t']-clear[0]['t'] if clear else 0.
    tail_distance=clear[-1]['ego_s']-clear[0]['ego_s'] if clear else 0.
    tail_ok=clear_contiguous and (tail_time>=10.-1e-6 or tail_distance>=20.-1e-6)
    completed=bool(clear) and any(r['ego_s']>=case['post_turn_gate_ego_s'] for r in active) and outcome in ['ROUTE_COMPLETED','PATHS_COMPLETED_WITH_TAIL']
    clean=not callback and not overlap and not road_bad and not body_summary['ego']['outside_driving_frames']
    if errors:status='EVIDENCE_INCOMPLETE'
    elif not opened:status='NO_CONFIRMED_INFORMATION_BEFORE_TERMINAL'
    elif callback:status='CONTACT_WITH_DECLARED_REFERENCE'
    elif not clean:status='OVERLAP_OR_EGO_SURFACE_REVIEW'
    elif not completed:status='REFERENCE_NOT_COMPLETED'
    elif not tail_ok:status='RECOVERY_TAIL_INCOMPLETE'
    else:status='CLEAN_COMPLETION_WITH_LIVE_INFORMATION_GATE'
    return dict(status=status,errors=sorted(set(errors)),gate_opened=opened,
        first_reference_action=None if released is None else dict(frame=released['frame'],elapsed=released['elapsed']),
        reference_action_frames=len(interventions),collision_events=callback,overlap_frames=overlap,
        ego_road_anomaly_frames=road_bad,body_surface=body_summary,target_path_completed=any(r['target_path_completed'] for r in active),
        post_gate_reached=any(r['ego_s']>=case['post_turn_gate_ego_s'] for r in active),
        completed_with_declared_tail=completed and tail_ok,post_target_passage_tail_s=tail_time,post_target_passage_tail_m=tail_distance,
        target_passage_scope='CUT_POST_MERGE_FOLLOWING' if case['family']=='CUT' else 'MONOTONIC_TARGET_STATION_CLEARANCE_NOT_LEGAL_CERTIFICATE',
        physical_reference_succeeded=status=='CLEAN_COMPLETION_WITH_LIVE_INFORMATION_GATE',
        information_authority='Live real model output with privileged GT identity association; GT geometry control after confirmation',
        legal_approval=False,risk_level=None,formal_qualified=False,G0_G1='NOT_APPROVED',
        limitation='Failure applies to this fixed reference action set, not all physically feasible actions. Success is privileged-reference feasibility, not deployed-method safety.')


def review_folder(folder,label,case,outcome):
    folder=Path(folder)
    def rr(s):return rows(folder/(label+'_'+s+'.jsonl'))
    result=evaluate(case,rr('scene'),rr('perception'),rr('timing'),rr('applied_control'),rr('reference_surface'),rr('road_occupancy'),read(folder/(label+'_scene_end.json')),outcome)
    write(folder/'information_reference.json',result)
    return result
