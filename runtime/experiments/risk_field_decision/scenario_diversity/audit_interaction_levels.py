"""Recompute V4 release and standstill eligibility from recorded inputs.

Independent transition/urgent/clearance checks; shared, hash-bound geometric
observer replay. This verifies decision evidence, not perception correctness.
"""
import hashlib
import importlib.util
import json
import math
from pathlib import Path

VERSION='L2_INTERACTION_EPISODE_V4'
SOURCES=Path(__file__).resolve().parent.parent/'candidates/interaction_levels'
DEPENDENCIES=('level_persistence.py','interaction_episode.py','safe_wait.py','level_evidence.py')


def expected_dependencies(identity):
    """Allow only explicitly reviewed source variants, never self-declared hashes."""
    original={n:hashlib.sha256((SOURCES/n).read_bytes()).hexdigest() for n in DEPENDENCIES}
    alternate=SOURCES.parent/'continuous_dispatch/level_persistence.py'
    if alternate.is_file():
        revised=dict(original)
        revised['level_persistence.py']=hashlib.sha256(alternate.read_bytes()).hexdigest()
        if all(identity.get('policy_hashes',{}).get(n)==h for n,h in revised.items()):
            return revised
    return original


def load_observer():
    spec=importlib.util.spec_from_file_location('_audited_interaction_episode',str(SOURCES/'interaction_episode.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.InteractionEpisode


def finite(value):
    return isinstance(value,(int,float)) and math.isfinite(value)


def imminent(evidence):
    """Recompute existing native front/VRU rules plus conservative rear TTC."""
    try:
        p=evidence['parameters'];baseline=evidence['baseline'];selected=evidence['selected']
        if any(not finite(v) for v in p.values()):return True
        vrus=baseline['actors'] or baseline['vru_fallback']
        for a in vrus:
            if a['actor_type'] not in ('pedestrian','bicycle'):continue
            if a['region'].startswith('rear') or a['current_forward']<-.3:continue
            if abs(a['current_right'])>p['vru_immediate_lateral']:continue
            collision=finite(a['collision_ttc']) and a['collision_ttc']<=p['vru_collision_ttc_threshold']
            legacy=(not any(finite(a[k]) for k in ('warning_ttc','admissible_ttc','collision_ttc'))
                and finite(a['min_ttc']) and a['min_ttc']<=p['vru_immediate_ttc']
                and a['min_clearance']<=p['vru_immediate_clearance'])
            if collision or legacy or a['current_clearance']<=p['vru_emergency_current_clearance']:return True
        for a in baseline['actors']:
            if not a['hard_relevant'] or a['region'].startswith('rear'):continue
            if a['hard_violation'] and finite(a['collision_ttc']) and a['collision_ttc']<=p['general_immediate_ttc']:return True
            if (a['current_forward']>=-.3 and abs(a['current_right'])<=p['general_immediate_lateral']
                    and a['current_clearance']<p['general_current_clearance'] and finite(a['collision_ttc'])):return True
        for a in baseline['actors']+selected['actors']:
            if a['hard_relevant'] and (math.isnan(a['collision_ttc']) or
                    finite(a['collision_ttc']) and a['collision_ttc']<=p['general_immediate_ttc']):return True
        return False
    except (KeyError,TypeError,AttributeError,ValueError):return True


def eligible_wait(evidence,frame,step,fresh):
    try:
        speed=evidence['episode_input']['speed'];selected=evidence['selected']
        if not finite(speed) or abs(speed)>.1 or not fresh or selected['command_speed']!=0. or imminent(evidence):return False
        if not frame.get('field_built') or frame.get('error') or frame.get('native_emergency_veto'):return False
        cert=frame.get('emergency_candidate') or {};control=cert.get('backup_control')
        if not control or control!=selected['backup_control']:return False
        if control.get('throttle')!=0. or control.get('brake')!=1. or not finite(control.get('steer')) or abs(control['steer'])>1.:return False
        if cert.get('execution_prefix',{}).get('own_state',{}).get('step')!=step:return False
        gates=('contact','road','nominal_road','driving_surface','execution_prefix','route_corridor')
        bounds=cert.get('execution_bounds_road',[])
        return (all(cert.get(k,{}).get('ok') is True for k in gates) and len(bounds)==2
            and all(b.get('ok') is True for b in bounds)
            and selected['metrics']['collision_free'] is True and selected['metrics']['hard_safe'] is True)
    except (KeyError,TypeError,ValueError):return False


def normal_clear(evidence,raw,fresh,needs_handoff,handoff):
    try:
        b=evidence['baseline']['metrics'];s=evidence['selected']['metrics'];p=evidence['parameters']
        return bool(raw==0 and fresh and (not needs_handoff or handoff) and b['preferred_safe']
            and b['hard_min_clearance']>=p['l0_min_clearance'] and b['hard_warning_ttc']>=p['l0_min_ttc']
            and b['hard_max_risk']<=p['l0_max_risk'] and s['admissible_safe'] and s['collision_free']
            and not evidence['lane_change_active'] and not evidence['post_bypass_active'])
    except (KeyError,TypeError,ValueError):return False


def digest(frame):
    subset={k:frame.get(k) for k in ('field_built','tracks','reference','emergency_candidate',
        'error','native_emergency_veto','handoff','gate')}
    return hashlib.sha256(json.dumps(subset,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def field_matches(frame,expected):
    if digest(frame)==expected:return True
    # The unchanged online writer materializes an explicit inactive record
    # from an empty session.frame after commit. Recognize only that exact
    # no-field schema, not differences in any built field/certificate.
    empty_export=dict(field_built=False,tracks=[],reference=None,emergency_candidate=None,
        error=None,native_emergency_veto=None,handoff=None,gate='inactive')
    return expected==digest({}) and digest(frame)==digest(empty_export)


class Checker:
    def __init__(self,route):
        self.episode=load_observer()(route)
        self.armed=False;self.clear_since=None;self.wait_since=None;self.previous=None
        self.holding=False;self.count=0;self.waits=0;self.releases=0;self.errors=[]

    def check(self,row,frame,control,hud):
        self.count+=1;step=row['step'];now=row['now'];raw=row['raw_level'];e=row['evidence']
        errors=[]
        def require(ok,reason):
            if not ok:errors.append(reason)
        gap=self.previous is not None and not 0<=now-self.previous<=.250001
        if gap:self.clear_since=None;self.wait_since=None
        self.previous=now
        fresh=bool(e['dual_fresh'] and e['session_batch']==[step,2])
        require(finite(now) and raw in (0,1,2,3),'invalid_level_or_time')
        require(field_matches(frame,e['field_sha256']),'different_field_inputs')
        require(fresh==row['dual_observation_current'],'freshness_mismatch')
        if self.holding and not gap and fresh and not (raw==3 and imminent(e)):
            require(frame.get('field_built') is True,'held_level_without_next_field_build')
        own=frame.get('prefix_roi_seed',{}).get('own_state',{}).get('actor_transform')
        if own and e.get('episode_input'):
            require(all(abs(own[k]-e['episode_input']['pose'][k])<1e-6 for k in ('x','y','z','yaw')),'different_own_pose')
        f=frame.get('handoff') or {}
        handoff=bool(frame.get('gate')=='handoff' and frame.get('field_built') and f.get('step')==step
            and f.get('alignment',{}).get('ok') and f.get('candidate') is not None)
        normal=normal_clear(e,raw,fresh,self.armed or self.holding or frame.get('gate')=='handoff',handoff)
        require(normal==row['normal_safe'] and handoff==row['field_handoff_checked'],'clearance_evidence_mismatch')
        try:
            inp=e['episode_input']
            proof=self.episode.observe(raw,frame,inp['pose'],inp['extent'],fresh,inp['speed'],inp['stopping_distance'],normal)
            require(proof==row['interaction_episode'],'episode_replay_mismatch')
        except (KeyError,TypeError,ValueError,AttributeError):
            if raw>=2:self.episode.active=True
            proof=dict(resolved=False)
            require(row['interaction_episode'].get('resolved') is False,'missing_episode_can_not_release')
        eligible=bool(raw>=2 and eligible_wait(e,frame,step,fresh))
        if not eligible:self.wait_since=None
        elif self.wait_since is None:self.wait_since=now
        waiting=bool(raw==3 and eligible and now-self.wait_since>=.6-1e-7)
        require(eligible==row['certified_wait_eligible'] and waiting==row['safe_stopped_hold'],'unsafe_wait_downgrade')
        effective_raw=2 if waiting else raw
        if effective_raw>=2:self.armed=True
        if self.armed and effective_raw==0 and normal and proof['resolved']:
            if self.clear_since is None:self.clear_since=now
        else:self.clear_since=None
        elapsed=0. if self.clear_since is None else now-self.clear_since
        released=bool(self.armed and elapsed>=3.-1e-7)
        if released:
            expected=0;transition='continuous_clear_release';self.armed=False;self.clear_since=None;self.episode.reset();self.releases+=1
        elif self.armed and effective_raw<2:
            expected=2;transition='l2_clearance_observation' if proof['resolved'] else 'l2_interaction_pending'
        else:expected=effective_raw;transition='emergency_preserved' if expected==3 else 'native_level'
        if waiting:transition='certified_safe_wait_replan';self.waits+=1
        self.holding=transition in ('l2_clearance_observation','l2_interaction_pending','certified_safe_wait_replan')
        require(row['level']==expected and row['transition']==transition and abs(row['clear_seconds']-elapsed)<1e-6,'level_transition_mismatch')
        require(row['continuous_field_search_armed']==self.holding,'continuous_search_not_armed')
        require(row['field_handoff_held']==bool(handoff and self.holding),'handoff_hold_mismatch')
        if row['field_handoff_held']:require(bool(hud[3]),'handoff_not_visible')
        require(hud[1]==expected and hud[2]==row and control['decision']['level']==expected,'hud_control_mismatch')
        if waiting:
            actual=control['returned_control'];backup=e['selected']['backup_control']
            require(all(abs(actual[k]-backup[k])<1e-6 for k in ('steer','throttle','brake')),'changed_certified_wait_command')
            require(control['decision']['control_mode']==e['execution_mode'],'changed_wait_execution_mode')
        self.errors.extend(dict(step=step,reason=reason) for reason in errors)


def audit(trial,raw,samples,hud,options,out):
    identity=json.loads((trial/'candidate_identity.json').read_text())
    expected=expected_dependencies(identity)
    verified=all((trial/n).exists() and hashlib.sha256((trial/n).read_bytes()).hexdigest()==value
        ==identity.get('staged_sha256',{}).get(n)==identity.get('policy_hashes',{}).get(n) for n,value in expected.items())
    verified=verified and expected['level_persistence.py']==options.get('level_policy_sha256')
    by_step={r['step']:r for r in raw}
    controls={r['step']:r for r in (json.loads(line) for line in (trial/'M2_C0_speed_audit.jsonl').open())}
    checker=Checker(json.loads((trial/'navigation_route.json').read_text())['route'])
    checked=set()
    with (trial/'field_frames.jsonl').open() as stream:
        for line in stream:
            frame=json.loads(line);step=frame['step']
            if step not in by_step:continue
            if step in checked:checker.errors.append(dict(step=step,reason='duplicate_field_step'));continue
            checker.check(by_step[step],frame,controls[step],hud[step]);checked.add(step)
    complete=len(raw)==len(by_step)==len(samples)==len(checked) and set(by_step)=={s['step'] for s in samples}
    out.update(trace_versions=[VERSION],v2_policy_hash_verified=verified,
        v2_compliance='verified' if verified and complete and not checker.errors and not out['hud_control_mismatches'] else 'failed',
        candidate_decisions_checked=checker.count,missing_trace=len(samples)-len(checked),
        native_release_hud_or_emergency_violations=len(checker.errors),errors=checker.errors[:30],
        certified_safe_wait_decisions=checker.waits,observed_encounter_releases=checker.releases,
        v4_scope='Hash-bound perception episode replay, independent urgent/clearance/wait state-machine recomputation and actual returned brake controls; not a proof of sensor correctness or whole-stack truth isolation.')
    return out
