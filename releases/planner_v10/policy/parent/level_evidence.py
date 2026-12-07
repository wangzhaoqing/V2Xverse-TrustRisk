"""Serializable current perception/decision inputs, not scenario truth."""
import hashlib
import json

ACTOR_FIELDS=('actor_id','actor_type','region','hard_relevant','hard_violation',
    'collision_ttc','warning_ttc','admissible_ttc','min_ttc','min_clearance',
    'current_forward','current_right','current_clearance')
PARAMETERS=('general_immediate_ttc','general_immediate_lateral','general_current_clearance',
    'vru_immediate_lateral','vru_collision_ttc_threshold','vru_immediate_ttc',
    'vru_immediate_clearance','vru_emergency_current_clearance','l0_min_clearance','l0_min_ttc','l0_max_risk')
METRICS=('preferred_safe','hard_min_clearance','hard_warning_ttc','hard_max_risk',
    'admissible_safe','collision_free','hard_safe')


def scalar(value):
    return value.item() if hasattr(value,'item') else value


def values(obj,fields):
    return {name:scalar(getattr(obj,name,None)) for name in fields}


def candidate(value):
    metrics=value.metrics
    actors=list(getattr(metrics,'actor_risks',[]))
    return dict(metrics=values(metrics,METRICS),actors=[values(a,ACTOR_FIELDS) for a in actors],
        vru_fallback=[values(getattr(metrics,n,None),ACTOR_FIELDS) for n in ('critical_actor','closest_front_actor')],
        command_speed=float(getattr(value,'command_speed',0.)),
        backup_control=getattr(value,'backup_control',None))


def field_digest(frame):
    subset={k:frame.get(k) for k in ('field_built','tracks','reference','emergency_candidate',
        'error','native_emergency_veto','handoff','gate')}
    return hashlib.sha256(json.dumps(subset,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def snapshot(manager,baseline,selected,frame,session,episode_input,mode):
    return dict(parameters=values(manager,PARAMETERS),baseline=candidate(baseline),selected=candidate(selected),
        lane_change_active=bool(manager._lane_change_execution_active()),post_bypass_active=bool(manager._post_bypass_active),
        session_batch=list(session.batch) if session.batch is not None else None,dual_fresh=bool(session.streams.dual_fresh),
        episode_input=episode_input,field_sha256=field_digest(frame),execution_mode=mode)
