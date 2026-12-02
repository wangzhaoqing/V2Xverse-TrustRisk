"""REC_CAND_V5 development ablation; no scenario/target truth input.
Append an independently evaluated public-route candidate. Never write controls.
"""
import importlib,json,math,os,types
from pathlib import Path
import numpy as np
from recovery_cause import clean

VERSION='REC_CAND_V5'
SPEED=.8
STALL_SECONDS=2.
CONFIRM=3
_quality={}

def input_status(step,available,record):
    ages=[s.get('aoi_s') for s in record.get('sensors',[])]
    fresh=bool(available and ages and all(isinstance(a,(int,float)) and math.isfinite(a) and 0<=a<=.45 for a in ages))
    _quality.clear();_quality.update(step=step,valid=fresh,transport_state=record.get('state'),aoi_s=ages)

class Gate:
    def __init__(self):
        self.since=None;self.last=None;self.confirmed=0;self.last_safe=None;self.seen_motion=False
        self.active_since=None;self.handoff_since=None;self.handoff=False
    def reset(self):
        self.since=None;self.confirmed=0;self.last_safe=None;self.active_since=None;self.handoff_since=None;self.handoff=False
    def eligible(self,now,speed,nominal,fresh):
        if speed>.5:self.seen_motion=True
        if self.last is not None and (now<self.last or now-self.last>.31):self.reset()
        self.last=now
        if not self.seen_motion or not fresh or speed>1.2:
            self.reset();return False
        if self.active_since is not None:
            if now-self.active_since>10.:self.reset();return False
            return True
        if nominal>=.2:self.reset();return False
        if self.since is None:
            if speed>.15:return False
            self.since=now
        return now-self.since>=STALL_SECONDS-1e-8
    def accept(self,now,safe):
        if not safe:
            self.confirmed=0;self.last_safe=None;self.active_since=None;self.handoff_since=None;self.handoff=False;return False
        if self.last_safe!=now:self.confirmed+=1;self.last_safe=now
        return self.confirmed>=CONFIRM
    def assess_handoff(self,now,preferred,nominal,speed):
        stable=self.active_since is not None and preferred and nominal>=.5 and speed>=.5
        if not stable:self.handoff_since=None;self.handoff=False;return False
        if self.handoff_since is None:self.handoff_since=now
        self.handoff=now-self.handoff_since>=.6-1e-8
        return self.handoff
    def selected(self,now,recovery):
        if recovery:
            if self.active_since is None:self.active_since=now
        elif self.active_since is not None:self.reset()

def write(record):
    path=Path(os.environ['TRUSTRISK_RSU_TRACE']);path=path.with_name(path.stem.replace('_timing','')+'_recovery_candidate.jsonl')
    with path.open('a') as f:f.write(json.dumps(clean(record),allow_nan=False)+'\n')

def attach(manager,agent):
    gate=Gate();old_eval=manager._evaluate_all;old_make=manager._make_result;old_choose=manager._choose_safe_candidate
    module=importlib.import_module(type(manager).__module__)
    def evaluate(self,candidates,predictions,ego_actor=None):
        result=old_eval(candidates,predictions,ego_actor=ego_actor)
        if getattr(self,'_rec_eval_step',None)!=agent.step:
            self._rec_candidate=None;self._rec_main_candidates=[];self._rec_eval_step=agent.step
        if not candidates or not all(c.path.name=='keep' for c in candidates):
            return result
        self._rec_candidate=None;self._rec_main_candidates=candidates
        base=self._baseline(candidates);now=float(self._current_timestamp)
        fresh=bool(_quality.get('step')==agent.step and _quality.get('valid') and len(predictions)>0)
        remaining=getattr(agent,'_tr_recovery_route_remaining_m',None)
        route_ok=remaining is not None and math.isfinite(float(remaining)) and remaining>=12.
        allowed=gate.eligible(now,float(self._current_ego_speed),float(base.command_speed),fresh and route_ok)
        record=dict(active_since=gate.active_since,handoff_since=gate.handoff_since,version=VERSION,step=agent.step,now=now,method=os.environ['TRUSTRISK_METHOD_LABEL'],enabled=True,input_fresh=fresh,input_status=dict(_quality),eligible=allowed,route_remaining_m=remaining,route_guard_ok=route_ok,baseline_speed=float(base.command_speed),ego_speed=float(self._current_ego_speed),generated=False,confirmed=gate.confirmed)
        if allowed and not self._lane_change_execution_active() and not self._post_bypass_active:
            provider=getattr(agent,'_tr_recovery_route_path',None)
            points=provider(agent.step) if callable(provider) else None
            if points is not None:
                points=np.asarray(points,dtype=float)
                if points.shape!=(10,2) or not np.isfinite(points).all():raise ValueError('Invalid public recovery route')
                path=module.PathCandidate('keep_recovery',points,reason='REC_CAND_V5_public_route')
                path.nominal_speed=SPEED
                candidate=self._combine_path_profile(path,module.MotionProfile('recovery_0p8','cruise',1.,comfort_cost=.5))
                self._evaluate_candidate(candidate,predictions,ego_actor)
                # Independently enforce BOTH execution envelopes, including the slow one.
                checks=[module.validate_road(self,xy,ego_actor) for xy in candidate.execution_bounds]
                safe=bool(candidate.metrics.admissible_safe and candidate.moving and candidate.road_check.get('ok') and len(checks)==2 and all(c.get('ok') for c in checks) and not getattr(candidate,'endpoint_overrun',False))
                raw_admissible=bool(candidate.metrics.admissible_safe);raw_preferred=bool(candidate.metrics.preferred_safe)
                ready=gate.accept(now,safe)
                record.update(raw_admissible_safe=raw_admissible,raw_preferred_safe=raw_preferred,raw_metrics=candidate.metrics.to_dict(),generated=True,safe_before_confirmation=safe,ready=ready,confirmed=gate.confirmed,candidate_speed=float(candidate.command_speed),road_check=candidate.road_check,envelope_road_checks=checks)
                if not ready:
                    candidate.metrics.admissible_safe=False;candidate.metrics.preferred_safe=False
                self._candidate_cost(candidate);candidates.append(candidate)
                if ready:self._rec_candidate=candidate
                gate.assess_handoff(now,bool(base.metrics.preferred_safe),float(base.command_speed),float(self._current_ego_speed))
        if not record['generated']:gate.accept(now,False)
        record['confirmed']=gate.confirmed;write(record)
        return result
    def choose(self,safe_candidates,baseline,ego_actor):
        selected,reason=old_choose(safe_candidates,baseline,ego_actor)
        c=getattr(self,'_rec_candidate',None)
        # Only repair a pool omission at the existing selector; never intercept
        # L3 preemption, persistent-blocker or side-VRU branches.
        current=bool(getattr(self,'_rec_eval_step',None)==agent.step and c is not None and any(c is x for x in getattr(self,'_rec_main_candidates',[])))
        omitted=current and not any(c is x for x in safe_candidates)
        allowed=bool(selected is None and omitted and c.moving and c.metrics.admissible_safe and c.road_check.get('ok') and not c.path.lane_change and _quality.get('step')==agent.step and _quality.get('valid'))
        # Treat sub-0.2 m/s selection as a stalled command only in the ordinary
        # non-blocker keep branch. Never replace a lane lock or emergency choice.
        stalled_choice=bool(current and selected is not None and selected is not c
            and reason=='non_blocker_keep_only' and not selected.path.lane_change
            and float(selected.command_speed)<.2 and float(self._current_ego_speed)<.15
            and c.moving and c.metrics.admissible_safe and c.road_check.get('ok')
            and _quality.get('step')==agent.step and _quality.get('valid')
            and not self._lane_change_execution_active() and not self._post_bypass_active)
        original_speed=None if selected is None else float(selected.command_speed)
        original_reason=reason;original_count=len(safe_candidates)
        if allowed:
            safe_candidates.append(c)
            selected,reason=old_choose(safe_candidates,baseline,ego_actor)
            reason='REC_CAND_V5_admissible_pool_fallback:'+reason
        if stalled_choice:
            if not any(c is x for x in safe_candidates):safe_candidates.append(c)
            selected=c;reason='REC_CAND_V5_confirmed_stalled_keep_recovery'
        write(dict(stalled_choice_replaced=stalled_choice,original_selected_speed=original_speed,version=VERSION,kind='POOL_SELECTION',step=agent.step,original_reason=original_reason,pool_count=original_count,pool_after_count=len(safe_candidates),pool_moving_count=sum(bool(x.moving) for x in safe_candidates),confirmed_candidate_current=current,omitted=omitted,fallback_applied=allowed,selected_recovery=selected is c and c is not None))
        return selected,reason
    def make(self,level,state,mode,reason,selected,baseline,candidates,safe_candidates,shadow_best,ego_speed):
        c=getattr(self,'_rec_candidate',None)
        # L3 retains its own safe-moving confirmation and original selection logic.
        # A confirmed admissible candidate can move NORMAL to L2; L0 preferred semantics stay unchanged.
        if c is not None and state=='NORMAL' and reason=='l0_safe_planner_owned' and (selected.command_speed<.2 or (gate.active_since is not None and not gate.handoff)):
            selected=c;level=module.LEVEL_REPLAN;state=module.STATE_REPLAN;mode='recommended_trajectory';reason='REC_CAND_V5_confirmed_nominal_stall_recovery'
            safe_candidates=list(safe_candidates)+([c] if c not in safe_candidates else [])
        result=old_make(level,state,mode,reason,selected,baseline,candidates,safe_candidates,shadow_best,ego_speed)
        gate.selected(float(self._current_timestamp),result.selected.path.name=='keep_recovery')
        write(dict(active_since=gate.active_since,handoff_since=gate.handoff_since,version=VERSION,kind='DECISION',step=agent.step,now=float(self._current_timestamp),selected_recovery=result.selected.path.name=='keep_recovery',level=result.level,state=result.state,reason=result.reason))
        return result
    manager._evaluate_all=types.MethodType(evaluate,manager)
    manager._make_result=types.MethodType(make,manager)
    manager._choose_safe_candidate=types.MethodType(choose,manager)

def install(agent):
    if getattr(agent,'_recovery_candidate_installed',False):return
    agent._recovery_candidate_installed=True
    enabled=os.environ.get('TRUSTRISK_RECOVERY_CANDIDATE')=='1'
    if not enabled:return
    if os.environ['TRUSTRISK_METHOD_LABEL'] not in ('M2','O_CV'):raise RuntimeError('Recovery revision only supports M2/O_CV')
    for manager in agent.infer.trust_risk_decision:attach(manager,agent)
    print('[REC_CAND_V5] enabled: risk-evaluated candidate; not original method',flush=True)
