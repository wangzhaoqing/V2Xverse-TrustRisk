"""Time-indexed occupancy-field lattice with native final safety arbitration."""
import copy
import json
import time
from pathlib import Path

import numpy as np

from .field import OccupancyField, assemble
from .online import Session
from .planner import merit
from .corridor import stationary_group, outside_route, outside_candidate_corridor, spatial_check
from risk_field import ClearGate


MOVING_MODES = {'recommended_trajectory', 'follow', 'lane_change', 'lane_return',
                'post_bypass_follow', 'bypass_forward', 'route_recovery'}


def protocol_owns_motion(mode,reason,selected):
    """Keep native headway, VRU braking reserve and pending bypass space."""
    return (mode=='follow' or reason.startswith(('persistent_blocker_l2_keep_until_bypass:',
                                                 'ghost_vru_'))
            or 'l3_side_vru_reserve_shadow' in reason
            or getattr(selected,'vru_hazard_actor_id',None) is not None)


def frenet_path(reference,offset,transition):
    """Quintic lateral boundary problem from actual ego offset and heading.

    The navigation centerline need not pass through the current ego reference
    point. Resetting its initial offset to zero creates a steering discontinuity.
    """
    route=np.asarray(reference,dtype=float)
    tangent=route[1]-route[0]
    tangent/=max(np.linalg.norm(tangent),1e-6)
    center=route[0]-np.dot(route[0],tangent)*tangent
    nodes=np.vstack((center,route))
    tangents=np.gradient(nodes,axis=0)
    tangents/=np.maximum(np.linalg.norm(tangents,axis=1)[:,None],1e-6)
    normal=np.column_stack((tangents[:,1],-tangents[:,0]))
    stations=np.cumsum(np.linalg.norm(np.diff(nodes,axis=0),axis=1))
    d0=float(np.dot(-center,normal[0]))
    derivative=float(normal[0,1]/max(tangents[0,1],.25))
    length=float(transition)
    matrix=np.array([[length**3,length**4,length**5],
                     [3*length**2,4*length**3,5*length**4],
                     [6*length,12*length**2,20*length**3]])
    a3,a4,a5=np.linalg.solve(matrix,[offset-d0-derivative*length,-derivative,0.])
    s=np.minimum(stations,length)
    d=d0+derivative*s+a3*s**3+a4*s**4+a5*s**5
    return route+normal[1:]*d[:,None]


def trajectories(manager, module, selected, route, owned, speed_limit=3.,recovery=False,navigation_only=False):
    """Preserve a committed lane's geometry; search navigation offsets otherwise."""
    shapes = [] if navigation_only else [(0., selected.path)]
    if not owned and (selected.path.name=='keep' or navigation_only) and route is not None:
        for distance in (6.,3.,4.5):
            for shift in (0.,-.45,.45,-.85,.85):
                shape=frenet_path(route,shift,distance)
                path=module.PathCandidate('field_offset_{:+.2f}_d{:.1f}'.format(shift,distance),shape,
                                          reason='time_indexed_field_lattice')
                shapes.append((shift,path))
    returning = bool(owned and selected.path.lane_change
                     and getattr(manager,'_lane_change_returning_to_source',False))
    # Returning geometry is still owned and unchanged. A once-preferred 0.8
    # m/s profile must not lock the whole 12 m rejoin after the conflict clears.
    # Recheck retiming up to the existing return generator's 1.2 m/s maximum.
    ceiling = min(speed_limit,1.2) if returning else (
        min(speed_limit,selected.command_speed) if owned else speed_limit)
    caps=(.2,.35,.55,.8,1.1,1.5) if recovery else (.8,1.5,2.2,3.,selected.command_speed)
    speeds = sorted({round(min(ceiling,s),3) for s in caps if s>0.})
    seen = set()
    for shift, original in shapes:
        for speed in speeds:
            if speed<(.15 if recovery else .25):
                continue
            path = copy.copy(original)
            path.name = 'field_'+original.name
            path.nominal_speed = speed
            profile = module.MotionProfile('cap_{:.2f}'.format(speed),'cruise',1.,comfort_cost=.3)
            profile.speed_cap = speed
            candidate = manager._combine_path_profile(path,profile)
            key = tuple(np.round(candidate.waypoints,3).flat)+(round(candidate.command_speed,3),)
            if key not in seen:
                seen.add(key)
                yield shift,candidate


def score(field,candidate,manager,route,shift,previous,last_speed):
    result = merit(field,candidate,manager.planner_dt,manager._ego_extent(),route,shift,previous)
    line = np.vstack(([0.,0.],route))
    delta = np.diff(line,axis=0)
    lengths = np.linalg.norm(delta,axis=1)
    relative = candidate.waypoints[:,None,:]-line[:-1]
    u = np.clip(np.sum(relative*delta,axis=-1)/np.maximum(lengths**2,1e-9),0.,1.)
    errors = np.linalg.norm(relative-u[:,:,None]*delta,axis=-1)
    closest = np.argmin(errors,axis=1)
    arc = np.r_[0.,np.cumsum(lengths)]
    result['progress_m'] = float(arc[closest[-1]]+u[-1,closest[-1]]*lengths[closest[-1]])
    result['lateral_error_m'] = float(errors.min(axis=1).mean())
    result['cost'] = float(2.*result['mean']+.75*result['peak']-.45*result['progress_m']
                           +.18*result['lateral_error_m']+.05*abs(shift-previous)
                           +.025*(candidate.command_speed-last_speed)**2)
    return result


def search(field,manager,module,route,selected,previous,last_speed,recovery=False,speed_limit=None,admit=None,navigation_only=False,preferred_path=None):
    owned = bool(manager._lane_change_execution_active() or manager._post_bypass_active
                 or selected.path.lane_change)
    reference = selected.path.points if owned or route is None else route
    incumbent = score(field,selected,manager,reference,0.,previous,last_speed)
    budget = max(.35,incumbent['peak']+.015)
    if recovery:
        # Gaussian tails are a soft objective, not a calibrated probability.
        # A stalled native proposal is not a useful moving-risk upper bound.
        # Keep a separate contact guard and every native physical safety veto.
        budget = .95
    records,ranked = [],[]
    ceiling=speed_limit if speed_limit is not None else (1.5 if recovery else 3.)
    for shift,candidate in trajectories(manager,module,selected,route,owned,ceiling,recovery,navigation_only):
        values = score(field,candidate,manager,reference,shift,previous,last_speed)
        row = dict(path=candidate.name,shift=shift,xy=candidate.waypoints.tolist(),
                   geometry=candidate.path.points.tolist(),speed=float(candidate.command_speed),
                   risk_budget=budget,**values)
        records.append(row)
        if candidate.endpoint_overrun or not candidate.moving:
            row['gate']='kinematics'
        elif not recovery and incumbent['peak']<1. and values['progress_m']<.95*incumbent['progress_m']:
            row['gate']='progress_regression'
        elif values['peak']>=1. or values['peak']>budget:
            row['gate']='occupancy'
        elif not recovery and values['cost']>=incumbent['cost']-.02:
            row['gate']='incumbent_cost'
        else:
            row['gate']='ranked'
            ranked.append((values['cost'],len(records)-1,candidate))
    geometry_checks={}
    best_cost=min((cost for cost,_,_ in ranked),default=float('inf'))
    def rank(item):
        cost,index,candidate=item
        # Re-evaluate the same receding-horizon geometry first when its current
        # field score stays close to the optimum. A harmless d3/d6 switch must
        # not restart both pool and native L3 confirmation over and over.
        # No previous safety result is reused: every road/physical/bound check
        # below still runs on this frame's regenerated trajectory.
        stable=bool(preferred_path is not None and candidate.path.name==preferred_path
                    and cost<=best_cost+.25)
        records[index]['continuity_preferred']=stable
        return (not stable,cost,index)
    for _,index,candidate in sorted(ranked,key=rank):
        key=candidate.path.name
        if key not in geometry_checks:
            geometry_checks[key]=module.validate_road(manager,candidate.path.points,manager._current_ego_actor)
        if not geometry_checks[key]['ok']:
            records[index].update(gate='geometry_road',road=geometry_checks[key])
            continue
        manager._evaluate_candidate(candidate,manager._physical_predictions,manager._current_ego_actor)
        native = candidate.metrics
        bounds_ok = all(module.validate_road(manager,b,manager._current_ego_actor)['ok']
                        for b in candidate.execution_bounds)
        clearance = getattr(native,'min_clearance',0.)
        records[index].update(native_admissible=bool(native.admissible_safe),
                              native_preferred=bool(native.preferred_safe),road=candidate.road_check,
                              execution_bounds_ok=bool(bounds_ok),
                              native_min_clearance=float(clearance) if np.isfinite(clearance) else None,
                              native_rejection=getattr(getattr(native,'critical_actor',None),'reason',''))
        safe = (native.admissible_safe and candidate.road_check.get('ok')
                and (recovery or not selected.metrics.preferred_safe or native.preferred_safe) and bounds_ok)
        if not safe:
            records[index]['gate']='native_safety'
            continue
        if admit is not None:
            proof=admit(candidate)
            records[index]['spatial_check']=proof
            if not proof['ok']:
                records[index]['gate']='full_spatial_safety'
                continue
        manager._candidate_cost(candidate)
        records[index]['gate']='accepted'
        return candidate,records[index]['shift'],incumbent,records
    return None,0.,incumbent,records


class RiskSession(Session):
    def __init__(self,agent):
        super().__init__(agent)
        from .handoff import install as install_handoff
        install_handoff(agent, self.manager, self.module)
        self.last_speed = 0.
        self.last_shift = 0.
        self.active = False
        self.pool_step = None
        self.pool_candidate = None
        self.pool_records = []
        self.pool_signature = None
        self.pool_count = 0
        self.pool_last_time = None
        self.handoff_count = 0
        self.pool_installed = False
        self.pool_trace = Path(__file__).resolve().parent.parent/'field_pool.jsonl'
        self.hold_gate=ClearGate()
        self.hold_signature=None
        self.hold_active_actor=None

    def prepare(self):
        # The frozen recovery adapter installs after Session on the first tick.
        if self.pool_installed or not getattr(self.agent,'_recovery_candidate_installed',False):
            return
        self.pool_installed = True
        evaluate = self.manager._evaluate_all
        make = self.manager._make_result

        def append(candidates,predictions,ego_actor=None):
            result = evaluate(candidates,predictions,ego_actor=ego_actor)
            if self.pool_step == self.agent.step:
                return result
            self.pool_step = self.agent.step
            self.pool_candidate,self.pool_records = None,[]
            self.pool_field = []
            why = 'inactive'
            started = time.perf_counter()
            if self.active and candidates and all(c.path.name in ('keep','keep_recovery') for c in candidates):
                self.pool_candidate,self.pool_records,why = self.continuation(candidates,ego_actor)
            self.pool_ms = 1000.*(time.perf_counter()-started)
            candidate = self.pool_candidate
            now = self.manager._current_timestamp
            signature = None if candidate is None else candidate.path.name
            continuous = (self.pool_last_time is not None and 0.<now-self.pool_last_time<=.31
                          and signature==self.pool_signature)
            self.pool_count = (self.pool_count+1 if continuous else 1) if candidate is not None else 0
            self.pool_last_time,self.pool_signature = now,signature
            ready = candidate is not None and self.pool_count>=3
            if ready:
                candidates.append(candidate)
            else:
                self.pool_candidate = None
            with self.pool_trace.open('a') as stream:
                stream.write(json.dumps(dict(step=int(self.agent.step),now=now,active=self.active,
                    state=self.manager.state,gate=why,confirmed=self.pool_count,appended=ready,
                    contributors=self.batch[1],stamps=self.streams.stamps,
                    path=signature,candidates=self.pool_records,tracks=self.pool_field,
                    plan_ms=self.pool_ms),allow_nan=False)+'\n')
            return result
        self.manager._evaluate_all = append

        # A continuation is a non-blocker recovery option, not an ordinary
        # keep candidate. Native blocker/VRU selectors also inspect the full
        # candidate list before plan() runs. Keep it out of those selectors;
        # a roadside hold can only be released by its separate corridor proof.
        def protected_selector(original):
            def select(candidates, *args, **kwargs):
                pool = self.pool_candidate if self.pool_step == self.agent.step else None
                return original([c for c in candidates if c is not pool], *args, **kwargs)
            return select
        for name in ('_choose_blocker_candidate', '_select_side_vru_l2_candidate'):
            original = getattr(self.manager, name, None)
            if original is not None:
                setattr(self.manager, name, protected_selector(original))

        choose=getattr(self.manager,'_choose_safe_candidate',None)
        if choose is not None:
            def continue_moving(safe_candidates,baseline,ego_actor):
                result=choose(safe_candidates,baseline,ego_actor)
                candidate=self.pool_candidate if self.pool_step==self.agent.step else None
                # Native preferred-stop filtering can hide all admissible moving
                # paths immediately after L3 has just released that same path.
                # Keep the current confirmed moving pool eligible in this generic
                # non-blocker branch; earlier hazard/VRU/hold branches still win.
                if (result[0] is None and self.active and candidate is not None
                        and self.pool_count>=3 and self.streams.dual_fresh
                        and self.batch==(int(self.agent.step),2)
                        and getattr(self.manager,'_confirmed_blocker',None) is None
                        and getattr(self.manager,'_l2_hazard_actor_id',None) is None
                        and not self.manager._lane_change_execution_active()
                        and not self.manager._post_bypass_active
                        and candidate.metrics.admissible_safe and candidate.road_check.get('ok')):
                    safe_candidates.append(candidate)
                    return choose([candidate],baseline,ego_actor)
                return result
            self.manager._choose_safe_candidate=continue_moving

        def resume(level,state,mode,reason,selected,baseline,candidates,safe_candidates,shadow_best,ego_speed):
            candidate=self.pool_candidate if self.pool_step==self.agent.step else None
            stalled=(self.active and level==0 and state=='NORMAL' and reason=='l0_safe_planner_owned'
                     and selected.command_speed<.2 and ego_speed<.15 and candidate is not None
                     and self.pool_count>=3 and self.streams.dual_fresh
                     and self.batch==(int(self.agent.step),2)
                     and candidate.metrics.admissible_safe and candidate.road_check.get('ok'))
            if stalled:
                selected=candidate
                level,state,mode=2,'REPLAN','recommended_trajectory'
                reason='confirmed_field_nominal_stall_recovery'
                safe_candidates=list(safe_candidates)+([candidate] if not any(
                    candidate is c for c in safe_candidates) else [])
            return make(level,state,mode,reason,selected,baseline,candidates,safe_candidates,shadow_best,ego_speed)
        self.manager._make_result = resume

    def continuation(self,candidates,actor):
        manager = self.manager
        if (not self.streams.dual_fresh or self.batch!=(int(self.agent.step),2)
                or actor is None or manager._lane_change_execution_active() or manager._post_bypass_active):
            return None,[],'protected'
        if actor.is_at_traffic_light() and str(actor.get_traffic_light_state()).lower()!='green':
            return None,[],'traffic_signal'
        route = self.agent._tr_recovery_route_path(self.agent.step)
        if route is None or np.shape(route)!=(10,2) or not np.isfinite(route).all():
            return None,[],'route'
        route = np.asarray(route)
        age = max(0.,manager._current_timestamp-self.streams.stamps['rsu'])
        try:
            field = assemble(manager,self.streams,route,manager.prediction_dt,len(route),age,
                             self.agent.infer.trust_risk_runtime[0].tracker)
            self.pool_field = field.tracks
            base = manager._baseline(candidates)
            candidate,_,_,records = search(field,manager,self.module,route,base,
                                           self.last_shift,self.last_speed,recovery=True,
                                           preferred_path=self.pool_signature)
        except ValueError:
            return None,[],'invalid_forecast'
        return candidate,records,'safe' if candidate is not None else 'no_safe_continuation'

    def finish(self,result):
        super().finish(result)
        self.pending['pool_ms'] = getattr(self,'pool_ms',0.)
        if result.level==2 and result.selected is self.pool_candidate and self.frame is not None:
            self.frame.update(gate='selected',origin='confirmed_continuation_pool')
            if not any(c['path']==result.selected.name and np.allclose(c['xy'],result.selected.waypoints)
                       for c in self.frame['candidates']):
                self.frame['candidates'] += self.pool_records
            chosen=next(c for c in self.pool_records if c['gate']=='accepted')
            self.last_shift,self.last_speed=chosen['shift'],result.command_speed
            self.frame['shift'] = chosen['shift']
        if hasattr(self.manager, '_field_handoff_proof'):
            self.pending['handoff'] = self.manager._field_handoff_proof
        if result.level==2 and result.selected.path.name.startswith('field_'):
            self.active = True
        # Hand control back only after three fresh, moving preferred nominal decisions.
        clear = (result.level<=1 and result.selected.path.name=='keep' and self.streams.dual_fresh
                 and result.selected.metrics.preferred_safe and result.command_speed>=.5
                 and self.manager._current_ego_speed>=.5)
        self.handoff_count = self.handoff_count+1 if clear else 0
        if self.handoff_count>=3:
            self.active = False
        if self.frame is None or result.level!=2:
            self.last_shift = 0.
            self.last_speed = result.command_speed

    def checked_stop(self,field,selected,actor):
        manager = self.manager
        stop = manager._controlled_stop_candidate(selected.path.points,manager._physical_predictions,actor)
        peak = field.score(stop,manager.planner_dt,manager._ego_extent())[1]
        road = stop.road_check.get('ok') and all(
            self.module.validate_road(manager,b,actor)['ok'] for b in stop.execution_bounds)
        if stop.metrics.admissible_safe and road and peak<1.:
            return stop,'controlled_stop','field_stop'
        emergency = manager._emergency_stop_candidate(selected.path.points,manager._physical_predictions,actor)
        return emergency,'emergency_brake','field_emergency'

    def recover_roadside_hold(self,field,selected,blocker=None):
        manager=self.manager;actor=manager._current_ego_actor
        blocker=blocker if blocker is not None else getattr(manager,'_confirmed_blocker',None)
        proof=dict(ok=False,reason='native_hold')
        candidate,shift=None,0.
        valid=(blocker is not None and blocker.actor_type=='vehicle' and actor is not None
               and not manager._lane_change_execution_active() and not manager._post_bypass_active
               and getattr(manager,'_l2_hazard_actor_id',None) is None
               and getattr(selected,'vru_hazard_actor_id',None) is None
               and self.streams.dual_fresh and self.batch==(int(self.agent.step),2)
               and manager._current_ego_speed<=1.5
               and (manager._current_ego_speed<.15 or self.hold_active_actor==blocker.actor_id))
        if valid and actor.is_at_traffic_light() and str(actor.get_traffic_light_state()).lower()!='green':
            valid=False
        if valid:
            _,_,waypoint,_=manager._current_waypoint_and_transform(actor)
            valid=waypoint is not None and not waypoint.is_junction
        if valid:
            route=self.agent._tr_recovery_route_path(self.agent.step)
            valid=route is not None and np.shape(route)==(10,2) and np.isfinite(route).all()
        if valid:
            target=np.array(route[-1],copy=True)
            if manager.planner_coord_order=='right_negative_forward':target[1]*=-1.
            reference,_=self.module.connected_reference(manager,actor,target,distance=18.)
            group=stationary_group(field,blocker.actor_id)
            proof=outside_route(group,reference,manager._ego_extent(),padding=0.) if reference is not None else dict(ok=False,reason='map_reference')
            if proof['ok']:
                corridor_proofs={}
                def admit(candidate):
                    # Geometry names record their terminal navigation offset.
                    shift=float(candidate.path.name.split('offset_')[1].split('_d')[0])
                    corridor=outside_candidate_corridor(group,reference,manager._ego_extent(),shift)
                    corridor_proofs[candidate.name]=corridor
                    spatial=spatial_check(field,candidate,manager,self.module)
                    spatial['corridor']=corridor
                    spatial['ok']=bool(spatial['ok'] and corridor['ok'])
                    return spatial
                candidate,shift,incumbent,records=search(field,manager,self.module,np.asarray(route),selected,
                    self.last_shift,self.last_speed,recovery=True,speed_limit=1.,
                    admit=admit,navigation_only=True)
                if candidate is not None:
                    proof=corridor_proofs.get(candidate.name,dict(ok=False,reason='missing_corridor_proof'))
                    proof.update(reference_xy=np.asarray(reference).tolist(),ego_extent=list(manager._ego_extent()),
                                 lane_key=list(manager._lane_key(waypoint)),candidate_path=candidate.name)
                self.frame.update(candidates=records,native_score=incumbent)
        # MPC regenerates a safe quintic from the measured pose every frame.
        # Its transition distance can change without changing the passing
        # corridor. Confirm the actor, topology and passing side, not its name.
        signature=None if candidate is None else (blocker.actor_id,tuple(proof['lane_key']),proof['side'])
        if signature!=self.hold_signature:
            self.hold_gate=ClearGate()
        self.hold_signature=signature
        ready=self.hold_gate.update(manager._current_timestamp,candidate is not None)
        self.frame['hold_recovery']=dict(proof,actor_id=None if blocker is None else blocker.actor_id,
            confirmed=self.hold_gate.count,ready=ready,speed_limit=1.)
        if candidate is None:
            self.hold_active_actor=None
        if ready:
            self.hold_active_actor=blocker.actor_id
            self.frame['origin']='stationary_corridor_recovery'
            return candidate,shift,'selected'
        return None,0.,'hold_corridor_confirming' if candidate is not None else 'hold_corridor_blocked'

    def plan(self,mode,reason,selected,baseline):
        started = time.perf_counter()
        super().plan(mode,'field_preparation',selected,baseline)
        data = self.frame
        data['native_reason']=reason
        data['planner']='time_indexed_lattice_v20a'
        if not data['field_built'] or data.get('gate')=='invalid_forecast':
            return None
        manager = self.manager
        actor = manager._current_ego_actor
        field = OccupancyField(data['tracks'],manager.prediction_dt)
        candidate,shift = None,0.
        pool = getattr(self,'pool_candidate',None)
        continuation = (getattr(self,'active',False) and self.pool_step==self.agent.step
                        and pool is not None and self.pool_count>=3 and mode in MOVING_MODES
                        and selected.command_speed<.5 and self.streams.dual_fresh and self.batch[1]==2
                        and not manager._lane_change_execution_active() and not manager._post_bypass_active)
        blocker=getattr(manager,'_confirmed_blocker',None)
        if blocker is None:
            # The current-cycle shadow actor is not a bypass authorization.
            # Only an independent, repeated outside-body corridor proof may
            # classify it as roadside and permit a checked in-lane low-speed path.
            blocker=getattr(manager,'_last_blocker_diag',{}).get('actor')
        roadside_hold=(blocker is not None and blocker.actor_type=='vehicle'
            and reason.startswith(('l2_blocked_hold_','persistent_blocker_l2_keep_until_bypass:',
                                   'blocker_shadow_preserve_bypass_space','blocker_shadow_reserve_decel_only')))
        if roadside_hold:
            candidate,shift,gate=self.recover_roadside_hold(field,selected,blocker)
            if candidate is not None:mode='recommended_trajectory'
        elif protocol_owns_motion(mode,reason,selected):
            gate='protected_protocol'
        elif continuation:
            candidate=pool
            shift=next(c['shift'] for c in self.pool_records if c['gate']=='accepted')
            data.update(candidates=list(self.pool_records),origin='active_continuation')
            gate='selected'
        elif mode not in MOVING_MODES or not selected.moving or selected.command_speed<.25:
            gate='protected_hold'
        elif not self.streams.dual_fresh or self.batch[1]!=2:
            gate='cooperative_input_unavailable'
        elif actor is None:
            gate='route_unavailable'
        elif actor.is_at_traffic_light() and str(actor.get_traffic_light_state()).lower()!='green':
            gate='traffic_signal'
        else:
            route = self.agent._tr_recovery_route_path(self.agent.step)
            if route is not None:
                route = np.asarray(route)
                if route.shape!=(len(selected.waypoints),2) or not np.isfinite(route).all():
                    route = None
            candidate,shift,incumbent,records = search(field,manager,self.module,route,selected,
                                                    self.last_shift,self.last_speed)
            data.update(candidates=records,native_score=incumbent)
            gate='selected' if candidate is not None else 'retain_native'
        if (candidate is None and gate in ('retain_native','cooperative_input_unavailable')
                and data['native_score']['peak']>=1. and actor is not None):
            candidate,mode,gate = self.checked_stop(field,selected,actor)
        self.last_speed = selected.command_speed if candidate is None else candidate.command_speed
        self.last_shift = shift if candidate is not None else 0.
        data.update(gate=gate,shift=self.last_shift,plan_ms=1000*(time.perf_counter()-started))
        if candidate is not None:
            return candidate,mode,'l2_field_'+gate+':'+reason
        return None
