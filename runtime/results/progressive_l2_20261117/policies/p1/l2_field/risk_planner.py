"""L2 joint planning with an explicit continuous whole-body contact contract."""
import time

import numpy as np

from .online import Session
from .field import OccupancyField, assemble
from .contact import continuous_contact, CONTRACT
from .lattice import extended_reference, generate, make_candidate
from .handoff import route_alignment


def road_certificate(manager,module,candidate,actor):
    road=module.validate_road(manager,candidate.path.points,actor)
    bounds=[module.validate_road(manager,p,actor) for p in candidate.execution_bounds]
    return road,bounds


def packed(candidate,contact,road,bounds):
    metrics=getattr(candidate,'metrics',None)
    return dict(path=candidate.name,xy=candidate.waypoints.tolist(),
        geometry=candidate.path.points.tolist(),execution_bounds=[p.tolist() for p in candidate.execution_bounds],
        speed=float(candidate.command_speed),contact=contact,road=road,execution_bounds_road=bounds,
        kinematic_proof=candidate.kinematic_proof,
        native_admissible=None if metrics is None else bool(metrics.admissible_safe),
        native_preferred=None if metrics is None else bool(metrics.preferred_safe),
        native_min_clearance=None if metrics is None or not np.isfinite(metrics.min_clearance) else float(metrics.min_clearance))


class RiskSession(Session):
    def __init__(self,agent):
        super().__init__(agent)
        self.manager.progressive_field_plan=self.joint_plan
        self.active=False
        self.last_shift=0.
        self.last_speed=0.
        self._map=None
        self.original_level=None
        self.was_active=False

    def plan(self,*args):
        # This policy uses the explicitly staged progressive arbitration hook.
        return None

    def offsets(self,reference,actor):
        manager=self.manager
        _,_,lane,pose=manager._current_waypoint_and_transform(actor)
        if lane is None:
            return [0.]
        tangent=reference[1]-reference[0];tangent/=max(np.linalg.norm(tangent),1e-6)
        normal=np.array([tangent[1],-tangent[0]])
        lanes=[lane]
        for side in ('left','right'):
            current=lane
            for _ in range(2):
                allowed,_=manager._lane_boundary_allows(current,side)
                neighbour=current.get_left_lane() if side=='left' else current.get_right_lane()
                valid,_,_=manager._adjacent_lane_valid(current,neighbour,side)
                if not allowed or not valid:break
                lanes.append(neighbour);current=neighbour
        values={0.,float(self.last_shift)}
        for item in lanes:
            loc=item.transform.location
            point=manager._world_to_local(np.array([[loc.x,loc.y]]),pose)[0]
            center=float(np.dot(point-reference[0],normal))
            room=max(0.,.5*item.lane_width-manager._ego_extent()[1]-.05)
            values.update((center,center-room*.8,center+room*.8))
        lower,upper=min(values),max(values)
        values.update(np.arange(lower,upper+.001,.6).tolist())
        return sorted({round(v,3) for v in values})

    def certify(self,field,candidate,actor):
        manager=self.manager;module=self.module
        contact=continuous_contact(field,candidate,manager.planner_dt,manager._ego_extent())
        if not contact['ok']:
            return None,'contact',contact
        road,bounds=road_certificate(manager,module,candidate,actor)
        if not road['ok'] or not all(r['ok'] for r in bounds):
            return None,'road',dict(road=road,execution_bounds_road=bounds)
        brake=make_candidate(manager,module,candidate.path.points,0.,stop=True)
        if brake is None:
            return None,'brake_kinematics',None
        brake_contact=continuous_contact(field,brake,manager.planner_dt,manager._ego_extent())
        if not brake_contact['ok']:
            return None,'brake_contact',brake_contact
        brake_road,brake_bounds=road_certificate(manager,module,brake,actor)
        if not brake_road['ok'] or not all(r['ok'] for r in brake_bounds):
            return None,'brake_road',dict(road=brake_road,execution_bounds_road=brake_bounds)
        manager._evaluate_candidate(candidate,manager._physical_predictions,actor)
        manager._candidate_cost(candidate)
        result=packed(candidate,contact,road,bounds)
        result['brake']=packed(brake,brake_contact,brake_road,brake_bounds)
        return result,'accepted',None

    def joint_plan(self,level,state,mode,reason,selected,baseline):
        started=time.perf_counter()
        manager=self.manager;actor=manager._current_ego_actor
        self.original_level=int(level);self.was_active=bool(self.active)
        manager._progressive_must_stop=False
        if level!=2 and not self.active:
            return None
        manager._progressive_must_stop=self.active
        data=dict(trigger_level=2,contract=CONTRACT,planner='progressive_joint_v1',
            original_level=int(level),active_owned=self.was_active,field_built=False,
            gate='invalid_forecast',candidates=[],tracks=[],dt=manager.prediction_dt,horizon=2.,
            native=selected.name,native_reason=reason,native_xy=selected.waypoints.tolist(),
            ego_extent=list(manager._ego_extent()),origin='progressive_joint',plan_ms=0.,shift=0.)
        self.frame=data
        try:
            if actor is None or not self.streams.dual_fresh or self.batch!=(int(self.agent.step),2):
                raise ValueError('Current cooperative observations required')
            if actor.is_at_traffic_light() and str(actor.get_traffic_light_state()).lower()!='green':
                data['gate']='traffic_signal'
                manager._progressive_must_stop=self.active
                return None
            if self._map is None:self._map=actor.get_world().get_map()
            manager._road_validation_context=(self._map,actor.get_transform())
            reference=extended_reference(self.agent,self.agent.step,distance=28.)
            if reference is None or len(reference)<2:raise ValueError('Missing supported public reference')
            shifts=self.offsets(reference,actor)
            tangent=reference[1]-reference[0];tangent/=max(np.linalg.norm(tangent),1e-6)
            normal=np.array([tangent[1],-tangent[0]])
            roi=np.vstack((reference,reference+min(shifts)*normal,reference+max(shifts)*normal))
            age=max(0.,manager._current_timestamp-self.streams.stamps['rsu'])
            field=assemble(manager,self.streams,roi,manager.prediction_dt,10,age,
                           self.agent.infer.trust_risk_runtime[0].tracker)
            data.update(field_built=True,tracks=field.tracks,reference=reference.tolist(),roi=roi.tolist(),
                        offset_choices=shifts,gate='no_contact_free_candidate')
            # Native nominal ownership may return only after actual public-route
            # alignment and a separately certified moving/braking pair.
            if self.active and level<=1 and selected.path.name=='keep':
                samples=reference[np.linspace(0,min(len(reference)-1,32),10).astype(int)]
                _,_,lane,_=manager._current_waypoint_and_transform(actor)
                alignment=route_alignment(samples,manager._ego_extent(),lane.lane_width) if lane else {'ok':False}
                if alignment['ok']:
                    nominal=make_candidate(manager,self.module,selected.path.points,selected.command_speed)
                    if nominal is not None and np.allclose(nominal.waypoints,selected.waypoints,atol=.01):
                        nominal.waypoints=np.array(selected.waypoints,copy=True)
                        nominal.execution_bounds=[np.array(p,copy=True) for p in selected.execution_bounds]
                        proof,_,_=self.certify(field,nominal,actor)
                        if proof is not None:
                            data.update(gate='handoff',handoff=dict(candidate=proof,alignment=alignment))
                            manager._progressive_must_stop=False;self.active=False
                            return None
            cap=float(manager._decision_max_speed)
            try:cap=min(cap,float(actor.get_speed_limit())/3.6)
            except (RuntimeError,AttributeError,ValueError):pass
            data['speed_limit_mps']=cap
            rows=[];ranked=[]
            # Original committed manoeuvres retain their target geometry. Their
            # old arbitrary speed caps do not constrain this timing search.
            owned=manager._lane_change_execution_active() or manager._post_bypass_active
            if owned and selected.path.lane_change:
                pool=[]
                for speed in (.3,.6,.25*cap,.5*cap,.75*cap,cap):
                    candidate=make_candidate(manager,self.module,selected.path.points,speed)
                    if candidate is not None and candidate.moving:
                        candidate.path.name='field_progressive_owned'
                        pool.append((self.last_shift,candidate))
            else:
                pool=generate(manager,self.module,reference,shifts,cap)
            for shift,candidate in pool:
                xy=candidate.waypoints
                delta=reference[-1]-reference[0];delta/=max(np.linalg.norm(delta),1e-6)
                progress=float(np.dot(xy[-1],delta))
                mean,peak=field.score(candidate,manager.planner_dt,manager._ego_extent())
                cost=-1.5*progress+.12*mean+.05*peak+.12*shift**2+.03*(shift-self.last_shift)**2
                row=dict(path=candidate.name,xy=xy.tolist(),speed=float(candidate.command_speed),
                         shift=float(shift),mean=mean,peak=peak,progress_m=progress,cost=float(cost),gate='ranked')
                rows.append(row);ranked.append((cost,len(rows)-1,candidate,shift))
            data['candidates']=rows
            for _,index,candidate,shift in sorted(ranked,key=lambda item:(item[0],item[1])):
                proof,gate,rejection=self.certify(field,candidate,actor)
                rows[index]['gate']=gate
                if proof is None:
                    rows[index]['rejection']=rejection
                    continue
                rows[index].update(proof,gate='accepted')
                candidate._progressive_certificate=dict(ok=True,contract=CONTRACT,timestamp=manager._current_timestamp)
                self.active=True;self.last_shift=float(shift);self.last_speed=candidate.command_speed
                manager._progressive_must_stop=False
                data.update(gate='selected',shift=float(shift),target_lane_owned=True)
                return candidate,'recommended_trajectory','progressive_contact_free_joint:'+reason
            data['gate']='field_emergency' if self.active else 'no_contact_free_candidate'
            return None
        except (ValueError,RuntimeError) as exc:
            data.update(error=str(exc),gate='field_emergency' if self.active else 'invalid_forecast')
            return None
        finally:
            data['plan_ms']=1000.*(time.perf_counter()-started)

    def finish(self,result):
        super().finish(result)
        self.pending.update(contract=CONTRACT,original_level=int(result.level) if self.original_level is None else self.original_level,
                            active_owned=self.was_active,ego_extent=list(self.manager._ego_extent()))
        self.original_level=None;self.was_active=self.active
