"""Time-indexed occupancy-field lattice with native final safety arbitration."""
import copy
import time

import numpy as np

from .field import OccupancyField
from .online import Session
from .planner import offset_path, merit


MOVING_MODES = {'recommended_trajectory', 'follow', 'lane_change', 'lane_return',
                'post_bypass_follow', 'bypass_forward', 'route_recovery'}


def trajectories(manager, module, selected, route, owned):
    """Preserve a committed lane's geometry; search navigation offsets otherwise."""
    shapes = [(0., selected.path)]
    if not owned and selected.path.name=='keep' and route is not None:
        shapes += [(s,module.PathCandidate('field_offset_{:+.2f}'.format(s),offset_path(route,s),
                    reason='time_indexed_field_lattice')) for s in (0.,-.45,.45,-.85,.85)]
    ceiling = min(3.,selected.command_speed) if owned else 3.
    speeds = sorted({round(min(ceiling,s),3) for s in (.8,1.5,2.2,3.,selected.command_speed) if s>0.})
    seen = set()
    for shift, original in shapes:
        for speed in speeds:
            if speed<.25:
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


def search(field,manager,module,route,selected,previous,last_speed):
    owned = bool(manager._lane_change_execution_active() or manager._post_bypass_active
                 or selected.path.lane_change or selected.path.name!='keep')
    reference = selected.path.points if owned or route is None else route
    incumbent = score(field,selected,manager,reference,0.,previous,last_speed)
    records,ranked = [],[]
    for shift,candidate in trajectories(manager,module,selected,route,owned):
        values = score(field,candidate,manager,reference,shift,previous,last_speed)
        row = dict(path=candidate.name,shift=shift,xy=candidate.waypoints.tolist(),
                   geometry=candidate.path.points.tolist(),speed=float(candidate.command_speed),**values)
        records.append(row)
        if candidate.endpoint_overrun or not candidate.moving:
            row['gate']='kinematics'
        elif incumbent['peak']<1. and values['progress_m']<.95*incumbent['progress_m']:
            row['gate']='progress_regression'
        elif values['peak']>=1. or values['peak']>max(.35,incumbent['peak']+.015):
            row['gate']='occupancy'
        elif values['cost']>=incumbent['cost']-.02:
            row['gate']='incumbent_cost'
        else:
            row['gate']='ranked'
            ranked.append((values['cost'],len(records)-1,candidate))
    for _,index,candidate in sorted(ranked,key=lambda v:v[:2]):
        manager._evaluate_candidate(candidate,manager._physical_predictions,manager._current_ego_actor)
        native = candidate.metrics
        bounds_ok = all(module.validate_road(manager,b,manager._current_ego_actor)['ok']
                        for b in candidate.execution_bounds)
        records[index].update(native_admissible=bool(native.admissible_safe),
                              native_preferred=bool(native.preferred_safe),road=candidate.road_check,
                              execution_bounds_ok=bool(bounds_ok))
        safe = (native.admissible_safe and candidate.road_check.get('ok')
                and (not selected.metrics.preferred_safe or native.preferred_safe) and bounds_ok)
        if not safe:
            records[index]['gate']='native_safety'
            continue
        manager._candidate_cost(candidate)
        records[index]['gate']='accepted'
        return candidate,records[index]['shift'],incumbent,records
    return None,0.,incumbent,records


class RiskSession(Session):
    def __init__(self,agent):
        super().__init__(agent)
        self.last_speed = 0.
        self.last_shift = 0.

    def finish(self,result):
        super().finish(result)
        if self.frame is None or result.level!=2:
            self.last_shift = 0.
            self.last_speed = result.command_speed

    def plan(self,mode,reason,selected,baseline):
        started = time.perf_counter()
        # Reuse the same source alignment and field construction as the BEV.
        super().plan('field_preparation',reason,selected,baseline)
        data = self.frame
        data['planner']='time_indexed_lattice_v3'
        if not data['field_built'] or data.get('gate')=='invalid_forecast':
            return None
        manager = self.manager
        actor = manager._current_ego_actor
        if mode not in MOVING_MODES or not selected.moving or selected.command_speed<.25:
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
            field = OccupancyField(data['tracks'],manager.prediction_dt)
            candidate,shift,incumbent,records = search(field,manager,self.module,route,selected,
                                                    self.last_shift,self.last_speed)
            data.update(candidates=records,native_score=incumbent)
            gate='selected' if candidate is not None else 'retain_native'
            if candidate is None and incumbent['peak']>=1.:
                stop = manager._controlled_stop_candidate(selected.path.points,manager._physical_predictions,actor)
                stop_peak = field.score(stop,manager.planner_dt,manager._ego_extent())[1]
                road_ok = stop.road_check.get('ok') and all(
                    self.module.validate_road(manager,b,actor)['ok'] for b in stop.execution_bounds)
                if stop.metrics.admissible_safe and road_ok and stop_peak<1.:
                    candidate,mode,gate = stop,'controlled_stop','field_stop'
                else:
                    candidate = manager._emergency_stop_candidate(selected.path.points,manager._physical_predictions,actor)
                    mode,gate = 'emergency_brake','field_emergency'
            if candidate is not None:
                self.last_speed = candidate.command_speed
                self.last_shift = shift
                data.update(gate=gate,shift=shift,plan_ms=1000*(time.perf_counter()-started))
                return candidate,mode,'l2_field_'+gate+':'+reason
        self.last_speed = selected.command_speed
        self.last_shift = 0.
        data.update(gate=gate,plan_ms=1000*(time.perf_counter()-started))
        return None
