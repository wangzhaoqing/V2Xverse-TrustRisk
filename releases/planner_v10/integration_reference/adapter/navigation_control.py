"""NAV_PP_V1: shared nominal tracking from public route + measured GNSS/IMU.

Not the privileged yield reference. No target/scene truth or timing input.
Risk longitudinal commands and selected lateral interventions are preserved.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import numpy as np

VERSION = 'NAV_PP_V1'
REAR_OFFSET_M = 1.4  # Fixed engineering approximation; not measured axle geometry.
MIN_LOOKAHEAD_M = 2.5
LOOKAHEAD_SECONDS = .6


class Navigation:
    def __init__(self, points):
        p = np.asarray(points, dtype=float)
        if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
            raise ValueError('Invalid dense navigation route')
        keep = [0]
        for i in range(1, len(p)):
            if np.linalg.norm(p[i]-p[keep[-1]]) > 1e-4:
                keep.append(i)
        self.points = p[keep]
        if len(self.points) < 2:
            raise ValueError('Dense navigation route has no length')
        self.delta = np.diff(self.points, axis=0)
        self.segment_lengths = np.linalg.norm(self.delta, axis=1)
        self.arc = np.r_[0., np.cumsum(self.segment_lengths)]
        self.pos = self.R = self.step = None

    def observe(self, pos, R, step):
        self.pos, self.R, self.step = np.asarray(pos).copy(), np.asarray(R).copy(), step
        if not np.isfinite(self.pos).all() or not np.isfinite(self.R).all():
            raise ValueError('Invalid navigation sensor observation')

    def curvature(self, speed, step):
        if self.step != step or self.pos is None:
            raise RuntimeError('Missing/stale navigation observation')
        rear = self.pos + self.R.dot(np.array([0., REAR_OFFSET_M]))
        u = np.clip(np.sum((rear-self.points[:-1])*self.delta, axis=1) /
                    (self.segment_lengths**2), 0., 1.)
        projected = self.points[:-1] + u[:, None]*self.delta
        errors = np.linalg.norm(projected-rear, axis=1)
        index = int(np.argmin(errors))
        progress = float(self.arc[index]+u[index]*self.segment_lengths[index])
        lookahead = max(MIN_LOOKAHEAD_M, LOOKAHEAD_SECONDS*max(0., speed))
        aim_s = min(self.arc[-1], progress+lookahead)
        j = min(len(self.delta)-1, int(np.searchsorted(self.arc, aim_s, side='right')-1))
        aim = self.points[j]+(aim_s-self.arc[j])/self.segment_lengths[j]*self.delta[j]
        local = self.R.T.dot(aim-rear)
        denom = float(np.dot(local, local))
        curvature = 2.*float(local[0])/denom if denom > 1e-6 and local[1] < 0. else 0.
        return curvature, dict(rear_progress_m=progress, route_error_m=float(errors[index]),
                              local_rear_aim=local.tolist(), lookahead_m=lookahead)


    def recovery_path(self,step):
        if self.step!=step or self.pos is None:raise RuntimeError('Stale public route observation')
        u=np.clip(np.sum((self.pos-self.points[:-1])*self.delta,axis=1)/(self.segment_lengths**2),0.,1.)
        projected=self.points[:-1]+u[:,None]*self.delta
        index=int(np.argmin(np.linalg.norm(projected-self.pos,axis=1)))
        progress=float(self.arc[index]+u[index]*self.segment_lengths[index])
        if self.arc[-1]-progress<12.:return None
        points=[]
        for distance in np.linspace(.8,8.,10):
            aim_s=progress+distance;j=min(len(self.delta)-1,int(np.searchsorted(self.arc,aim_s,side='right')-1))
            aim=self.points[j]+(aim_s-self.arc[j])/self.segment_lengths[j]*self.delta[j]
            local=self.R.T.dot(aim-self.pos);points.append([float(local[0]),-float(local[1])])
        return np.asarray(points)


def steer_for(curvature, speed, physics):
    # Same wheelbase/max-angle/speed-scale estimate used by existing preview.
    wheelbase, maximum, curve = physics
    curve = sorted(curve)
    scale = float(np.interp(max(0., speed)*3.6, [p[0] for p in curve],
                            [p[1] for p in curve])) if curve else 1.
    if wheelbase <= 1. or maximum <= 0. or scale <= 0.:
        raise ValueError('Invalid nominal steering physics')
    steer = float(np.clip(math.atan(wheelbase*curvature)/(maximum*scale), -1., 1.))
    executable_curvature = math.tan(steer*maximum*scale)/wheelbase
    return steer, executable_curvature


def observe(agent, pos, R, index):
    # Observation arrives in tick before controller installation/get_action.
    if not hasattr(agent, '_nav_observations'):
        agent._nav_observations = {}
    agent._nav_observations[index] = (np.asarray(pos).copy(), np.asarray(R).copy(), agent.step)


def install(agent, ego_actor):
    if getattr(agent, '_nav_installed', False):
        return
    if len(agent.infer.controller) != 1:
        raise RuntimeError('NAV_PP_V1 currently requires one ego')
    route_file = Path(os.environ['TRUSTRISK_NAV_ROUTE'])
    route = json.loads(route_file.read_text())
    if not route.get('accepted') or route.get('gps_scope') != 'native_interpolation_public_route':
        raise RuntimeError('Unvalidated dense public navigation route')
    gps = np.array([[r['lat'], r['lon']] for r in route['gps_route']], dtype=float)
    points = (gps-agent._route_planner.mean)*agent._route_planner.scale
    nav = Navigation(points)
    controller = agent.infer.controller[0]
    # Own static vehicle physics only; no target/ego world transform is queried.
    original_preview = controller.preview_nominal
    original_preview(np.array([0., -3.]), 0., ego_actor)
    physics = controller._ego_steering_physics
    from l2_field.execution_prefix import capture_execution_geometry
    snapshot = ego_actor.get_world().get_snapshot()
    controller._ego_execution_geometry = capture_execution_geometry(ego_actor,physics,
        int(snapshot.frame),float(snapshot.timestamp.elapsed_seconds))
    original = controller.run_step
    trace = Path(os.environ['TRUSTRISK_RSU_TRACE'])
    trace = trace.with_name(trace.stem.replace('_timing', '')+'_navigation_control.jsonl')
    identity = dict(version=VERSION, route_sha256=hashlib.sha256(route_file.read_bytes()).hexdigest(),
                    points=len(points), rear_offset_m=REAR_OFFSET_M,
                    minimum_lookahead_m=MIN_LOOKAHEAD_M, lookahead_seconds=LOOKAHEAD_SECONDS,
                    physics=physics, execution_geometry=controller._ego_execution_geometry, inputs='public dense GPS route, GNSS, compass, own speed/static physics',
                    scope='Shared execution variant; original M0 is a separate historical baseline')
    trace.with_suffix('.identity.json').write_text(json.dumps(identity, indent=2))

    def nominal(speed):
        pos, R, step = agent._nav_observations[0]
        if step != agent.step:
            raise RuntimeError('Stale GNSS/compass for nominal steering')
        nav.observe(pos, R, step)
        curvature, info = nav.curvature(speed, step)
        agent._tr_recovery_route_step = step
        agent._tr_recovery_route_remaining_m = float(nav.arc[-1]-info['rear_progress_m'])
        steer, executable = steer_for(curvature, speed, physics)
        return steer, executable, info

    def preview(target, speed, actor):
        steer, curvature, _ = nominal(float(speed))
        return steer, curvature

    def run_step(route_info):
        speed = float(np.asarray(route_info['speed']).reshape(-1)[0])
        steer, curvature, info = nominal(speed)
        output = original(route_info)
        original_output = output
        execution = None
        prefix_binding = None
        from l2_field.execution_control import normalize_control, SELECTED_POSTPROCESS_CONTEXT
        decision_active = bool(route_info.get('trust_risk_enabled',False))
        control_mode = str(route_info.get('trust_risk_control_mode','off'))
        current_decision = getattr(agent.infer.trust_risk_decision[0],'_last_result',None)
        if decision_active and (current_decision is None
                or str(current_decision.control_mode) != control_mode):
            raise RuntimeError('Missing matching native final-command decision context')
        context = dict(decision_active=decision_active,control_mode=control_mode,
            physical_execution=bool(getattr(current_decision,'physical_execution',False)) if decision_active else False)
        lateral = bool(route_info.get('trust_risk_waypoint_steer',False))
        brake_steer = (bool(route_info.get('trust_risk_physical_execution',False))
                       and 'trust_risk_brake_steer' in route_info)
        raw_applied = float(output[0]) if lateral or brake_steer else float(steer)
        normalized = normalize_control(dict(steer=raw_applied,throttle=float(output[1]),brake=float(output[2])),context)
        native_postprocess = normalized['proof']
        output = (normalized['steer'],normalized['throttle'],normalized['brake'],output[3])
        session = getattr(agent, '_l2_field_session', None)
        pending = getattr(session, 'pending', None)
        if (pending is not None and pending.get('planner') == 'bounded_joint_field_v1'
                and pending.get('gate') == 'selected'
                and current_decision.control_mode == 'recommended_trajectory'
                and current_decision.selected.name == pending['candidates'][pending['selected_candidate_index']]['path']):
            row = pending['candidates'][pending['selected_candidate_index']]
            prepared = row['prepared_control']
            if pending['step'] != agent.step or prepared['request']['step'] != agent.step:
                raise RuntimeError('Stale selected command')
            if not route_info.get('trust_risk_waypoint_steer', False):
                raise RuntimeError('Selected path lacks steering authority')
            result = prepared['result']
            execution = dict(request=prepared['request'], result=result)
            EXECUTION_VERSION = prepared['request']['version']
            own_physics = prepared['request']['physics']
            native_postprocess = result['proof']['postprocess']
            output = (result['steer'], result['throttle'], result['brake'], output[3])
            prefix_binding = dict(kind='same_frame_prepared_action', step=int(agent.step),
                actual_control={k:float(result[k]) for k in ('steer','throttle','brake')})
        lateral = bool(route_info.get('trust_risk_waypoint_steer', False))
        brake_steer = (bool(route_info.get('trust_risk_physical_execution', False)) and
                       'trust_risk_brake_steer' in route_info)
        authority = 'SELECTED_LATERAL' if lateral else ('SELECTED_BRAKE_STEER' if brake_steer else VERSION)
        applied = float(output[0]) if lateral or brake_steer else steer
        info.update(step=agent.step, version=VERSION, authority=authority,
                    method=os.environ['TRUSTRISK_METHOD_LABEL'], ego_speed=speed,
                    original_steer=float(original_output[0]), nominal_steer=steer,
                    executable_nominal_curvature=curvature, applied_steer=applied,
                    longitudinal_unchanged=(float(output[1])==float(original_output[1]) and
                        float(output[2])==float(original_output[2])),
                    original_throttle=float(original_output[1]),original_brake=float(original_output[2]),
                    throttle=float(output[1]), brake=float(output[2]))
        if execution is not None:
            info.update(execution_controller=EXECUTION_VERSION,progressive_control=execution,
                own_physics=own_physics,longitudinal_unchanged=False,
                original_throttle=float(original_output[1]),original_brake=float(original_output[2]))
        if prefix_binding is not None:
            info['execution_prefix_control_binding'] = prefix_binding
        info['native_command_postprocess'] = native_postprocess
        with trace.open('a') as f:
            f.write(json.dumps(info, allow_nan=False)+'\n')
        # Original nominal PID still runs for metadata; it no longer owns steering.
        # Actual steering is in this log and the outer speed/applied-control audits.
        return applied, output[1], output[2], output[3]

    agent._tr_recovery_route_path = nav.recovery_path
    controller.preview_nominal = preview
    controller.run_step = run_step
    agent._nav_installed = True

from route_progress import install_navigation as _install_route_cursor
_install_route_cursor(Navigation)
