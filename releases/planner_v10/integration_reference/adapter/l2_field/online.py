"""Experiment adapter between cooperative perception, final L2 arbitration, and the viewer."""
import importlib
import json
import os
import time
from pathlib import Path
from types import MethodType

import numpy as np

from .field import assemble
from .planner import search


def ordinary(manager, selected, reason):
    return (selected.path.name == 'keep' and selected.moving and selected.command_speed >= .25
            and reason == 'l2_safe_replan:non_blocker_keep_only'
            and not manager._lane_change_execution_active() and not manager._post_bypass_active)


class Session:
    def __init__(self, agent):
        from live_policy import SourceStreams
        from .native_result import _make_result
        self.agent = agent
        self.manager = agent.infer.trust_risk_decision[0]
        self.streams = SourceStreams()
        self.module = importlib.import_module(type(self.manager).__module__)
        if os.environ.get('TRUSTRISK_ADAPTIVE_BYPASS') == '1':
            from .bypass import install as install_bypass
            install_bypass(agent,self.manager,self.module)
            from .stationary_blocker import install as install_static
            install_static(agent,self.manager,self.streams,
                           lambda:self.batch==(int(agent.step),2))
        self.previous = 0.
        self.batch = None
        self.frame = None
        self.trace = Path(__file__).resolve().parent.parent / 'field_frames.jsonl'
        self.manager.l2_field_plan = self.plan
        self.manager._make_result = MethodType(_make_result, self.manager)
        self.armed = False
        def on_model_input(model, args):
            if self.armed:
                self.observe_batch(agent.step, args[0]['record_len'].tolist())
        self.sensor_hook = agent.infer.perception_model.register_forward_pre_hook(on_model_input)
        original = self.manager.step

        def decide(*args, **kwargs):
            self.frame = None
            self.manager._adaptive_pool = []
            result = original(*args, **kwargs)
            self.finish(result)
            return result
        self.manager.step = decide
        infer = agent.infer.get_action_from_list_inter
        def measure_cycle(*args, **kwargs):
            self.pending = None
            controls = infer(*args, **kwargs)
            if self.pending is None:
                raise RuntimeError('Missing TrustRisk decision after inference')
            self.pending['sensor_to_control_ms'] = 1000.*(time.perf_counter()-self.started)
            with self.trace.open('a') as stream:
                stream.write(json.dumps(self.pending, allow_nan=False, separators=(',', ':'))+'\n')
            return controls
        agent.infer.get_action_from_list_inter = measure_cycle

    def observe_batch(self, step, counts):
        if len(counts) != 1 or int(counts[0]) not in (1, 2):
            raise ValueError('Expected one cooperative inference batch with one or two contributors')
        self.batch = int(step), int(counts[0])

    def plan(self, mode, reason, selected, baseline):
        start = time.perf_counter()
        manager = self.manager
        actor = manager._current_ego_actor
        dt = manager.prediction_dt
        steps = len(selected.waypoints)
        route = self.agent._tr_recovery_route_path(self.agent.step)
        route_ok = route is not None and np.shape(route) == (steps, 2) and np.isfinite(route).all()
        reference = route if route_ok else selected.path.points
        stamps = self.streams.stamps
        if self.batch is None or self.batch[0] != self.agent.step:
            raise RuntimeError('Missing current cooperative inference batch')
        age = max(0., manager._current_timestamp-stamps['rsu']) if 'rsu' in stamps else 0.
        data = dict(trigger_level=2, field_built=False, candidates=[], native=selected.name,
                    native_reason=reason, reference=reference.tolist(), tracks=[], dt=dt,
                    native_xy=selected.waypoints.tolist(), horizon=steps*dt)
        self.frame = data
        proposal = None
        shift = 0.
        try:
            if abs(manager.planner_dt-dt) > 1e-6:
                raise ValueError('Planner and predictor horizons differ')
            field = assemble(manager, self.streams, reference, dt, steps, age if self.batch[1]==2 else 0.,
                             self.agent.infer.trust_risk_runtime[0].tracker)
            data.update(field_built=True, tracks=field.tracks)
            for c in getattr(manager,'_adaptive_pool',[]):
                mean, peak = field.score(c,dt,manager._ego_extent())
                data['candidates'].append(dict(path=c.name,shift=float(c.path.points[-1,0]),
                    geometry=c.path.points.tolist(),xy=c.waypoints.tolist(),
                    mean=mean,peak=peak,cost=float(c.cost),
                    gate='native_safe' if c.metrics.admissible_safe else 'native_safety'))
            if not ordinary(manager, selected, reason):
                gate = 'native_maneuver'
            elif not route_ok or actor is None:
                gate = 'route_unavailable'
            elif not self.streams.dual_fresh or self.batch[1] != 2:
                gate = 'cooperative_input_unavailable'
            elif not manager._physical_predictions:
                gate = 'no_fused_forecast'
            elif actor.is_at_traffic_light() and str(actor.get_traffic_light_state()).lower() != 'green':
                gate = 'traffic_signal'
            else:
                proposal, shift, incumbent, records = search(field, manager, self.module, route,
                                                             selected, self.previous)
                data.update(candidates=records, native_score=incumbent)
                gate = 'selected' if proposal is not None else 'retain_native'
            if 'native_score' not in data:
                mean, peak = field.score(selected, dt, manager._ego_extent())
                data['native_score'] = dict(mean=mean, peak=peak)
            if gate in ('retain_native','cooperative_input_unavailable','no_fused_forecast') and data['native_score']['peak'] >= 1.:
                # Loss of corroboration cannot authorize new motion. Positive evidence of
                # contact can still request a checked stop using the remaining observations.
                data['stop_trigger'] = gate
                stop = manager._controlled_stop_candidate(baseline.path.points,
                                                          manager._physical_predictions, actor)
                score = field.score(stop, dt, manager._ego_extent())
                stop_road_ok = stop.road_check.get('ok') and all(
                    self.module.validate_road(manager, bound, actor)['ok'] for bound in stop.execution_bounds)
                if stop.metrics.admissible_safe and stop_road_ok and score[1] < 1.:
                    proposal, mode, gate = stop, 'controlled_stop', 'field_stop'
                else:
                    proposal = manager._emergency_stop_candidate(baseline.path.points,
                                                                 manager._physical_predictions, actor)
                    mode, gate = 'emergency_brake', 'field_emergency'
        except ValueError as error:
            gate = 'invalid_forecast'
            data['error'] = str(error)
        self.previous = shift
        data.update(gate=gate, shift=shift, plan_ms=1000.*(time.perf_counter()-start))
        if proposal is None:
            return None
        return proposal, mode if gate != 'selected' else 'recommended_trajectory', 'l2_field_' + gate

    def finish(self, result):
        self.armed = False
        if self.batch is None or self.batch[0] != self.agent.step:
            raise RuntimeError('Cooperative batch audit missing')
        if self.frame is None:
            self.previous = 0.
        row = self.frame or dict(trigger_level=int(result.level), field_built=False, gate='inactive',
                                 tracks=[], candidates=[], plan_ms=0.)
        for candidate in row['candidates']:
            if (candidate['path']==result.selected.name and 'geometry' in candidate
                    and np.allclose(candidate['xy'],result.selected.waypoints)):
                candidate['gate']='accepted'
        row.update(step=int(self.agent.step), now=float(self.manager._current_timestamp),
                   level=int(result.level), reason=result.reason, final=result.selected.name,
                   xy=result.selected.waypoints.tolist(), speed=float(result.command_speed),
                   stamps=self.streams.stamps, contributors=self.batch[1], sensor_ms=self.streams.sensor_ms)
        self.pending = row


def install(agent, ego_data, rsu_data, now, lidar_frame, world_frame):
    import recovery_candidate
    if int(lidar_frame) != int(world_frame) or len(ego_data) != 1 or len(rsu_data) > 1:
        raise ValueError('Incompatible L2 sensor frame')
    if not hasattr(agent, '_l2_field_session'):
        if agent.infer.trust_risk_mode != 'perception':
            raise ValueError('L2 field requires cooperative perception mode')
        if os.environ.get('TRUSTRISK_FIELD_PLANNER')=='1':
            from .risk_planner import RiskSession
            agent._l2_field_session = RiskSession(agent)
        else:
            agent._l2_field_session = Session(agent)
    agent._l2_field_session.world_frame = int(world_frame)
    if hasattr(agent._l2_field_session,'prepare'):
        agent._l2_field_session.prepare()
    agent._l2_field_session.started = time.perf_counter()
    agent._l2_field_session.armed = False
    agent._l2_field_session.batch = None
    quality = recovery_candidate._quality
    if quality.get('step') != agent.step:
        raise ValueError('Stale RSU timing metadata')
    if os.environ.get('TRUSTRISK_FIELD_PLANNER') == '1':
        from .low_obstacle_field import snapshot
        agent._l2_field_session.lidar_packets = snapshot(
            ego_data[0], rsu_data[0] if rsu_data else None, quality.get('aoi_s', []))
    agent._l2_field_session.streams.update(agent.infer, ego_data[0], rsu_data[0] if rsu_data else None,
                                           now, quality.get('aoi_s', []))
    agent._l2_field_session.armed = True
