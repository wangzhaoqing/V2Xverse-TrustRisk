"""Confirm a measured same-lane stationary vehicle before the short planner path reaches it."""
import json
from pathlib import Path

import numpy as np


def install(agent,manager,streams,cooperative=None):
    original=manager._persistent_blocker_assessment
    history={}
    trace=Path(__file__).resolve().parent.parent/'early_blocker.jsonl'

    def assess(baseline,ego_speed,desired_speed=None):
        blocker,diag=original(baseline,ego_speed,desired_speed)
        if manager._lane_change_execution_active() or manager._post_bypass_active:
            return blocker,diag
        now=manager._current_timestamp
        ego=manager._current_ego_actor
        pose=ego.get_transform()
        road_map=ego.get_world().get_map()
        own=road_map.get_waypoint(pose.location,project_to_road=True)
        predictions={p.track_id:p for p in manager._physical_predictions}
        fused_inputs = cooperative is not None and cooperative() and streams.dual_fresh
        seen=set()
        candidates=[]
        for actor in baseline.metrics.actor_risks:
            if (actor.actor_type!='vehicle' or abs(actor.current_right)>.5
                    or actor.current_forward<=0. or not np.isfinite(actor.actor_speed)
                    or actor.actor_speed>manager.blocker_stationary_speed or not fused_inputs):
                continue
            local=np.array([[actor.current_right,actor.current_forward]])
            xy=manager._local_to_world(local,pose)[0]
            location=manager._make_carla_location(xy[0],xy[1],pose.location.z)
            lane=road_map.get_waypoint(location,project_to_road=False)
            if own is None or lane is None or manager._lane_key(own)!=manager._lane_key(lane):
                continue
            prediction=predictions.get(actor.actor_id)
            if (prediction is None or prediction.label!=0 or prediction.confidence<.7
                    or prediction.age>.05 or not prediction.source.startswith('perception')):
                continue
            seen.add(actor.actor_id)
            first,last=history.get(actor.actor_id,(now,now))
            if now-last>manager.decision_dt+.05:
                first=now
            history[actor.actor_id]=(first,now)
            duration=now-first
            if duration>=manager.blocker_confirm_time and actor.current_forward<=manager.blocker_forward_range:
                candidates.append((actor.current_forward,actor,duration))
        for key in list(history):
            if key not in seen:
                del history[key]
        if candidates and not diag.get('confirmed',False):
            _,actor,duration=min(candidates,key=lambda item:item[0])
            actor.current_path_relevant=True
            actor.blocker_candidate=True
            actor.blocker_confirmed=True
            actor.blocker_kind='cooperative_stationary_vehicle'
            actor.blocker_duration=duration
            diag=dict(actor=actor,confirmed=True,kind=actor.blocker_kind,duration=duration,
                      actor_speed=actor.actor_speed,time_to_clear=float('inf'),
                      reason='cooperative_same_lane_stationary_confirmed')
            blocker=actor
            manager._confirmed_blocker=actor
            manager._confirmed_blocker_diag=diag
        with trace.open('a') as stream:
            stream.write(json.dumps(dict(step=agent.step,confirmed=bool(diag.get('confirmed',False)),
                reason=diag.get('reason'),forward=None if blocker is None else blocker.current_forward,
                observed=list(seen)),allow_nan=False)+'\n')
        return blocker,diag
    manager._persistent_blocker_assessment=assess
