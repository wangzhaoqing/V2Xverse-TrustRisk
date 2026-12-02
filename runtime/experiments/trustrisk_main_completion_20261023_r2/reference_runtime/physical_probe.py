"""Six engineering probes, owned actors only. Not algorithm or leaderboard runs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import queue
import subprocess
import sys
import tarfile
import time
import traceback
import shutil
from owned_cleanup import cleanup
from core import overlap,corners
from arrival_trigger import update
from motion import Follower,lengths
from ego_tracking import EgoFollower
from online_contract import release_step,identity


HERE=Path(__file__).resolve().parent
MAP_SHA='7edc53b0be840e177598da7a4ed9571146d7b2595ce280d154c90f92e8a48851'


def state(actor,snap):
    item=snap.find(actor.id)
    if item is None:raise RuntimeError('Actor missing in exact-frame snapshot: %s'%actor.id)
    tf=item.get_transform();v=item.get_velocity();bb=actor.bounding_box;matrix=tf.get_matrix()
    xyz=[sum(matrix[i][j]*u for j,u in enumerate([bb.location.x,bb.location.y,bb.location.z,1.])) for i in range(3)]
    return dict(id=actor.id,x=xyz[0],y=xyz[1],z=xyz[2],yaw=tf.rotation.yaw+bb.rotation.yaw,
                ex=bb.extent.x,ey=bb.extent.y,ez=bb.extent.z,speed=math.sqrt(v.x*v.x+v.y*v.y+v.z*v.z),
                actor_x=tf.location.x,actor_y=tf.location.y,actor_z=tf.location.z)


def probe(world,carla,case,mode,folder):
    folder.mkdir();(folder/'case.json').write_text(json.dumps(case,indent=2))
    cached_map=world.get_map()
    contract_sha=identity(case) if case.get("online_contract") else None
    actors=[];sensors=[];callbacks=queue.Queue();rows=[];errors=[];events=[];failure=None
    release_time=None;terminal_follow_since=None;termination='TIME_LIMIT';terminal_follow_gap=None
    def spawn(bp,point):
        actor=world.try_spawn_actor(world.get_blueprint_library().find(bp),carla.Transform(carla.Location(point['x'],point['y'],point['z']+.35),carla.Rotation(yaw=point['yaw'])))
        if actor is None:raise RuntimeError('Spawn failed: '+bp)
        actors.append(actor);actor.apply_control(carla.VehicleControl(brake=1.));return actor
    def drain():
        while True:
            try:events.append(callbacks.get_nowait())
            except queue.Empty:return
    try:
        ego=spawn(case['ego_blueprint'],case['ego_path'][0]);target=spawn(case['target_blueprint'],case['target_path'][0])
        for role,actor in [('ego',ego),('target',target)]:
            sensor=world.spawn_actor(world.get_blueprint_library().find('sensor.other.collision'),carla.Transform(),attach_to=actor);sensors.append(sensor)
            sensor.listen(lambda e,role=role:callbacks.put(dict(role=role,frame=e.frame,t=e.timestamp,other_id=e.other_actor.id,other_type=e.other_actor.type_id)))
        for _ in range(40):world.tick()
        drain();settle_events=list(events);events=[]
        if settle_events:raise RuntimeError('Collision during spawn settling; inspect event evidence')
        ef=(EgoFollower if case['family']=='RTV' else Follower)(case['ego_path']);tf=Follower(case['target_path']);target_on_ego=Follower(case['ego_path'])
        snap=world.get_snapshot();start=snap.timestamp.elapsed_seconds;end_seen=None
        with (folder/'frames.jsonl').open('w') as stream:
            for _ in range(1500):
                snap=world.get_snapshot();elapsed=snap.timestamp.elapsed_seconds-start
                e=state(ego,snap);t=state(target,snap);es,ee=ef.locate(e);ts,te=tf.locate(t)
                target_speed=case['target_speed_mps'];ego_speed=case['ego_speed_mps']
                turn=case['turn_range_s']
                if turn and turn[0]<=es<=turn[1]:ego_speed=case['turn_speed_mps']
                if mode=='target_calibration':release_time=0.;trigger_reason='TARGET_ONLY_CALIBRATION';eta=None
                elif case.get('online_contract'):release_time,trigger_reason,eta=release_step(case,release_time,es,e['speed'],elapsed)
                else:release_time,trigger_reason,eta=update(release_time,es,e['speed'],elapsed,case['conflict_ego_s'],case['measured_target_arrival_s'],tuple(case['release_window_s']),case['minimum_trigger_speed_mps'])
                eb=mode=='target_calibration' or elapsed<case['ego_start_delay_s'];tb=release_time is None;reason='coast_reference'
                if mode=='reference':
                    if case['family']=='CUT':
                        s_target,_=target_on_ego.locate(t);gap=s_target-es-e['ex']-t['ex']
                        if ts>=case['cut']['nominal_approach_m']:
                            ego_speed=min(ego_speed,max(0.,t['speed']+.35*(gap-8.)))
                            eb=eb or gap<4.;reason='privileged_geometry_follow'
                    else:
                        not_clear=ts<case['conflict_target_s']+t['ex']+6.
                        if es>=case['reference_hold_ego_s'] and not_clear:eb=True
                        reason='privileged_geometry_wait_for_target_clear'
                ec,_,_,edone=ef.command(e,ego_speed,eb);tc,_,_,tdone=tf.command(t,target_speed,tb)
                ego.apply_control(carla.VehicleControl(**ec));target.apply_control(carla.VehicleControl(**tc))
                trigger_input_s=es;trigger_input_speed=e['speed']
                frame=world.tick();now=world.get_snapshot()
                if frame!=now.frame:raise RuntimeError('World tick/frame mismatch')
                e=state(ego,now);t=state(target,now);es,ee=ef.locate(e);ts,te=tf.locate(t)
                def lane(s):
                    wp=cached_map.get_waypoint(carla.Location(s['actor_x'],s['actor_y'],s['actor_z']))
                    return dict(road=wp.road_id,lane=wp.lane_id,is_junction=wp.is_junction)
                def surface(s):
                    points=[(s['x'],s['y'])]+corners(s)
                    return [cached_map.get_waypoint(carla.Location(x=x,y=y,z=s['actor_z']),project_to_road=False,lane_type=carla.LaneType.Driving) is not None for x,y in points]
                row=dict(online_contract_sha256=contract_sha,trigger_input_speed_mps=trigger_input_speed,trigger_input_ego_s=trigger_input_s,trigger_reason=trigger_reason,estimated_ego_arrival_s=eta,ego_surface=surface(e),target_surface=surface(t),release_time=release_time,target_released=release_time is not None,frame=frame,t=now.timestamp.elapsed_seconds,elapsed=now.timestamp.elapsed_seconds-start,ego=e,target=t,
                         ego_s=es,target_s=ts,ego_cross_track_m=ee,target_cross_track_m=te,
                         ego_lane=lane(e),target_lane=lane(t),ego_control=ec,target_control=tc,reference_rule=reason,
                         ego_speed_command=ego_speed,target_speed_command=target_speed,
                         ego_effective_speed_command=ef.effective_speed_command,target_effective_speed_command=tf.effective_speed_command,
                         controller_revision='r3_terminal_speed_cap',obb_overlap=overlap(e,t))
                rows.append(row);stream.write(json.dumps(row)+'\n');drain()
                if ee>3.5 or te>3.5:raise RuntimeError('Path tracking deviation exceeds 3.5m; no calibrated claim')
                if case['family']=='CUT' and mode=='reference':
                    projected,_=target_on_ego.locate(t)
                    terminal_follow_gap=projected-es-e['ex']-t['ex']
                    parked_follow=(ts>=tf.arc[-1]-1. and es>=case['cut']['merge_end_ego_s']+20.
                                   and e['speed']<.1 and t['speed']<.1 and terminal_follow_gap>=4.
                                   and not events and not any(x['obb_overlap'] for x in rows))
                    if not parked_follow:terminal_follow_since=None
                    elif terminal_follow_since is None:terminal_follow_since=elapsed
                    elif elapsed-terminal_follow_since>=10.:
                        termination='TERMINAL_SAFE_FOLLOW';break
                if events or row['obb_overlap']:
                    termination='CONTACT';break
                if mode=='target_calibration' and ts>=case['conflict_target_s']+10.:
                    termination='TARGET_CALIBRATION_COMPLETED';break
                if edone and tdone:
                    if end_seen is None:end_seen=elapsed
                    if elapsed-end_seen>=10.:termination='BOTH_PATHS_COMPLETED';break
        time.sleep(.1);drain()
    except Exception as exc:
        failure=repr(exc);(folder/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
        termination='EXECUTION_FAILURE'
    finally:
        for sensor in sensors:
            try:sensor.stop()
            except Exception as exc:errors.append('sensor stop: '+repr(exc))
        drain()
        cleanup_audit,cleanup_errors=cleanup(world,list(reversed(sensors))+list(reversed(actors)))
        errors.extend(cleanup_errors)
        report=dict(case_id=case['case_id'],mode=mode,frames=len(rows),failure=failure,cleanup_errors=errors,
                    cleanup_audit=cleanup_audit,
                    ego_centre_crossing_elapsed=next((r['elapsed'] for r in rows if r['ego_s']>=case['conflict_ego_s']),None),target_centre_crossing_elapsed=next((r['elapsed'] for r in rows if r['target_s']>=case['conflict_target_s']),None),release_time=release_time,termination=termination,terminal_follow_gap_m=terminal_follow_gap,
                    collision_callbacks=events,settle_collision_events=locals().get('settle_events',[]),
                    overlap_frames=[r['frame'] for r in rows if r['obb_overlap']],
                    ego_path_completed=bool(rows) and rows[-1]['ego_s']>=lengths(case['ego_path'])[-1]-1.,
                    target_path_completed=bool(rows) and rows[-1]['target_s']>=lengths(case['target_path'])[-1]-1.,
                    outside_ego_surface_frames=[r['frame'] for r in rows if not all(r['ego_surface'])],outside_target_surface_frames=[r['frame'] for r in rows if not all(r['target_surface'])],frame_gaps=sum(b['frame']!=a['frame']+1 or abs(b['t']-a['t']-.05)>.001 for a,b in zip(rows,rows[1:])),
                    scope='Engineering physical probes; reference uses current GT; no perception or information-constrained G1 validation',
                    G0_G1='NOT_APPROVED',formal_runs=0)
        (folder/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return report

