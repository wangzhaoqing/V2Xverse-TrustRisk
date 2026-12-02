"""Physical delayed reference; no torch/model or tested method is imported."""
import argparse,hashlib,json,math,os,time,traceback
from pathlib import Path
from motion import Follower
from ego_tracking import EgoFollower
from qualification import reference_action
from cut_reference import tail_anchor,continued_progress
from scene_geometry import trans
from startup import commit_spawned_actors
from reference_surface import capture
from protocol import phase,compare

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,v):Path(p).write_text(json.dumps(v,indent=2),encoding='utf8')

def main():
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=41000);a=p.parse_args()
    here=Path(__file__).resolve().parent;job=read(here/'RISK_JOB.json');case=read(here/'site.json')
    source=Path(job['source_scene']);controls=Path(job['source_controls'])
    for f,key in [(source,'source_scene_sha256'),(controls,'source_controls_sha256')]:
        if hashlib.sha256(f.read_bytes()).hexdigest()!=job[key]:raise ValueError('Source timing/control evidence changed')
    original_rows=[json.loads(x) for x in source.read_text(encoding='utf8').splitlines() if x.strip()]
    original_controls={r['frame']:r for r in [json.loads(x) for x in controls.read_text(encoding='utf8').splitlines() if x.strip()]}
    if case!=read(source.parent/'site.json'):raise ValueError('Reference scenario differs from its source timing evidence')
    import carla
    from gho_scene import Scene,PilotEnd
    c=carla.Client('127.0.0.1',a.port);c.set_timeout(60.);world=c.get_world()
    if c.get_server_version()!='784d9b9f' or c.get_client_version()!=c.get_server_version():raise RuntimeError('CARLA identity mismatch')
    if any(x.type_id.startswith(('vehicle.','walker.','sensor.','controller.')) for x in world.get_actors()):raise RuntimeError('Occupied world')
    if hashlib.sha256(world.get_map().to_opendrive().encode()).hexdigest()!=case['opendrive_sha256']:raise RuntimeError('Map identity mismatch')
    settings=world.get_settings()
    if settings.synchronous_mode:raise RuntimeError('Existing tick owner')
    ego=None;scene=None;errors=[];restore=[];rows=[];terminal='TIME_LIMIT';prefix=[];applied=None;tail=None
    os.environ['TRUSTRISK_RSU_TRACE']=str(here/'PHY_timing.jsonl');os.environ['TRUSTRISK_METHOD_LABEL']='INDEPENDENT_RESPONSE_DELAY_REFERENCE'
    try:
        active=world.get_settings();active.synchronous_mode=True;active.fixed_delta_seconds=.05;world.apply_settings(active)
        ego=world.try_spawn_actor(world.get_blueprint_library().find(case['ego_blueprint']),trans(carla,case['ego_path'][0],.35))
        if ego is None:raise RuntimeError('Ego spawn failed')
        ego.apply_control(carla.VehicleControl(brake=1.));scene=Scene(world,ego)
        commit=commit_spawned_actors(world,[ego,scene.target,scene.occluder]);write(here/'startup_commit.json',commit)
        if not commit['success']:raise RuntimeError('Actor commit failed')
        driver=(EgoFollower if case['family']=='RTV' else Follower)(case['ego_path'])
        projector=Follower(case['ego_path']);anchor=tail_anchor(case) if case['family']=='CUT' else None
        with (here/'frames.jsonl').open('x') as stream:
            for i in range(3000):
                scene.tick();r=dict(scene.last_row);staging=r['staging']
                speed=case['ego_speed_mps'];turn=case.get('turn_range_s')
                if turn and turn[0]<=r['ego_s']<=turn[1]:speed=case.get('turn_speed_mps',speed)
                current_phase=phase(staging,r['elapsed'],job['intervention']['elapsed'],job['extra_response_delay_s'])
                use=current_phase=='GT_REFERENCE'
                brake=staging;rule='NO_TARGET_INPUT_BEFORE_RESPONSE_RELEASE'
                if use:
                    if applied is None:applied=dict(frame=r['frame'],elapsed=r['elapsed'])
                    projector.index=min(range(len(case['ego_path'])-1),key=lambda k:(case['ego_path'][k]['x']-r['target']['x'])**2+(case['ego_path'][k]['y']-r['target']['y'])**2)
                    station,_=projector.locate(r['target'])
                    if anchor:station=continued_progress(anchor,r['target_s'],station)
                    speed,hold,rule=reference_action(case,dict(r,target_on_ego_s=station));brake=brake or hold
                command,_,_,_=driver.command(r['ego'],speed,brake)
                if current_phase=='RECORDED_PREFIX':
                    if i>=len(original_rows):raise RuntimeError('Reference prefix lacks source row')
                    old=original_rows[i];record=original_controls.get(old['frame'])
                    if not record:raise RuntimeError('Reference prefix lacks actual source control')
                    actual=record['returned_controls'][0]
                    command={k:actual[k] for k in ['throttle','brake','steer']}
                    if not staging:
                        comparison=compare(r,old);prefix.append(dict(frame=r['frame'],**comparison))
                        if not comparison['verified']:raise RuntimeError('Recorded-information-clock prefix mismatch')
                ego.apply_control(carla.VehicleControl(**command))
                if scene.ticks%4==0:capture(scene,r)
                r.update(issued_control=command,delayed_reference_released=use,reference_rule=rule)
                rows.append(r);stream.write(json.dumps(r)+'\n')
                if r['sampled_obb_overlap']:time.sleep(.1)  # Drain async callbacks; no world tick or control change.
                if not staging:
                    clearance=r['ego']['ey']+1. if case['family']=='GHO' else 6.
                    target_passed=r['target_s']>=case['conflict_target_s']+(0. if case['family']=='CUT' else r['target']['ex']+clearance)
                    clear=target_passed and r['ego_s']>=case['post_turn_gate_ego_s']
                    if clear:
                        if tail is None:tail=(r['t'],r['ego_s'])
                        if r['t']-tail[0]>=10.-1e-6 or r['ego_s']-tail[1]>=20.-1e-6:terminal='EVENT_AND_TAIL_COMPLETE';break
                    else:tail=None
                if world.get_snapshot().frame!=r['frame']:raise RuntimeError('Concurrent tick owner')
                world.tick()
    except PilotEnd:
        terminal=scene.terminal['reason']
    except Exception as exc:
        errors.append(repr(exc));terminal='EXECUTION_FAILURE';(here/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
    finally:
        time.sleep(.1)
        if scene:
            try:scene.close();restore.extend(read(here/'PHY_scene_end.json').get('cleanup_errors',[]))
            except Exception as exc:restore.append(repr(exc))
        if ego:
            try:ego.destroy()
            except Exception as exc:restore.append(repr(exc))
        try:
            world.tick()
            if any(x.type_id.startswith(('vehicle.','walker.','sensor.','controller.')) for x in world.get_actors()):restore.append('Residual actors')
            world.apply_settings(settings)
        except Exception as exc:restore.append(repr(exc))
        active_rows=[r for r in rows if not r['staging']]
        road_path=here/'PHY_road_occupancy.jsonl'
        road=[json.loads(x) for x in road_path.read_text().splitlines()] if road_path.exists() else []
        by={r['frame']:r for r in road}
        bad=[r['frame'] for r in active_rows if r['frame'] not in by or not by[r['frame']]['all_sampled_points_driving']]
        events=scene.events if scene else []
        pair=[e for e in events if scene and scene.target and ((e['role']=='ego' and e['other_id']==scene.target.id) or (e['role']=='target' and e['other_id']==ego.id))]
        known_frames={r['frame'] for r in rows}
        if scene and scene.terminal and set(scene.terminal.get('snapshot',{}))>={'ego','target'}:known_frames.add(scene.terminal['frame'])
        unmatched=[e['frame'] for e in events if e['frame'] not in known_frames]
        gaps=[b['frame'] for a,b in zip(rows,rows[1:]) if b['frame']!=a['frame']+1 or abs(b['t']-a['t']-.05)>.001]
        if unmatched or gaps:errors.append('Callback/frame/time evidence incomplete')
        contact=min((e['frame'] for e in pair),default=None)
        before_contact=[f for f in bad if contact is None or f<contact]
        overlap=[r['frame'] for r in active_rows if r['sampled_obb_overlap']]
        matched=bool(prefix) and not errors
        valid=not errors and not restore and bool(active_rows) and not terminal.startswith('INVALID_') and terminal!='TIME_LIMIT'
        clean=valid and matched and terminal=='EVENT_AND_TAIL_COMPLETE' and not events and not overlap and not bad
        nonpair_before=[e for e in events if e not in pair and (contact is None or e['frame']<=contact)]
        risk_contact=valid and matched and bool(pair) and not before_contact and not nonpair_before and applied is not None
        report=dict(version='FIXED_RESPONSE_LATENCY_REFERENCE_V1',candidate_id=case['candidate_id'],family=case['family'],
            execution_complete=valid,prefix_verified=matched,errors=errors,restoration_errors=restore,
            intervention_clock=job['intervention'],extra_response_delay_s=job['extra_response_delay_s'],first_delayed_reference_action=applied,
            prefix_samples=len(prefix),prefix_max_position_difference_m=max((r['position_delta_m'] for r in prefix),default=None),
            prefix_max_speed_difference_mps=max((r['speed_delta_mps'] for r in prefix),default=None),
            terminal=terminal,collision_callbacks=events,target_contact_callbacks=pair,
            sampled_overlap_frames=overlap,outside_driving_frames=bad,frames=len(rows),unmatched_collision_frames=unmatched,frame_or_time_gaps=gaps,
            risk_outcome='CLEAN_DELAYED_REFERENCE' if clean else 'TARGET_CONTACT_WITH_DELAYED_REFERENCE' if risk_contact else 'UNRESOLVED_DELAYED_REFERENCE',
            source_timing_scope='Recorded live-information C0 reference clock; prefix control/state validated; no new sensor/model or latest-safe-delay claim',
            model_runs=0,formal_qualified=False)
        write(here/'report.json',report)
    if errors or restore:raise SystemExit(2)

if __name__=='__main__':main()
