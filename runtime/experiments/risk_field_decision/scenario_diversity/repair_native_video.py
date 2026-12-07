"""Recover a new native trial's RGB using its recorder and exact saved BEV.

Only the dedicated replay world is ticked. Pose agreement is required on
every native frame; no fabricated or repeated camera frames are inserted.
"""
import json
import hashlib
import importlib
import math
import os
from pathlib import Path
from queue import Queue,Empty
import subprocess
import sys
import time

import carla
import numpy as np
import pygame

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from bev.monitor import Monitor, capture

FFMPEG=str(Path(sys.executable).parents[2]/'contfact/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux64-v4.2.2')
RGB=(1280,720)
BEV=(720,720)
OUTPUT=(2000,720)


def bind_trial_field(folder):
    """Render using this trial's exact field implementation, never a stale default."""
    expected=(Path(folder)/'l2_field/field.py').resolve()
    if not expected.is_file():
        raise RuntimeError('Missing native trial field renderer')
    sys.path.insert(0,str(Path(folder).resolve()))
    module=importlib.import_module('l2_field.field')
    if Path(module.__file__).resolve()!=expected:
        raise RuntimeError('A different trial field implementation is already loaded')
    return dict(source=str(expected),sha256=hashlib.sha256(expected.read_bytes()).hexdigest(),
                scope='same native field query for stored decision tracks')


def render(folder):
    field_renderer=bind_trial_field(folder)
    rows={}
    for line in (folder/'decision_hud.jsonl').open():
        row=json.loads(line)
        if row.get('scene') is not None:rows[row['frame']]=row
    first,last=min(rows),max(rows)
    first_driving=min(frame for frame,row in rows.items() if row.get('level') is not None or (row.get('trustrisk_enabled') is False and row.get('plan')))
    extra_world_frames = set(range(first,last+1)).difference(rows)
    if extra_world_frames:
        # A scenario-side world tick can fall between consecutive agent steps.
        # Never synthesize a missing decision or skip any native camera frame.
        with (folder/'world_tick_timing.jsonl').open() as stream:
            manager_frames = {json.loads(line)['frame'] for line in stream}
        for frame in extra_world_frames:
            before, after = rows.get(frame-1), rows.get(frame+1)
            if (frame in manager_frames or not before or not after
                    or after['step'] != before['step']+1
                    or not {frame-1,frame+1}.issubset(manager_frames)):
                raise RuntimeError('Unverified native decision gap at {}'.format(frame))

    clock=folder/'recording_clock.json'
    base=json.loads(clock.read_text())['world_frame'] if clock.exists() else first-1
    method=rows[first]['method'];ego_id=rows[first]['scene'][2]
    lifecycle = folder/'server_lifecycle.json'
    native_port = json.loads(lifecycle.read_text()).get('port') if lifecycle.is_file() else None
    result_path=folder/'result.json'
    native_result=json.loads(result_path.read_text()) if result_path.exists() else {}
    deadline=time.monotonic()+60
    while True:
        client=carla.Client('127.0.0.1',41880);client.set_timeout(3)
        try:client.get_world().get_map();break
        except RuntimeError:
            if time.monotonic()>deadline:raise
            time.sleep(1)
    client.set_timeout(90)
    world=client.load_world('Town05')
    settings=world.get_settings();settings.synchronous_mode=True;settings.fixed_delta_seconds=.05;settings.no_rendering_mode=False
    world.apply_settings(settings)
    recorder=next((folder/'carla_recording').glob('*.log'))
    client.set_replayer_ignore_hero(False)
    if not client.replay_file(str(recorder),0.,0.,0).startswith('Replaying File:'):
        raise RuntimeError('Replay rejected')
    monitor=Monitor(world)
    images=Queue();sensor=None;encoder=None;offset=None
    expected=first_driving;count=0;max_error=0.;black=[];white=[];pending={}
    temporary=folder/(method+'_CARLA和BEV.repairing.mp4')
    native_pose_updates=0
    terminal_capture_tick=None
    try:
        encoder=subprocess.Popen([FFMPEG,'-v','error','-nostdin','-y','-f','rawvideo',
            '-pixel_format','bgr24','-video_size','2000x720','-framerate','20','-i','pipe:0',
            '-an','-c:v','libx264','-preset','veryfast','-crf','16','-threads','2',
            '-pix_fmt','yuv420p','-movflags','+faststart',str(temporary)],stdin=subprocess.PIPE)
        for tick in range(1,last-base+13):
            original=base+tick
            frame=world.tick()
            offset=frame-tick if offset is None else offset
            if frame!=offset+tick:raise RuntimeError('Replay world has another tick owner')
            ego=world.get_actor(ego_id)
            if sensor is None and ego is not None:
                bp=world.get_blueprint_library().find('sensor.camera.rgb')
                for key,value in dict(image_size_x='1280',image_size_y='720',fov='105',enable_postprocess_effects='true',
                        motion_blur_intensity='0',lens_flare_intensity='0').items():
                    if not bp.has_attribute(key):continue
                    bp.set_attribute(key,value)
                sensor=world.spawn_actor(bp,carla.Transform(carla.Location(x=-8.5,y=-.7,z=5.9),carla.Rotation(pitch=-23)),attach_to=ego)
                sensor.listen(images.put)
            if original in extra_world_frames:
                replay_state = capture(world,world.get_snapshot(),ego_id)
                if replay_state is None:
                    raise RuntimeError('No replay ego on inter-decision tick')
                before, after = rows[original-1]['scene'], rows[original+1]['scene']
                state = (original, .5*(before[1]+after[1])) + replay_state[2:]
                monitor.draw(state,[],[],status=None)
                monitor.display.blit(monitor.font.render('BETWEEN AGENT STEPS',True,(70,75,80)),(13,51))
                import cv2
                bev = pygame.surfarray.array3d(monitor.display).transpose(1,0,2)
                pending[original] = cv2.resize(bev,BEV,interpolation=cv2.INTER_CUBIC)[:,:,::-1]
            if original in rows:
                row=rows[original]
                if original>=last-19:
                    row=dict(row,ending_status=native_result.get('native_status','UNKNOWN'),
                        interaction_complete=native_result.get('safe_complete_interaction',False))
                snapshot=world.get_snapshot();actor=snapshot.find(ego_id)
                if actor is None:raise RuntimeError('Native ego absent during replay')
                pose=actor.get_transform();ref=row['scene']
                error=math.hypot(pose.location.x-ref[3],pose.location.y-ref[4])
                if original==last and error>.006:
                    # CARLA releases physics at recorder EOF. Restore the
                    # actual terminal snapshot before rendering its camera
                    # frame; do not accept the extrapolated final pose.
                    client.stop_replayer(True)
                    for body in world.get_actors().filter('vehicle.*'):
                        body.set_simulate_physics(False)
                    for actor_id,xy,outline in ref[6]:
                        body=world.get_actor(actor_id)
                        if body is None:continue
                        transform=body.get_transform()
                        transform.location.x=float(xy[0]);transform.location.y=float(xy[1])
                        rear=np.mean(np.asarray(outline)[[0,4]],axis=0)
                        forward=np.asarray(outline)[2]-rear
                        transform.rotation.yaw=math.degrees(math.atan2(forward[1],forward[0]))-body.bounding_box.rotation.yaw
                        body.set_transform(transform)
                    pose.location.x=float(ref[3]);pose.location.y=float(ref[4]);pose.rotation.yaw=float(ref[5])
                    ego.set_transform(pose)
                    terminal_capture_tick=tick+1
                    native_pose_updates+=1
                elif error>.006:
                    raise RuntimeError('Replay/native ego frame mismatch {:.6f} at {}'.format(error,original))
                else:
                    max_error=max(max_error,error)
                monitor.draw(ref,row.get('plan',[]),[],risk=row.get('risk'),status=row)
                bev=pygame.surfarray.array3d(monitor.display).transpose(1,0,2)
                import cv2
                pending[original]=cv2.resize(bev,BEV,interpolation=cv2.INTER_CUBIC)[:,:,::-1]
            if terminal_capture_tick==tick:
                pose=world.get_snapshot().find(ego_id).get_transform();ref=rows[last]['scene']
                error=math.hypot(pose.location.x-ref[3],pose.location.y-ref[4])
                if error>.006:raise RuntimeError('Terminal snapshot reconstruction mismatch '+str(error))
                max_error=max(max_error,error)
            while True:
                try:image=images.get_nowait()
                except Empty:break
                source=base+image.frame-offset
                if terminal_capture_tick is not None:
                    if image.frame==offset+terminal_capture_tick-1:continue
                    if image.frame==offset+terminal_capture_tick:source=last
                if not first_driving<=source<=last:continue
                if source!=expected or source not in pending:raise RuntimeError('Missing replay camera pair '+str(source))
                rgb=np.frombuffer(image.raw_data,np.uint8).reshape(RGB[1],RGB[0],4)[:,:,:3]
                if float((rgb.max(axis=2)<12).mean())>.95:black.append(source)
                if float((rgb.min(axis=2)>245).mean())>.95:white.append(source)
                combined=np.hstack((rgb,pending.pop(source)))
                encoder.stdin.write(combined.tobytes())
                count+=1;expected+=1
                if count%20==0:
                    progress=dict(stage='HIGH_QUALITY_REPLAY',rendered_frames=count,expected_frames=last-first_driving+1,
                        first_frame=first_driving,last_frame=source,max_ego_position_error_m=max_error)
                    (folder/'video_render_progress.json').write_text(json.dumps(progress,indent=2)+'\n')
                    if count%100==0:
                        cv2.imwrite(str(folder/'高画质预览.jpg'),combined)
            if expected==last+1:break
        if expected!=last+1:raise RuntimeError('Incomplete repaired camera coverage '+str(expected))
        encoder.stdin.close()
        if encoder.wait(timeout=30)!=0:raise RuntimeError('H264 encoder failed')
        encoder=None
        if black or white:raise RuntimeError('Replayed camera has black/white sensor frames')
        subprocess.run([FFMPEG,'-v','error','-xerror','-threads','2','-i',str(temporary),'-f','null','-'],check=True)
        receipt=folder/'video_receipt.json'
        if receipt.exists() and not receipt.with_name('video_receipt.before_repair.json').exists():
            receipt.with_name('video_receipt.before_repair.json').write_bytes(receipt.read_bytes())
        temporary.replace(folder/(method+'_CARLA和BEV.mp4'))
        preview=folder/(method+'_低画质预览.mp4')
        if preview.exists():preview.unlink()
        receipt.write_text(json.dumps(dict(frames=count,error=None,method=method,renderer='native recorder RGB + exact native decision BEV',
            replay_port=41880,native_port=native_port,first_paired_frame=first_driving,last_paired_frame=last,
            inter_decision_world_frames=sorted(extra_world_frames),expected_decision_frames=sum(frame>=first_driving for frame in rows),coverage_verified=count==last-first_driving+1,
            initialization_frames_excluded=first_driving-first,
            presentation_quality='HIGH_720P_V1',resolution=list(OUTPUT),camera_width=RGB[0],
            termination_label=True,native_status=native_result.get('native_status'),
            interaction_complete=native_result.get('safe_complete_interaction',False),
            native_pose_updates=native_pose_updates,ego_pose_source='native recorder, terminal EOF extrapolation replaced with recorded native snapshot',
            max_ego_position_error_m=max_error,clock_source='recorded_before_sensor_setup' if clock.exists() else 'single_native_sensor_setup_tick_validated_by_all_poses',
            black_frames=black,white_frames=white,camera_postprocess=True,
            field_renderer=field_renderer),indent=2)+'\n')
        (folder/'video_quality.json').write_text(json.dumps(dict(decoded_frames=count,expected_frames=last-first_driving+1,
            coverage_verified=count==last-first_driving+1,
            passed=True,black_frames=[],white_frames=[],repaired_from_native_recorder=True),indent=2)+'\n')
        print('Recovered complete native video',folder,count,flush=True)
    finally:
        if encoder is not None and encoder.poll() is None:
            encoder.stdin.close()
            encoder.terminate()
            try:encoder.wait(timeout=5)
            except subprocess.TimeoutExpired:encoder.kill();encoder.wait()
        if sensor is not None:
            sensor.stop();sensor.destroy()
        monitor.close();client.stop_replayer(False);client.set_replayer_ignore_hero(False)


if __name__=='__main__':
    os.environ.setdefault('SDL_VIDEODRIVER','dummy')
    os.environ.setdefault('SDL_AUDIODRIVER','dummy')
    render(Path(sys.argv[1]).resolve())
