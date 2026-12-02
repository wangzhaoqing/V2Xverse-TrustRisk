"""Join native CARLA replay RGB and the archived P22 BEV decision on the same frame."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from queue import Queue
import re
import subprocess
import sys

import carla
import numpy as np
from PIL import Image
import pygame

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
FROZEN=ROOT/'results/progressive_l2_20261117/trials/p22'
FFMPEG=Path('/home/wangzhaoqing/miniconda3/envs/contfact/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux64-v4.2.2')
FPS=20
CAMERA_SIZE=(1152,648)
BEV_SIZE=(648,648)
FRAME_SIZE=(CAMERA_SIZE[0]+BEV_SIZE[0],CAMERA_SIZE[1])

DATA={
    ('GHO_Q09','C1'): ('01_GHO_Q09_C1_鬼探头让行', 4.5),
    ('R3A_F01','C0'): ('02_R3A_F01_C0_静止障碍绕行', 4.0),
}


def records(filename):
    with filename.open(encoding='utf-8') as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def digest(filename):
    with filename.open('rb') as file:
        return hashlib.sha256(file.read()).hexdigest()


def actor_pose(data):
    return carla.Transform(carla.Location(x=data['x'],y=data['y'],z=data['z']),
                           carla.Rotation(pitch=data['pitch'],yaw=data['yaw'],roll=data['roll']))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case')
    parser.add_argument('condition')
    parser.add_argument('--output-dir',type=Path,default=HERE)
    args=parser.parse_args()
    case,condition=args.case,args.condition
    stem,lead_seconds=DATA[(case,condition)]
    source=FROZEN/case/condition/'run'
    prefix='M2_'+condition
    measurement=json.loads((source/'measurement.json').read_text())
    assert measurement['route_pct']==100.0 and not any(measurement['collisions'].values())
    assert all(measurement['checks'].values())
    sys.path.insert(0,str(source))
    from bev.monitor import Monitor, capture
    os.environ.pop('V2X_BEV_CAPTURE_DIR',None)
    scenes={a['frame']:a for a in records(source/(prefix+'_scene.jsonl'))}
    observed={a['frame']:a for a in records(source/'bev_capture/bev_frames.jsonl')}
    clock=json.loads((source/'carla_recording/clock.json').read_text())
    assert abs(clock['dt']-1/FPS)<1e-7
    base=clock['world_frame']
    shared=scenes.keys() & observed.keys()
    first_l2=min(f for f in shared if observed[f]['status'] and observed[f]['status']['level']==2)
    first=first_l2-round(lead_seconds*FPS)
    terminal=max(shared)
    warmup=max(first-4*FPS,min(f for f in shared if observed[f]['status']))
    assert observed[first]['status']['level']==0
    recording=next((source/'carla_recording').glob('*.log'))
    client=carla.Client('127.0.0.1',41880)
    client.set_timeout(60)
    assert client.get_client_version()==client.get_server_version()=='784d9b9f'
    info=client.show_recorder_file_info(str(recording),False)
    match=re.search(r'Duration:\s*([0-9.]+) seconds',info)
    if match is None:
        raise RuntimeError(info[-300:])
    # The next simulator tick falls beyond the recorder duration.
    last=min(terminal,base+round(float(match[1])/clock['dt']))
    assert terminal-last<=2 and first<last
    assert all(f in shared and observed[f]['status'] for f in range(warmup,last+1))
    speed={r['step']:r for r in records(source/(prefix+'_speed_audit.jsonl'))}
    snapshots=[json.loads(f.read_text()) for f in (source/'bev_capture').glob('bev_*.json')]
    risk_by_step={r['risk']['step']:r for r in snapshots if r['risk']}
    recorded_waypoints={r['status']['decision_step']:r['plan'] for r in snapshots
                        if r['status'] and r['plan']}
    required_risks={observed[f]['field_step'] for f in range(warmup,last+1)}-{None}
    assert required_risks and required_risks.issubset(risk_by_step)
    plans={}
    for f in range(warmup,last+1):
        row=observed[f]
        if not row['plan_points']:
            continue
        status=row['status']; step=status['decision_step']
        if step in plans:
            continue
        pose=actor_pose(scenes[status['decision_frame']]['ego']['transform'])
        waypoints=speed[step]['input_waypoints']
        points=[]
        for right, negative_forward in waypoints:
            q=pose.transform(carla.Location(x=-float(negative_forward),y=float(right)))
            points.append((q.x,q.y))
        if step in recorded_waypoints:
            assert np.max(np.abs(np.asarray(points)-np.asarray(recorded_waypoints[step])))<1e-4
        plans[step]=points
    world=client.load_world('Town05')
    settings=world.get_settings()
    settings.synchronous_mode=True; settings.fixed_delta_seconds=.05; settings.no_rendering_mode=False
    world.apply_settings(settings)
    monitor=Monitor(world)
    res=client.replay_file(str(recording),0.,0.,0)
    if 'Replaying File:' not in res:
        raise RuntimeError(res)
    cam=None; encoder=None
    frames=Queue()
    rendered={}
    max_pose=0.
    max_target=0.
    count=0
    combined=Image.new('RGB',FRAME_SIZE)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    draft=args.output_dir/(stem+'.rendering.mp4')
    output=args.output_dir/(stem+'_CARLA和BEV.mp4')
    try:
        encoder=subprocess.Popen([str(FFMPEG),'-hide_banner','-loglevel','error','-y','-threads','4',
            '-f','rawvideo','-pixel_format','rgb24','-video_size','{}x{}'.format(*FRAME_SIZE),
            '-framerate',str(FPS),'-i','-',
            '-an','-c:v','libx264','-preset','veryfast','-crf','18','-threads','4','-pix_fmt','yuv420p',
            '-movflags','+faststart',str(draft)],stdin=subprocess.PIPE)
        expected=first
        replay_offset=None
        for tick in range(1,last-base+9):
            now=world.tick()
            if replay_offset is None:
                replay_offset=now-1
            assert now==replay_offset+tick
            old_frame=base+tick
            if tick==first-base-14:
                hero=world.get_actor(scenes[first]['ego']['id'])
                assert hero and hero.attributes['role_name'].startswith('hero')
                bp=world.get_blueprint_library().find('sensor.camera.rgb')
                bp.set_attribute('image_size_x',str(CAMERA_SIZE[0]))
                bp.set_attribute('image_size_y',str(CAMERA_SIZE[1]))
                bp.set_attribute('fov','88')
                relative=carla.Transform(carla.Location(x=-8.5,y=-.7,z=5.9),carla.Rotation(pitch=-23))
                cam=world.spawn_actor(bp,relative,attach_to=hero,attachment_type=carla.AttachmentType.Rigid)
                cam.listen(frames.put)
            if warmup<=old_frame<=last:
                row=observed[old_frame]
                actual=scenes[old_frame]
                ego_id=actual['ego']['id']
                view=capture(world,world.get_snapshot(),ego_id)
                assert view is not None
                status=row['status']
                assert status is not None and status['level'] in range(4)
                risk_step=row['field_step']
                risk=risk_by_step[risk_step]['risk'] if risk_step is not None else None
                focused=risk_by_step[risk_step]['key_ids'] if risk_step is not None else []
                plan=plans.get(status['decision_step'],()) if row['plan_points'] else ()
                assert len(plan)==row['plan_points']
                render_state=(old_frame,row['now'],ego_id,*view[3:])
                err=math.hypot(view[3]-row['x'],view[4]-row['y'])
                max_pose=max(err,max_pose)
                if err>.006:
                    raise RuntimeError('Replay ego pose mismatched source frame {} by {:.4f} m'.format(old_frame,err))
                if first<=old_frame:
                    target=world.get_snapshot().find(actual['target']['id'])
                    if target is None:
                        raise RuntimeError('Scripted target absent in replay')
                    pos=target.get_transform().location
                    ref=actual['target']['transform']
                    target_err=math.hypot(pos.x-ref['x'],pos.y-ref['y'])
                    max_target=max(max_target,target_err)
                    if target_err>.09:
                        raise RuntimeError('Replay target moved out of sync by {:.4f} m'.format(target_err))
                monitor.draw(render_state,plan,focused,risk,status)
                if first<=old_frame:
                    rgb=pygame.image.tostring(monitor.display,'RGB')
                    bev_img=Image.frombytes('RGB',monitor.display.get_size(),rgb).resize(BEV_SIZE,Image.LANCZOS)
                    rendered[old_frame]=bev_img
            while not frames.empty():
                frame=frames.get()
                original=base+frame.frame-replay_offset
                if not first<=original<=last:
                    continue
                assert original==expected, (original,expected)
                assert original in rendered
                bev_img=rendered.pop(original)
                rgb=Image.frombytes('RGB',(frame.width,frame.height),frame.raw_data,'raw','BGRX')
                combined.paste(rgb,(0,0))
                combined.paste(bev_img,(CAMERA_SIZE[0],0))
                encoder.stdin.write(combined.tobytes())
                count+=1;expected+=1
            if count and expected==last+1:
                break
            if tick%100==0:
                print(case,condition,'replay ticks',tick,'video frames',count,flush=True)
        assert expected==last+1 and count==last-first+1, (expected,last)
        encoder.stdin.close()
        if encoder.wait()!=0:
            raise RuntimeError('Video encoding failed')
        draft.replace(output)
        (args.output_dir/(stem+'_校验.json')).write_text(json.dumps(dict(
            archived_run=str(source.relative_to(ROOT)),carla_recording_sha256=digest(recording),
            replay_port=41880,original_start_frame=first,original_l2_frame=first_l2,
            original_terminal_frame=terminal,last_aligned_rgb_frame=last,simulator_fps=FPS,
            original_start_level=observed[first]['status']['level'],first_l2_in_video_s=(first_l2-first)/FPS,
            source_frames=count,video_duration_s=count/FPS,
            maximum_ego_xy_replay_error_m=max_pose,maximum_target_xy_replay_error_m=max_target,
            frames_linked_to_actual_bev=len(rendered)==0,verified_risk_steps=len(required_risks),
            native_route_completion_percent=measurement['route_pct'],native_collisions=measurement['collisions'],
            clips=dict(camera_crop=[0,0,*CAMERA_SIZE],bev_crop=[CAMERA_SIZE[0],0,*BEV_SIZE])),ensure_ascii=False,indent=2)+'\n')
        print('encoded',output,'frames',count,'max pose error',max_pose,max_target,flush=True)
    finally:
        if encoder and encoder.poll() is None:
            encoder.stdin.close()
            encoder.terminate();encoder.wait()
        if cam is not None:
            cam.stop();cam.destroy()
        monitor.close()
        client.stop_replayer(False)
        world.tick()


if __name__=='__main__':
    main()
