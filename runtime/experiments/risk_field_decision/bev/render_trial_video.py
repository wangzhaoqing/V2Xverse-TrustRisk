"""Export a synchronized CARLA/BEV MP4 from a completed native trial's logs."""
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import re
import shutil
import subprocess
import sys

import carla
import numpy as np
from PIL import Image
import pygame

from .monitor import Monitor, capture

ROOT = Path(__file__).resolve().parents[3]
REPLAY_PORT = 41880
FPS = 20
LEAD_SECONDS = 4.5
RGB = (1152, 648)
BEV = (648, 648)
VIDEO = (RGB[0] + BEV[0], RGB[1])
FFMPEG_FALLBACK = (Path(sys.executable).parents[2] /
    'contfact/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux64-v4.2.2')


def rows(path):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def ffmpeg():
    return os.environ.get('V2X_VIDEO_FFMPEG') or shutil.which('ffmpeg') or str(FFMPEG_FALLBACK)


def transform(value):
    return carla.Transform(carla.Location(x=value['x'], y=value['y'], z=value['z']),
        carla.Rotation(pitch=value['pitch'], yaw=value['yaw'], roll=value['roll']))


def world_point(pose, right, forward):
    loc = pose.transform(carla.Location(x=float(forward), y=float(right)))
    return (loc.x, loc.y)


def terminal_native_record(folder):
    receipt = json.loads((folder/'evaluator_process.json').read_text())
    if receipt['status'] != 'EXITED' or receipt['returncode'] != 0:
        raise ValueError('The evaluator has no complete native terminal record')
    records = [r for path in Path(receipt['result_root']).rglob('results.json')
               for r in json.loads(path.read_text())['_checkpoint']['records']]
    if len(records) != 1:
        raise ValueError('Expected one native route result')
    return records[0]


@dataclass
class Trial:
    scenes: dict
    decisions: dict
    base_frame: int
    dt: float
    first_intervention: object
    first_l2: object
    first: int
    terminal: int
    recording: Path
    native: dict


def load_trial(folder):
    native = terminal_native_record(folder)
    scene_file, = folder.glob('M2_*_scene.jsonl')
    prefix = scene_file.name.replace('_scene.jsonl', '')
    scenes = {r['frame']: r for r in rows(scene_file)}
    clock = json.loads((folder/'carla_recording/clock.json').read_text())
    base, dt = clock['world_frame'], clock['dt']
    if abs(dt - 1/FPS) > 1e-7:
        raise ValueError('Recording has a different simulation clock')
    records = [p for p in (folder/'carla_recording').glob('*.log') if p.stat().st_size]
    recording, = records
    first_active = min(f for f, r in scenes.items() if not r['staging'])
    terminal = max(scenes)
    if not all(f in scenes for f in range(first_active, terminal+1)):
        raise ValueError('Native scene trace has missing frames')
    controls = {r['step']: r['frame'] for r in rows(folder/(prefix+'_applied_control.jsonl'))
                if r['provider'] == 'METHOD'}
    speed = {r['step']: r for r in rows(folder/(prefix+'_speed_audit.jsonl')) if r['ego_index'] == 0}
    poses = {r['context']['step']: r['context'] for r in rows(folder/(prefix+'_perception.jsonl'))}
    levels = {r['step']: r['risk_levels'][0] for r in rows(folder/(prefix+'_timing.jsonl'))
              if r.get('risk_levels')}
    fields = {}
    field_path = folder/'field_frames.jsonl'
    if field_path.is_file():
        # Stream the potentially large proofs, retaining only the observed display inputs.
        for row in rows(field_path):
            if row['step'] in controls and row['field_built'] and row['level'] == 2:
                fields[row['step']] = {k: row[k] for k in ('tracks','dt','horizon','gate')}
    decisions = {}
    for step, frame in controls.items():
        if frame < first_active or frame > terminal:
            continue
        control = speed[step]
        decision = control.get('decision')
        if decision is None or levels[step] != decision['level'] or poses[step]['frame'] != frame:
            raise ValueError('Controller, TrustRisk, and native world frame disagree at step {}'.format(step))
        actor = scenes[frame]['ego']
        pose = transform(actor['transform'])
        plan = [world_point(pose, right, -forward) for right, forward in control['input_waypoints']]
        packet = fields.get(step)
        if packet is not None:
            if decision['level'] != 2:
                raise ValueError('Risk field packet and applied TrustRisk level disagree')
            right, forward = pose.get_right_vector(), pose.get_forward_vector()
            packet.update(frame=frame, step=step, ego=actor['id'], selected=packet['gate']=='selected',
                origin=(pose.location.x, pose.location.y), basis=((right.x,forward.x),(right.y,forward.y)))
        decisions[frame] = dict(frame=frame, step=step, level=int(decision['level']),
            plan=plan, plan_end_frame=frame+round(len(plan)*decision['planner_dt']/dt), risk=packet)
    if not decisions:
        raise ValueError('No recorded applied TrustRisk decision in this trial')
    l2 = min((f for f,d in decisions.items() if d['level']==2), default=None)
    first_intervention = min((f for f,d in decisions.items() if d['level']>0), default=None)
    first = first_active if first_intervention is None else max(first_active, first_intervention-round(LEAD_SECONDS*FPS))
    return Trial(scenes, decisions, base, dt, first_intervention, l2, first, terminal, recording, native)


def key_targets(world, snapshot, ego_id, packet):
    if not packet or not packet['tracks']:
        return []
    collection = world.get_actors()
    actors_by_class = {1: collection.filter('walker.pedestrian.*'), 0: collection.filter('vehicle.*')}
    origin, basis = np.asarray(packet['origin']), np.asarray(packet['basis'])
    keys = set()
    for track in packet['tracks']:
        if track['source'] != 'fused' or track['confidence'] < .5:
            continue
        x, y = origin + basis.dot(np.asarray(track['xy'][0]))
        matches = []
        for actor in actors_by_class[1 if track['label']==1 else 0]:
            item = snapshot.find(actor.id)
            if item is None or actor.id == ego_id:
                continue
            pose = item.get_transform()
            center = pose.transform(actor.bounding_box.location)
            if actor.bounding_box.contains(carla.Location(x=x,y=y,z=center.z),pose):
                matches.append(actor.id)
        if len(matches) == 1:
            keys.add(matches[0])
    return sorted(keys)


def draw_frames(trial, world, filename, last):
    os.environ.pop('V2X_BEV_CAPTURE_DIR', None)
    monitor = Monitor(world)
    sensor, encoder = None, None
    camera_frames = Queue()
    bev_images = {}
    composed = Image.new('RGB', VIDEO)
    ego_error = target_error = 0.
    expected = trial.first
    latest, keys = None, []
    # The staging hook can teleport the newly spawned ego between recorder
    # updates. Only active driving should seed the visible trail.
    first_active = min(frame for frame, scene in trial.scenes.items() if not scene['staging'])
    start_warm = max(first_active, trial.first-4*FPS)
    offset = None
    fps_arg = str(FPS)
    try:
        encoder = subprocess.Popen([ffmpeg(),'-v','error','-nostdin','-y',
            '-f','rawvideo','-pixel_format','rgb24','-video_size','{}x{}'.format(*VIDEO),
            '-framerate',fps_arg,'-i','pipe:0','-an','-c:v','libx264','-preset','veryfast',
            '-crf','18','-threads','3','-pix_fmt','yuv420p','-movflags','+faststart',str(filename)],stdin=subprocess.PIPE)
        for tick in range(1, last-trial.base_frame+13):
            replay_frame = world.tick()
            offset = replay_frame-tick if offset is None else offset
            if replay_frame != offset+tick:
                raise RuntimeError('The dedicated replay world advanced outside this recorder')
            original = trial.base_frame+tick
            state = world.get_snapshot() if original >= start_warm else None
            ego_id = trial.scenes[trial.first]['ego']['id']
            if sensor is None and original >= trial.first-14:
                ego = world.get_actor(ego_id)
                if ego is not None and ego.attributes.get('role_name','').startswith('hero'):
                    bp = world.get_blueprint_library().find('sensor.camera.rgb')
                    bp.set_attribute('image_size_x',str(RGB[0]))
                    bp.set_attribute('image_size_y',str(RGB[1]))
                    bp.set_attribute('fov','88')
                    cam_pose = carla.Transform(carla.Location(x=-8.5, y=-.7, z=5.9),carla.Rotation(pitch=-23))
                    sensor = world.spawn_actor(bp,cam_pose,attach_to=ego,attachment_type=carla.AttachmentType.Rigid)
                    sensor.listen(camera_frames.put)
            if start_warm <= original <= last:
                row = trial.scenes[original]
                view = capture(world,state,ego_id)
                if view is None:
                    raise RuntimeError('Recorded ego actor missing in replay')
                ref = row['ego']['transform']
                err = math.hypot(view[3]-ref['x'], view[4]-ref['y'])
                ego_error = max(ego_error, err)
                if err > .006:
                    raise RuntimeError('Ego synchronization failed at frame {} by {:.4f} m'.format(original,err))
                if original >= trial.first:
                    target = row.get('target')
                    actor = state.find(target['id']) if target else None
                    if target and actor is not None:
                        loc = actor.get_transform().location
                        pos = target['transform']
                        target_error = max(target_error, math.hypot(loc.x-pos['x'],loc.y-pos['y']))
                    if target and (actor is None or target_error > .09):
                        raise RuntimeError('Target synchronization failed at frame {}'.format(original))
                decision = trial.decisions.get(original)
                if decision:
                    latest = decision
                    keys = key_targets(world,state,ego_id,latest['risk'])
                status = dict(level=latest['level'] if latest else None,
                    riskfield_enabled=True,
                    riskfield_active=bool(latest and latest['risk'] and
                        (original-latest['frame'])*trial.dt < .2-1e-6),
                    decision_step=latest['step'] if latest else None,
                    decision_frame=latest['frame'] if latest else None, speed_mps=row['ego']['speed'])
                plan = latest['plan'] if latest and original <= latest['plan_end_frame'] else []
                risk = latest['risk'] if latest and (original-latest['frame'])*trial.dt < .2-1e-6 else None
                monitor.draw((original,row['t'],*view[2:]),plan,keys if risk else [],risk,status)
                if original >= trial.first:
                    image = pygame.image.tostring(monitor.display,'RGB')
                    bev_images[original] = Image.frombytes('RGB',monitor.display.get_size(),image).resize(BEV,Image.LANCZOS)
            while True:
                try:
                    frame = camera_frames.get_nowait()
                except Empty:
                    break
                source = trial.base_frame+frame.frame-offset
                if not trial.first <= source <= last:
                    continue
                if source != expected or source not in bev_images:
                    raise RuntimeError('Unpaired or dropped source camera frame {}'.format(source))
                color = Image.frombytes('RGB',RGB,frame.raw_data,'raw','BGRX')
                composed.paste(color,(0,0))
                composed.paste(bev_images.pop(source),(RGB[0],0))
                encoder.stdin.write(composed.tobytes())
                expected += 1
            if expected == last+1:
                break
        if expected != last+1:
            raise RuntimeError('Replay ended before RGB frame {}'.format(expected))
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError('MP4 encoder exited unsuccessfully')
    finally:
        if encoder and encoder.poll() is None:
            encoder.terminate()
            encoder.wait()
        if sensor is not None:
            sensor.stop()
            sensor.destroy()
        monitor.close()
    return ego_error, target_error


def render(folder, output):
    trial = load_trial(folder)
    sys.path.insert(0, str(folder))  # Use each trial's frozen occupancy-field implementation.
    client = carla.Client('127.0.0.1',REPLAY_PORT)
    client.set_timeout(60)
    if client.get_server_version()!=client.get_client_version() or client.get_server_version()!='784d9b9f':
        raise RuntimeError('The project replay CARLA build differs')
    info = client.show_recorder_file_info(str(trial.recording),False)
    duration = re.search(r'Duration:\s*([0-9.]+) seconds',info)
    if duration is None:
        raise RuntimeError('Native recorder is unreadable')
    last = min(trial.terminal,trial.base_frame+round(float(duration[1])/trial.dt))
    if trial.terminal-last > 2 or trial.first+1 >= last:
        raise RuntimeError('Native recording does not cover this clip')
    world = client.load_world('Town05')
    cfg = world.get_settings()
    cfg.synchronous_mode = True
    cfg.fixed_delta_seconds = trial.dt
    cfg.no_rendering_mode = False
    world.apply_settings(cfg)
    temp = output.with_name(output.stem+'.rendering.mp4')
    output.parent.mkdir(parents=True,exist_ok=True)
    try:
        if not client.replay_file(str(trial.recording),0.,0.,0).startswith('Replaying File:'):
            raise RuntimeError('CARLA rejected its native recorder file')
        try:
            ego_error,target_error = draw_frames(trial,world,temp,last)
        finally:
            client.stop_replayer(False)
            world.tick()
        subprocess.run([ffmpeg(),'-v','error','-xerror','-threads','2','-i',str(temp),'-f','null','-'],check=True)
        temp.replace(output)
    finally:
        if temp.exists():
            temp.unlink()
    collisions = sum(len(v) for k,v in trial.native['infractions'].items() if k.startswith('collisions_'))
    total = last-trial.first+1
    receipt = dict(source=str(folder.relative_to(ROOT)), source_recording_sha256=digest(trial.recording),
        video_sha256=digest(output), video_fps=FPS, frames=total, duration_s=total/FPS,
        first_frame=trial.first, last_frame=last, terminal_frame=trial.terminal,
        first_l2_s=None if trial.first_l2 is None else (trial.first_l2-trial.first)/FPS,
        first_intervention_s=None if trial.first_intervention is None else (trial.first_intervention-trial.first)/FPS,
        native_status=trial.native['status'], native_route_pct=trial.native['scores']['score_route'],
        native_collision_events=collisions, maximum_ego_xy_error_m=ego_error, maximum_target_xy_error_m=target_error)
    check = output.with_suffix('.json')
    draft = check.with_suffix('.tmp')
    draft.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    draft.replace(check)
    print(output, total, 'verified frames', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    render(args.trial.resolve(),args.output.resolve())


if __name__ == '__main__':
    main()
