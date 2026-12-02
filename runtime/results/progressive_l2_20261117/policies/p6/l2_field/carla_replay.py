"""Replay a native recording on a dedicated CARLA server and synchronize the desktop field."""
import argparse
from bisect import bisect_right
import json
import math
from pathlib import Path
import tkinter as tk
import time

import carla
from desktop import Window


def records(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--port',type=int,default=41000)
    parser.add_argument('--step',type=int,help='Start at a recorded decision step')
    parser.add_argument('--paused',action='store_true',help='Hold the selected frame for inspection or a screenshot')
    parser.add_argument('--forecast-time', type=float, default=0., metavar='SECONDS',
                        help='Initial forecast slice shown alongside the CARLA recording')
    args=parser.parse_args()
    if not math.isfinite(args.forecast_time) or args.forecast_time < 0:
        parser.error('Forecast time must be a non-negative finite value')
    directory=args.directory.resolve()
    recording=directory/'carla_recording'
    files=list(recording.glob('*.log'))
    if len(files)!=1 or not (recording/'clock.json').is_file():
        parser.error('This run has no complete native CARLA recording and clock')
    clock=json.loads((recording/'clock.json').read_text())
    dt=clock['dt']
    if not 0 < dt <= .2:
        parser.error('Invalid recorder clock')
    controls={r['step']:r['frame'] for r in records(next(directory.glob('*_applied_control.jsonl')))}
    decisions=records(directory/'field_frames.jsonl')
    frames=[controls[r['step']] for r in decisions]
    scene=records(next(directory.glob('*_scene.jsonl')))
    scene_frames=[r['frame'] for r in scene]
    start=2
    if args.step is not None:
        if args.step not in controls:
            parser.error('Requested step is absent from this run')
        start=controls[args.step]-clock['world_frame']
    start=max(2,start)
    end=scene_frames[-1]-clock['world_frame']
    client=carla.Client('127.0.0.1',args.port)
    client.set_timeout(20)
    world=client.get_world()
    if any(a.type_id.startswith(('vehicle.','walker.','sensor.')) for a in world.get_actors()):
        parser.error('Use an empty dedicated CARLA world')
    if world.get_map().name.split('/')[-1]!='Town05':
        world=client.load_world('Town05')
    saved=world.get_settings()
    root=tk.Tk()
    view=Window(root,directory,replay=True,seconds=args.forecast_time)
    cursor=[start]
    def show():
        frame=clock['world_frame']+cursor[0]
        idx=bisect_right(frames,frame)-1
        if idx>=0:
            view.draw(str(idx))
        else:
            view.clear()
        j=max(0,bisect_right(scene_frames,frame)-1)
        pose=scene[j]['ego']
        yaw=math.radians(pose['yaw'])
        camera=carla.Location(x=pose['x']-8*math.cos(yaw),y=pose['y']-8*math.sin(yaw),z=pose['z']+5)
        world.get_spectator().set_transform(carla.Transform(camera,carla.Rotation(pitch=-20,yaw=pose['yaw'])))
    def tick():
        before=time.monotonic()
        if cursor[0]<end:
            world.tick()
            cursor[0]+=1
            show()
            root.after(max(1,int(1000*(dt-time.monotonic()+before))),tick)
    config=world.get_settings()
    config.synchronous_mode=True
    config.fixed_delta_seconds=dt
    try:
        world.apply_settings(config)
        msg=client.replay_file(str(files[0]),(start-2)*dt,0.,0)
        if 'not found' in msg.lower() or 'error' in msg.lower():
            raise RuntimeError(msg)
        # First tick spawns actors, second tick applies the requested poses.
        world.tick()
        world.tick()
        show()
        if not args.paused:
            root.after(max(1,int(dt*1000)),tick)
        root.mainloop()
    finally:
        client.stop_replayer(False)
        world.apply_settings(saved)


if __name__=='__main__':
    main()
