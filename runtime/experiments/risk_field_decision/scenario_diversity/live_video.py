"""Record camera and BEV pairs from identical native world frames."""
import json
import os
from pathlib import Path
from queue import Empty, Queue
import threading
import time
import signal
import sys
import subprocess
import shutil

import carla
import cv2
import numpy as np
import pygame

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bev.monitor import Monitor,capture
from bev.decision_hud import DecisionHud


class NativeVideo:
    def __init__(self,world,hero,folder,threaded=True):
        self.world,self.hero,self.folder = world,hero,Path(folder)
        self.frames = {}
        self.lock = threading.Lock()
        self.images = Queue()
        self.stop = threading.Event()
        self.error = None
        self.count = 0
        self.black_frames = []
        self.white_frames = []
        self.actor_cleanup_frame = None
        self.last_frame = None
        self.method = os.environ.get('DIVERSITY_METHOD','M2')
        self.high = os.environ.get('V2X_VIDEO_NATIVE_HQ') == '1'
        self.width, self.height = (1280,720) if self.high else (960,540)
        self.path = self.folder/(self.method+('_CARLA和BEV.mp4' if self.high else '_低画质预览.mp4'))
        self.writer = None
        self.hud = DecisionHud(self.folder/'decision_hud.jsonl')
        blueprint = world.get_blueprint_library().find('sensor.camera.rgb')
        blueprint.set_attribute('image_size_x',str(self.width))
        blueprint.set_attribute('image_size_y',str(self.height))
        blueprint.set_attribute('fov','105')
        blueprint.set_attribute('enable_postprocess_effects','true' if self.high else 'false')
        blueprint.set_attribute('sensor_tick','0.05')
        pose = carla.Transform(carla.Location(x=-8.5,y=-.7,z=5.9),carla.Rotation(pitch=-23))
        self.sensor = world.spawn_actor(blueprint,pose,attach_to=hero)
        self.tick_id = None
        self.thread = threading.Thread(target=self.compose,daemon=True) if threaded else None
        if self.thread is not None:
            self.thread.start()
        self.sensor.listen(self.images.put)

    def snapshot(self,snapshot):
        try:
            state = capture(self.world,snapshot,self.hero.id)
            if state is None:
                self.actor_cleanup_frame = snapshot.frame
                return
            actor = snapshot.find(self.hero.id)
            velocity = actor.get_velocity()
            with self.lock:
                self.frames[snapshot.frame] = state,float(np.linalg.norm([velocity.x,velocity.y,velocity.z]))
                while len(self.frames)>100:
                    self.frames.pop(min(self.frames))
        except RuntimeError:
            pass

    def compose(self):
        os.environ.setdefault('SDL_VIDEODRIVER','dummy')
        monitor = None
        try:
            monitor = Monitor(self.world)
            encoder = (os.environ.get('V2X_VIDEO_FFMPEG') or shutil.which('ffmpeg') or
                str(Path(sys.executable).parents[2]/'contfact/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux64-v4.2.2'))
            self.writer = subprocess.Popen([encoder,'-v','error','-nostdin','-y',
                '-f','rawvideo','-pixel_format','bgr24','-video_size',str(self.width+self.height)+'x'+str(self.height),
                '-framerate','20','-i','pipe:0','-an','-c:v','libx264',
                '-preset','veryfast','-crf','18','-threads','2','-pix_fmt','yuv420p',
                '-movflags','+faststart',str(self.path)],stdin=subprocess.PIPE)
            trace = self.folder/'video_frames.jsonl'
            with trace.open('w') as out:
                while not self.stop.is_set() or not self.images.empty():
                    try:
                        image = self.images.get(timeout=.2)
                    except Empty:
                        continue
                    status = None
                    # A valid L2 search can take longer than a fixed UI timeout.
                    # Wait for the finalized same-frame result; a later result
                    # proves an internal gap, while shutdown bounds the tail.
                    while True:
                        status = self.hud.get(image.frame)
                        if (status is not None or self.stop.is_set() or
                                max(self.hud.records or {0:None})>image.frame):
                            break
                        time.sleep(.02)
                    if status is None or status.get('scene') is None:
                        if self.last_frame is None or (self.stop.is_set() and image.frame>max(self.hud.records or {0:None})):
                            continue
                        raise RuntimeError('Camera frame lacks finalized decision/scene '+str(image.frame))
                    state = status['scene']
                    speed = status['speed_mps']
                    status = dict(status,speed_mps=speed)
                    status.setdefault('level',None)
                    status.setdefault('riskfield_enabled',False)
                    status.setdefault('riskfield_active',False)
                    monitor.draw(state,status.get('plan',[]),[],risk=status.get('risk'),status=status)
                    bev = pygame.surfarray.array3d(monitor.display).transpose(1,0,2)
                    bev = cv2.resize(bev,(self.height,self.height))
                    rgb = np.frombuffer(image.raw_data,np.uint8).reshape(self.height,self.width,4)[:,:,:3]
                    if float((rgb.max(axis=2)<12).mean())>.95:
                        self.black_frames.append(image.frame)
                    if float((rgb.min(axis=2)>245).mean())>.95:
                        self.white_frames.append(image.frame)
                    self.writer.stdin.write(np.hstack((rgb,bev[:,:,::-1])).tobytes())
                    self.count += 1
                    self.last_frame = image.frame
                    out.write(json.dumps(dict(camera_frame=image.frame,bev_frame=state[0],
                        speed_mps=speed,decision=status))+'\n')
        except Exception as error:
            self.error = repr(error)
            print('Video error',self.error,flush=True)
        finally:
            if self.writer is not None:
                self.writer.stdin.close()
                if self.writer.wait()!=0:
                    self.error = self.error or 'H.264 encoder failed'
            if monitor is not None:
                monitor.close()

    def close(self):
        if self.tick_id is not None:
            self.world.remove_on_tick(self.tick_id)
        try:
            self.sensor.stop()
            self.sensor.destroy()
        except RuntimeError:
            pass
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=15)
        (self.folder/'video_receipt.json').write_text(json.dumps(dict(frames=self.count,error=self.error,
            last_paired_frame=self.last_frame,actor_cleanup_frame=self.actor_cleanup_frame,
            method=self.method,renderer='same-frame CARLA RGB + finalized decision BEV',
            video_file=self.path.name,presentation_quality='HIGH_720P_NATIVE' if self.high else 'LIVE_PREVIEW',
            black_frames=self.black_frames,white_frames=self.white_frames,
            camera_postprocess=self.high,native_port=int(os.environ.get('PORT','31200'))),indent=2)+'\n')


if __name__=='__main__':
    client = carla.Client('127.0.0.1',int(os.environ.get('PORT','31200')))
    client.set_timeout(30)
    world = client.get_world()
    hero = world.get_actor(int(sys.argv[1]))
    video = NativeVideo(world,hero,Path(sys.argv[2]),threaded=False)
    signal.signal(signal.SIGTERM,lambda *_:video.stop.set())
    try:
        video.compose()
    finally:
        video.close()
