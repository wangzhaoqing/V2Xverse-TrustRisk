"""Read-only, ego-up Pygame monitor. The scenario manager owns simulation time.

Map painter and nose-shaped actor silhouettes adapted from CARLA no_rendering_mode.py,
Copyright (c) 2019 Computer Vision Center (CVC), Universitat Autonoma de Barcelona, MIT.
"""
from collections import deque
import importlib.util
import json
import math
import os
from pathlib import Path

import carla
import pygame

from .risk_layer import RiskLayer


GROUND = (239, 241, 239)
ROAD = (215, 219, 220)
EGO = (40, 105, 196)
PLAN = (52, 174, 224)
TRAFFIC = (100, 111, 121)
KEY = (218, 115, 46)
SIZE = 624
PPM = 9


def load_painter():
    path = Path(__file__).with_name('official_painter.py')
    if not path.is_file():
        path = Path(__file__).resolve().parents[3]/'carla/PythonAPI/examples/no_rendering_mode.py'
    spec = importlib.util.spec_from_file_location('bev_official_painter', str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.COLOR_ALUMINIUM_4 = GROUND
    module.COLOR_ALUMINIUM_5 = ROAD
    module.COLOR_ALUMINIUM_3 = (229, 232, 228)
    module.COLOR_ALUMINIUM_2 = (252, 252, 250)
    return module


class RoadRaster:
    def __init__(self, world):
        road_map = world.get_map()
        locations = [wp.transform.location for wp in road_map.generate_waypoints(2)]
        xs = [p.x for p in locations]
        ys = [p.y for p in locations]
        self.origin = min(xs)-10, min(ys)-10
        # Limit whole-town memory; local view scale is independent of raster scale.
        self.scale = min(PPM, 6400/max(max(xs)-min(xs)+20, max(ys)-min(ys)+20))
        self.surface = pygame.Surface((math.ceil((max(xs)-min(xs)+20)*self.scale),
                                       math.ceil((max(ys)-min(ys)+20)*self.scale))).convert()
        painter = load_painter()
        self.show_connections = self.show_triggers = self.show_spawn_points = False
        painter.MapImage.draw_road_map(self, self.surface, world, road_map,
                                       lambda p:self.pixel(p.x,p.y),
                                       lambda width:int(width*self.scale))

    def pixel(self,x,y):
        return (round((x-self.origin[0])*self.scale), round((y-self.origin[1])*self.scale))


def silhouette(actor, pose):
    """Transform bbox-relative corners, including the CARLA bbox center and rotation."""
    box = actor.bounding_box
    length,width = box.extent.x,box.extent.y
    shoulder = length-min(.8,length*.7)
    corners = [(-length,-width),(shoulder,-width),(length,0),(shoulder,width),(-length,width)]
    points = [carla.Location(x=x,y=y) for x,y in corners]
    carla.Transform(box.location,box.rotation).transform(points)
    pose.transform(points)
    return [(p.x,p.y) for p in points]


def dashed(surface, points, color, scale, width=3):
    """Continuous dash phase in metres across the planner's discrete segments."""
    period = 1.65*scale
    drawn = .97*scale
    phase = 0.
    for a,b in zip(points,points[1:]):
        start,end = pygame.Vector2(a),pygame.Vector2(b)
        distance = start.distance_to(end)
        if distance < 1e-6:
            continue
        direction = (end-start)/distance
        pos = 0.
        while pos < distance-1e-6:
            on = phase < drawn
            step = min(distance-pos,(drawn if on else period)-phase)
            if on:
                pygame.draw.line(surface,color,start+direction*pos,start+direction*(pos+step),width)
            pos += step
            phase += step
            if phase >= period-1e-6:
                phase = 0.


def capture(world,snapshot,ego_id):
    hero = snapshot.find(ego_id)
    if hero is None:
        return None
    ego = hero.get_transform()
    actors = world.get_actors()
    bodies = []
    for actor in list(actors.filter('vehicle.*')) + list(actors.filter('walker.pedestrian.*')):
        item = snapshot.find(actor.id)
        if item is None:
            continue
        pose = item.get_transform()
        loc = pose.location
        if abs(loc.x-ego.location.x)<=75 and abs(loc.y-ego.location.y)<=75:
            bodies.append((actor.id,(loc.x,loc.y),silhouette(actor,pose)))
    return (snapshot.frame,snapshot.timestamp.elapsed_seconds,ego_id,ego.location.x,
            ego.location.y,ego.rotation.yaw,bodies)


class Monitor:
    def __init__(self,world):
        pygame.display.init()
        pygame.font.init()
        self.display = pygame.display.set_mode((SIZE,SIZE))
        pygame.display.set_caption('CARLA · BEV')
        self.display_driver = pygame.display.get_driver()
        self.font = pygame.font.Font(None,19)
        self.status_font = pygame.font.Font(None,24)
        self.roads = RoadRaster(world)
        self.world = world
        side = math.ceil(math.sqrt(2)*SIZE*self.roads.scale/PPM)+8
        self.tile = pygame.Surface((side,side)).convert()
        self.tracks = {}
        self.risk_layer = RiskLayer()
        self.last_frame = None
        self.closed = False
        capture_dir=os.environ.get('V2X_BEV_CAPTURE_DIR')
        self.capture_dir=Path(capture_dir) if capture_dir else None
        self.last_capture_time=-1e9
        self.capture_count=0
        self.risk_capture_count=0
        self.last_capture_yaw=None
        self.captured_selections=set()
        self.last_capture_level='unseen'
        if self.capture_dir:
            self.capture_dir.mkdir(parents=True,exist_ok=True)

    def close(self):
        if not self.closed:
            self.closed = True
            pygame.display.quit()

    def render(self,snapshot,ego_id,plan=(),key_ids=()):
        if not self.closed:
            state = capture(self.world,snapshot,ego_id)
            if state:
                self.draw(state,plan,key_ids)

    def draw(self,state,plan,key_ids,risk=None,status=None):
        frame,now,ego_id,x,y,yaw,actors = state
        if self.closed or self.last_frame==frame:
            return
        for event in pygame.event.get():
            if event.type==pygame.QUIT:
                self.close()
                return
        self.last_frame = frame
        center = self.roads.pixel(x,y)
        crop = self.tile.get_rect(center=center)
        self.tile.fill(GROUND)
        self.tile.blit(self.roads.surface,(0,0),crop)

        self.risk_layer.paint(self.tile,crop,self.roads,risk)

        def pixel(p):
            x,y = self.roads.pixel(*p)
            return x-crop.x,y-crop.y

        bodies = []
        visible = set()
        for actor_id,location,outline in actors:
            visible.add(actor_id)
            color = EGO if actor_id==ego_id else KEY if actor_id in key_ids else TRAFFIC
            history = self.tracks.setdefault(actor_id,deque())
            history.append((now,location))
            while history[0][0] < now-4:
                history.popleft()
            if len(history)>1:
                pygame.draw.lines(self.tile,color,False,[pixel(p) for _,p in history],2)
            bodies.append((color,[pixel(p) for p in outline]))
        for missing in self.tracks.keys()-visible:
            del self.tracks[missing]
        for color,poly in bodies:
            pygame.draw.polygon(self.tile,color,poly)
            pygame.draw.aalines(self.tile,(56,69,78),True,poly)
        future = [pixel(p) for p in plan]
        # Short low-speed horizons can lie inside the ego footprint. A white
        # keyline keeps the actual controller path visible without extending it.
        dashed(self.tile,future,(249,252,252),self.roads.scale,5)
        dashed(self.tile,future,PLAN,self.roads.scale,3)
        if future:
            pygame.draw.circle(self.tile,(249,252,252),future[-1],3)
            pygame.draw.circle(self.tile,PLAN,future[-1],2)
        # Map, world-space trails, plans and boxes have already been composited.
        # A single rotation sends the measured hero heading to screen up.
        rotated = pygame.transform.rotozoom(self.tile,yaw+90,PPM/self.roads.scale)
        self.display.blit(rotated,rotated.get_rect(center=(SIZE//2,SIZE//2)))
        # A fixed, compact annotation band stays legible on paper and in motion.
        # Level is the final applied TrustRisk decision, including L0/L1/L3;
        # speed is measured CARLA velocity, never the requested speed cap.
        pygame.draw.rect(self.display,(249,250,248),(0,0,SIZE,49))
        level=None if status is None else status['level']
        colors={0:(45,102,153),1:(142,111,30),2:(192,103,31),3:(184,55,55)}
        label='L{}'.format(level) if level is not None else '--'
        self.display.blit(self.status_font.render('TrustRisk',True,(39,52,62)),(13,6))
        self.display.blit(self.status_font.render(label,True,colors.get(level,(100,111,121))),(101,6))
        speed='--' if status is None else '{:.1f}'.format(3.6*status['speed_mps'])
        velocity=self.status_font.render('v  {} km/h'.format(speed),True,(39,52,62))
        self.display.blit(velocity,(SIZE-13-velocity.get_width(),6))
        header = self.font.render('BEV    /    {:06d}      {:.2f} s'.format(frame,now),True,(84,95,101))
        self.display.blit(header,(13,29))
        field_enabled = None if status is None else status.get('riskfield_enabled')
        field_active = False if status is None else status.get('riskfield_active',False)
        field_label = ('UNKNOWN' if field_enabled is None else
                       ('ON / ACTIVE' if field_active else 'ON / STANDBY') if field_enabled else 'OFF')
        field_text = self.font.render('RiskField: '+field_label,True,
            (192,103,31) if field_active else (39,52,62))
        self.display.blit(field_text,(SIZE-13-field_text.get_width(),29))
        temporal=None if status is None else status.get('temporal_state')
        if temporal and temporal.get('transition') in ('l2_clearance_observation','certified_stopped_l2_wait'):
            pygame.draw.rect(self.display,(249,250,248),(0,49,SIZE,24))
            text=('L2  /  CLEAR OBSERVATION  {:.1f} / {:.1f} s'.format(
                temporal['clear_seconds'],temporal['clear_required_seconds'])
                if temporal['transition']=='l2_clearance_observation' else 'L2  /  CERTIFIED STOP  /  REPLANNING')
            self.display.blit(self.font.render(text,True,(116,65,44)),(13,52))
        if status and status.get('ending_status'):
            pygame.draw.rect(self.display,(249,250,248),(0,49,SIZE,24))
            ending='END: '+status['ending_status']
            ending+=' | EVENT '+('VERIFIED' if status.get('interaction_complete') else 'UNFINISHED / UNVERIFIED')
            self.display.blit(self.font.render(ending,True,(116,65,44)),(13,52))
        pygame.draw.line(self.display,(45,56,65),(14,SIZE-17),(14+5*PPM,SIZE-17),2)
        self.display.blit(self.font.render('5 m',True,(39,52,62)),(15,SIZE-33))
        if risk is not None:
            self.risk_layer.legend(self.display,self.font,risk['horizon'])
        pygame.display.flip()
        if self.capture_dir:
            with (self.capture_dir/'bev_frames.jsonl').open('a') as log:
                log.write(json.dumps(dict(frame=frame,now=now,ego=ego_id,x=x,y=y,yaw=yaw,
                    display_driver=self.display_driver,
                    status=status,
                    field_step=None if risk is None else risk['step'],
                    field_frame=None if risk is None else risk['frame'],plan_points=len(plan)))+'\n')
        if self.last_capture_yaw is None:
            self.last_capture_yaw=yaw
        turned=abs((yaw-self.last_capture_yaw+180.)%360.-180.)>=12.
        selected=bool(risk and risk.get('selected') and risk['step'] not in self.captured_selections)
        level_changed=level!=self.last_capture_level
        if (self.capture_dir and self.capture_count<100 and (selected or level_changed or
                (now-self.last_capture_time>=.5 and (turned or (risk is not None and self.risk_capture_count<30))))):
            # Save the actual SDL surface and its exact world-space inputs.
            # This is opt-in evidence capture; it never advances simulation.
            stem=self.capture_dir/('bev_{:06d}'.format(frame))
            pygame.image.save(self.display,str(stem.with_suffix('.png')))
            stem.with_suffix('.json').write_text(json.dumps(dict(
                state=state,plan=plan,key_ids=key_ids,risk=risk,status=status,
                display_driver=self.display_driver),allow_nan=False))
            self.capture_count+=1
            self.risk_capture_count+=int(risk is not None)
            self.last_capture_time=now
            self.last_capture_yaw=yaw
            self.last_capture_level=level
            if selected:self.captured_selections.add(risk['step'])
