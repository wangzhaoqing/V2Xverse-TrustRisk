"""Display-only road geometry and telemetry in the decision's ego coordinate frame."""
from collections import defaultdict
import json

import numpy as np


def ego_xy(points, pose):
    yaw = np.deg2rad(pose['yaw'])
    rotation = [[-np.sin(yaw), np.cos(yaw)], [np.cos(yaw), np.sin(yaw)]]
    return (np.asarray(points) - [pose['x'], pose['y']]).dot(rotation)


class LocalRoads:
    """Cache short OpenDRIVE lane strips, including their actual marked boundaries."""
    def __init__(self, path):
        import carla
        road_map = carla.Map(path.stem, path.read_text())
        lanes = defaultdict(list)
        samples = road_map.generate_waypoints(1.0)
        for entry, exit_point in road_map.get_topology():
            samples.extend((entry, exit_point))
        for wp in samples:
            lanes[wp.road_id, wp.section_id, wp.lane_id].append(wp)
        polygons, lines, heights, line_heights = [], [], [], []
        for points in lanes.values():
            previous = None
            for wp in sorted(points, key=lambda w: w.s):
                tr = wp.transform
                right = tr.get_right_vector()
                center = np.array([tr.location.x, tr.location.y])
                half = np.array([right.x, right.y]) * wp.lane_width / 2
                edges = np.array([center-half, center+half])
                marks = (str(wp.left_lane_marking.type), str(wp.right_lane_marking.type))
                if previous is not None:
                    old, station, old_marks = previous
                    if 1e-5 < wp.s - station <= 1.6 and np.linalg.norm(edges-old, axis=1).max() < 4:
                        polygons.append([old[0], edges[0], edges[1], old[1]])
                        heights.append(tr.location.z)
                        for side, mark in enumerate(old_marks):
                            # Anchor the dashes to lane station so they stay still during motion.
                            gap = 'broken' in mark.lower() and int(station / 2) % 2 == 0
                            if mark.lower() not in ('none', 'other') and not gap:
                                lines.append([old[side], edges[side]])
                                line_heights.append(tr.location.z)
                previous = edges, wp.s, marks
        self.polygons = np.asarray(polygons).reshape(-1, 4, 2)
        self.center = self.polygons.mean(axis=1)
        self.z = np.asarray(heights)
        self.lines = np.asarray(lines).reshape(-1, 2, 2)
        self.line_centers = self.lines.mean(axis=1)
        self.line_heights = np.asarray(line_heights)

    def at(self, pose):
        center = np.array([pose['x'], pose['y']])
        near = np.max(np.abs(self.center-center), axis=1) < 28
        near &= np.abs(self.z-pose['z']) < 3
        lines = np.max(np.abs(self.line_centers-center), axis=1) < 28
        lines &= np.abs(self.line_heights-pose['z']) < 3
        return ego_xy(self.polygons[near], pose), ego_xy(self.lines[lines], pose)


class StepStream:
    def __init__(self, directory, pattern, extract):
        self.directory, self.pattern, self.extract = directory, pattern, extract
        self.offset = 0
        self.data = {}

    def refresh(self):
        path = next(self.directory.glob(self.pattern), None)
        if path is None:
            return
        with path.open('rb') as stream:
            stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b'\n'):
                    break
                key, value = self.extract(json.loads(line))
                self.data[key] = value
                self.offset += len(line)


class SceneContext:
    def __init__(self, directory):
        self.directory = directory
        self.roads = None
        self.map_attempted = False
        self.poses = StepStream(directory, '*_perception.jsonl', lambda r: (
            r['context']['step'], (r['context'].get('ego_pose'), r['context'].get('frame'))))
        self.actors = StepStream(directory, '*_scene.jsonl', self.actor_record)
        self.rsu = None

    @staticmethod
    def actor_record(row):
        actors = {}
        for role in ('ego', 'target', 'blocker', 'occluder'):
            actor = row.get(role)
            if not isinstance(actor, dict) or not all(k in actor for k in ('x','y','ex','ey','yaw')):
                continue
            yaw = np.deg2rad(actor['yaw'])
            fwd = np.array([np.cos(yaw), np.sin(yaw)]) * actor['ex']
            right = np.array([-np.sin(yaw), np.cos(yaw)]) * actor['ey']
            center = np.array([actor['x'],actor['y']])
            corners = np.array([center+f*fwd+r*right for f,r in ((-1,-1),(1,-1),(1,1),(-1,1))])
            actors[role] = (actor.get('type_id',''), corners)
        return row['frame'], actors

    def read(self, step):
        if not self.map_attempted:
            path = next(self.directory.glob('*.xodr'), None)
            if path:
                self.map_attempted = True
                try:
                    self.roads = LocalRoads(path)
                except (ImportError, RuntimeError, ValueError, OSError):
                    pass
        if self.rsu is None:
            fixed = next(self.directory.glob('*_fixed_rsu.json'), None)
            if fixed:
                try:
                    position = json.loads(fixed.read_text()).get('fixed_position')
                except json.JSONDecodeError:
                    position = None
                if position:
                    self.rsu = [position['x'],position['y']]
        self.poses.refresh()
        self.actors.refresh()
        pose, frame = self.poses.data.get(step, (None, None))
        roads = self.roads.at(pose) if self.roads and pose else None
        actors = {role:(kind,ego_xy(box,pose)) for role,(kind,box) in
                  self.actors.data.get(frame,{}).items()} if pose else {}
        rsu = ego_xy(self.rsu,pose) if self.rsu is not None and pose else None
        return roads, actors, rsu
