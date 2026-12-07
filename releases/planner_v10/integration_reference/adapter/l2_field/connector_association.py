"""Resolve a wrong-direction origin lookup to its unique published connector."""

import math

import numpy as np

from .route_corridor import MAX_HEIGHT_ERROR, MIN_DIRECTION_DOT


CONTRACT = 'same_junction_published_origin_connector_v1'
RAW_DIRECTION_MINIMUM = .25
MAX_ANCHOR_DISTANCE_M = 1.
MAX_CENTER_WIDTH_FRACTION = .25


def lane_key(waypoint):
    return waypoint.road_id, waypoint.section_id, waypoint.lane_id


def forward(waypoint):
    vector = waypoint.transform.get_forward_vector()
    return np.array([vector.x, vector.y])


class ConnectorAssociation:
    def __init__(self, corridor, world_route):
        points = np.array([(item['x'], item['y']) for item in world_route], dtype=float)
        changes = np.diff(points, axis=0)
        lengths = np.linalg.norm(changes, axis=1)
        keep = lengths > 1e-8
        self.starts = points[:-1][keep]
        self.changes = changes[keep]
        self.lengths = lengths[keep]
        self.corridor = corridor
        self.anchors = {}
        for item in corridor.context['topology']['anchors']:
            key = item['road_id'], item['section_index'], item['lane_id']
            self.anchors.setdefault(key, []).append(item['s_m'])
        self.cache_key = None
        self.candidates = ()

    def _at_pose(self, road_map, location, junction):
        position = np.array([[location.x, location.y]])
        options = {}
        for road in self.corridor.roads:
            for key, _, stations, _, heights, yaws in road.intersections(position, self.anchors):
                for station, height, yaw in zip(stations, heights, yaws):
                    anchor_gap = min(abs(station-mark) for mark in self.anchors[key])
                    if abs(height-location.z) > MAX_HEIGHT_ERROR or anchor_gap > MAX_ANCHOR_DISTANCE_M:
                        continue
                    waypoint = road_map.get_waypoint_xodr(key[0], key[2], float(station))
                    if (waypoint is None or lane_key(waypoint) != key or not waypoint.is_junction
                            or waypoint.get_junction().id != junction or str(waypoint.lane_type) != 'Driving'):
                        continue
                    center = waypoint.transform.location
                    relative = np.array([center.x, center.y]) - self.starts
                    u = np.clip(np.sum(self.changes*relative, axis=1)/self.lengths**2, 0., 1.)
                    distances = np.linalg.norm(relative-u[:, None]*self.changes, axis=1)
                    nearest = int(np.argmin(distances))
                    distance = float(distances[nearest])
                    axis = forward(waypoint)
                    tangent = self.changes[nearest]/self.lengths[nearest]
                    alignment = float(tangent @ axis)
                    if (distance > MAX_CENTER_WIDTH_FRACTION*waypoint.lane_width
                            or alignment < MIN_DIRECTION_DOT):
                        continue
                    detail = dict(lane=list(key), station_m=float(station), road_height_m=float(height),
                        anchor_distance_m=float(anchor_gap), lane_center_to_route_m=distance,
                        route_tangent_dot=alignment)
                    options.setdefault(key, []).append((waypoint, axis,
                        np.array([math.cos(yaw), -math.sin(yaw)]), detail))
        return options

    def resolve(self, road_map, location, heading, raw):
        """Keep the strict lookup unless the exact origin has one matching lane."""
        if raw is None or not raw.is_junction or str(raw.lane_type) != 'Driving':
            return None
        heading = np.asarray(heading, dtype=float)
        raw_dot = float(heading @ forward(raw))
        if raw_dot >= RAW_DIRECTION_MINIMUM:
            return None
        junction = raw.get_junction().id
        key = road_map, location.x, location.y, location.z, junction
        if key != self.cache_key:
            self.candidates = self._at_pose(road_map, location, junction)
            self.cache_key = key
        support = {}
        for identity, options in self.candidates.items():
            for waypoint, axis, analytic_axis, detail in options:
                direction = float(heading @ axis)
                analytic = float(heading @ analytic_axis)
                if min(direction, analytic) >= MIN_DIRECTION_DOT:
                    support.setdefault(identity, []).append((waypoint, dict(detail,
                        direction_dot=direction, analytic_direction_dot=analytic)))
        if len(support) != 1:
            return None
        waypoint, detail = min(next(iter(support.values())),
            key=lambda item: (item[1]['lane_center_to_route_m'], item[1]['station_m']))
        proof = dict(contract=CONTRACT, sample=0, world_origin=[location.x, location.y, location.z],
            heading=heading.tolist(), junction=junction, raw_lane=list(lane_key(raw)), raw_direction_dot=raw_dot,
            source=self.corridor.context['source'], matched=detail)
        return waypoint, proof
