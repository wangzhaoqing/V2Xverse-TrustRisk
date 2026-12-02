"""Independently replay the only permitted origin reassociation."""

import hashlib
import json
import math

import carla
import numpy as np


CONTRACT = 'same_junction_published_origin_connector_v1'


def key(waypoint):
    return waypoint.road_id, waypoint.section_id, waypoint.lane_id


def axis(waypoint):
    vector = waypoint.transform.get_forward_vector()
    return np.array((vector.x, vector.y), dtype=float)


class ConnectorAudit:
    def __init__(self, folder, identity, independent):
        self.folder, self.identity, self.independent = folder, identity, independent
        self.geometry = None
        self.sources = None
        self.checked = 0

    def validate_sources(self):
        if self.sources is not None:
            return
        names = ('l2_field/junction_road.py', 'l2_field/connector_association.py', 'policy_manifest.json',
                 'navigation_route.json', 'Town05_geometry.xodr')
        data = {name: (self.folder/name).read_bytes() for name in names}
        signatures = {name: hashlib.sha256(value).hexdigest() for name,value in data.items()}
        require = self.independent._require
        require(all(self.identity['sha256'].get(name)==digest for name,digest in signatures.items()),
                'Origin connector source, route, or geometry omitted from staged identity')
        manifest = json.loads(data['policy_manifest.json'])
        document = json.loads(data['navigation_route.json'])
        require(manifest.get('origin_connector_contract')==CONTRACT
                and 'connector_association.py' in manifest['extra_modules']
                and document['accepted'] is True and document['map_sha256']==signatures['Town05_geometry.xodr'],
                'Origin connector is not bound to the fixed published route and map')
        self.sources = document, data['Town05_geometry.xodr'].decode(), signatures

    def _load(self):
        if self.geometry is not None:
            return
        self.validate_sources()
        document, text, signatures = self.sources
        self.geometry = self.independent._AuditRouteCorridor(document, text)
        self.road_map = carla.Map('Town05', text)
        self.source = dict(published_route_file_sha256=signatures['navigation_route.json'],
            route_world_array_sha256=self.independent._road_array_hash(self.geometry.route),
            public_map_sha256=signatures['Town05_geometry.xodr'],terminal_support_sha256=None)

    def rebuild(self, road, points, pose, result):
        proof = road.get('origin_connector_association')
        if proof is None:
            return result
        self._load()
        require = self.independent._require
        positions, directions = self.independent._road_samples(points, pose)
        location = carla.Location(x=float(positions[0,0]), y=float(positions[0,1]), z=float(pose['z']))
        heading = directions[0]
        if len(positions) == 1 or np.linalg.norm(positions[1]-positions[0]) <= 1e-4:
            # At a stopped origin the native path checker falls back to the
            # raw CARLA float32 forward axis, including its projected length.
            rotation = carla.Rotation(pitch=pose['pitch'], yaw=pose['yaw'], roll=pose['roll'])
            vector = carla.Transform(rotation=rotation).get_forward_vector()
            heading = np.array([vector.x, vector.y])
        raw = self.road_map.get_waypoint(location, project_to_road=False, lane_type=carla.LaneType.Driving)
        require(raw is not None and raw.is_junction and raw.lane_type==carla.LaneType.Driving,
                'Origin had no strict native Driving connector to reassociate')
        junction = raw.get_junction().id
        raw_dot = float(heading @ axis(raw))
        require(raw_dot < .25, 'A forward strict native lane was replaced')
        direct = {}
        for anchor in self.geometry.anchor_details:
            identity = anchor['road_id'], anchor['section_index'], anchor['lane_id']
            direct.setdefault(identity, []).append(anchor['s_m'])
        route = self.geometry.route[:,:2]
        segments = route[1:]-route[:-1]
        lengths = np.linalg.norm(segments, axis=1)
        units = segments / lengths[:,None]
        valid = {}
        projections = self.geometry.map.projections([location.x, location.y], sorted({k[0] for k in direct}))
        for item in projections:
            identity,station,height,yaw = item['key'],item['s'],item['z'],item['heading']
            if identity not in direct or abs(height-location.z)>.5:
                continue
            anchor_distance = min(abs(mark-station) for mark in direct[identity])
            heading_dot = float(heading @ np.array((math.cos(yaw), -math.sin(yaw))))
            if anchor_distance>1. or heading_dot<.5:
                continue
            waypoint = self.road_map.get_waypoint_xodr(identity[0],identity[2],station)
            if (waypoint is None or key(waypoint)!=identity or not waypoint.is_junction
                    or waypoint.get_junction().id!=junction or waypoint.lane_type!=carla.LaneType.Driving):
                continue
            center = waypoint.transform.location
            relative = [center.x,center.y]-route[:-1]
            offsets = np.sum(relative*units,axis=1).clip(0.,lengths)
            distances = np.linalg.norm(relative-offsets[:,None]*units,axis=1)
            index = int(np.argmin(distances))
            direction = float(heading @ axis(waypoint))
            tangent_dot = float(units[index] @ axis(waypoint))
            distance = float(distances[index])
            if distance>.25*waypoint.lane_width or min(direction,tangent_dot)<.5:
                continue
            valid.setdefault(identity, []).append(dict(lane=list(identity), station_m=station, road_height_m=height,
                anchor_distance_m=anchor_distance, lane_center_to_route_m=distance, route_tangent_dot=tangent_dot,
                direction_dot=direction, analytic_direction_dot=heading_dot))
        require(len(valid)==1, 'Published forward connector is missing or ambiguous')
        matched = min(next(iter(valid.values())),key=lambda row:(row['lane_center_to_route_m'],row['station_m']))
        expected = dict(contract=CONTRACT, sample=0, world_origin=[location.x,location.y,location.z],
            heading=heading.tolist(), junction=junction, raw_lane=list(key(raw)), raw_direction_dot=raw_dot,
            source=self.source, matched=matched)
        require(self.independent._proof_equal(proof,expected), 'Origin connector differs from the recomputed published lane')
        self.checked += 1
        return dict(result, origin_connector_rebuilt=expected)

    def reconcile(self, road, original, rebuilt, adapter):
        source = rebuilt.get('origin_connector_rebuilt')
        if source is None or not road['ok'] or original['ok'] or original['reason']!='opposes_lane_direction':
            return None
        valid = (original['sample']==0 and tuple(original['lane'])==tuple(source['raw_lane'])
                 and abs(original['dot']-source['raw_direction_dot'])<=1e-8
                 and adapter and adapter['source_identity_rebuilt'] is True and adapter['context_restored'] is True
                 and adapter['guard_map_is_validator_map'] is True
                 and road['samples']==rebuilt['path_samples'] and road['samples']>0
                 and road['reason'] in ('sampled_driving_and_boundaries','sampled_public_route_and_junction_driving_union'))
        self.independent._require(valid, 'Origin connector failed to preserve the complete native road check')
        return 'verified_published_origin_connector'
