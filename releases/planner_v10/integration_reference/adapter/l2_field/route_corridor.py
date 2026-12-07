"""Sample the candidate's physical bodies against its fixed public-route lanes."""
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .road_horizon import array_sha256


CONTRACT = 'fixed_public_route_one_hop_body_corridor_v1'
TOLERANCE = 1e-8
MAX_HEIGHT_ERROR = .5
MIN_DIRECTION_DOT = .5


def _json_hash(value):
    data = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _polynomials(parent, path, offset_name):
    return sorted((float(e.attrib[offset_name]), tuple(float(e.get(c, '0')) for c in 'abcd'))
                  for e in parent.findall(path))


def _at(records, stations):
    result = np.zeros_like(stations)
    for start, (a, b, c, d) in records:
        active = stations >= start - 1e-10
        delta = stations[active] - start
        result[active] = a + b * delta + c * delta**2 + d * delta**3
    return result


class _Geometry:
    def __init__(self, node):
        self.start, self.x, self.y, angle, self.length = (
            float(node.attrib[name]) for name in ('s', 'x', 'y', 'hdg', 'length'))
        if len(node) != 1 or node[0].tag not in ('line', 'arc'):
            raise ValueError('Unsupported route-corridor OpenDRIVE geometry')
        self.curvature = float(node[0].attrib['curvature']) if node[0].tag == 'arc' else 0.
        if abs(self.curvature) * self.length >= math.pi:
            raise ValueError('Ambiguous route-corridor arc')
        self.heading = angle
        self.cos, self.sin = math.cos(angle), math.sin(angle)

    def project(self, points):
        # OpenDRIVE's positive y axis is opposite to CARLA's world y.
        dx, dy = points[:, 0] - self.x, -points[:, 1] - self.y
        k = self.curvature
        if abs(k) < 1e-14:
            distance = self.cos * dx + self.sin * dy
            lateral = self.cos * dy - self.sin * dx
        else:
            rx = points[:, 0] - (self.x - self.sin / k)
            ry = -points[:, 1] - (self.y + self.cos / k)
            turn = (np.arctan2(k * rx, -k * ry) - self.heading + math.pi) % (2. * math.pi) - math.pi
            distance = turn / k
            lateral = 1. / k - math.copysign(1., k) * np.hypot(rx, ry)
        hits = np.flatnonzero((distance >= -TOLERANCE) & (distance <= self.length + TOLERANCE))
        return (hits, self.start + np.clip(distance[hits], 0., self.length), lateral[hits],
                self.heading + k * distance[hits])


class _Road:
    def __init__(self, node):
        self.id = int(node.attrib['id'])
        self.geometries = [_Geometry(g) for g in node.findall('./planView/geometry')]
        self.elevations = _polynomials(node, './elevationProfile/elevation', 's')
        self.offsets = _polynomials(node, './lanes/laneOffset', 's')
        self.sections = []
        nodes = node.findall('./lanes/laneSection')
        starts = [float(s.attrib['s']) for s in nodes] + [float(node.attrib['length'])]
        if not self.geometries or not nodes or any(a >= b for a, b in zip(starts, starts[1:])):
            raise ValueError('Invalid route-corridor OpenDRIVE road or lane section')
        for index, section in enumerate(nodes):
            lanes = {}
            for lane in section.findall('./left/lane') + section.findall('./right/lane'):
                lane_id = int(lane.attrib['id'])
                widths = _polynomials(lane, 'width', 'sOffset')
                if not widths:
                    raise ValueError('Missing lane width in public OpenDRIVE')
                marks = sorted((float(m.attrib['sOffset']), m.get('type', '').lower(),
                                m.get('laneChange', '').lower()) for m in lane.findall('roadMark'))
                lanes[lane_id] = (lane.attrib['type'], widths, marks)
            self.sections.append((starts[index], starts[index+1], lanes))

    def intersections(self, points, allowed=None):
        """Yield every containing Driving lane. Overlapping roads stay independent."""
        for geometry in self.geometries:
            ids, station, lateral, heading = geometry.project(points)
            if not len(ids):
                continue
            heights = _at(self.elevations, station)
            offsets = _at(self.offsets, station)
            for section, (low, high, lanes) in enumerate(self.sections):
                active = station >= low - TOLERANCE
                if section + 1 < len(self.sections):
                    active &= station < high - TOLERANCE
                if not active.any():
                    continue
                s = station[active]
                t = lateral[active]
                for sign in (-1, 1):
                    lane_ids = sorted((k for k in lanes if sign*k > 0), key=abs)
                    if allowed is not None and not any((self.id, section, k) in allowed for k in lane_ids):
                        continue
                    edge = offsets[active]
                    for lane_id in lane_ids:
                        kind, widths, _ = lanes[lane_id]
                        width = _at(widths, s-low)
                        if not np.isfinite(width).all() or np.any(width < 0.):
                            raise ValueError('Invalid public OpenDRIVE lane width')
                        outer = edge + sign * width
                        key = (self.id, section, lane_id)
                        if kind == 'driving' and (allowed is None or key in allowed):
                            inside = (t >= np.minimum(edge, outer)-TOLERANCE) & (t <= np.maximum(edge, outer)+TOLERANCE)
                            if inside.any():
                                yaw = heading[active][inside] + (math.pi if lane_id > 0 else 0.)
                                yield key, ids[active][inside], s[inside], t[inside], heights[active][inside], yaw
                        edge = outer


def _lateral_edge(anchor_index, anchor, target, section):
    start, _, lanes = section
    source = anchor['lane_id']
    boundary = min((target, source), key=abs)
    active = [m for m in lanes[boundary][2] if m[0] <= anchor['s_m'] - start + 1e-10]
    kind, change = active[-1][1:] if active else ('', '')
    if lanes[target][0] != 'driving':
        allowed, reason = False, 'adjacent_lane_not_driving'
    elif not active or ('solid' in kind and 'broken' not in kind):
        allowed, reason = False, 'boundary_unmarked_or_solid'
    else:
        allowed = (change == 'both' if change in ('both', 'none', 'increase', 'decrease')
                   else 'broken' in kind and 'solid' not in kind)
        reason = 'permitted' if allowed else 'shared_boundary_permission_missing'
    return dict(anchor_index=anchor_index, road_id=anchor['road_id'], section_index=anchor['section_index'],
                from_lane_id=source, to_lane_id=target, shared_boundary_lane_id=boundary,
                mark_type=kind, lane_change=change, allowed=allowed, reason=reason)


class RouteCorridor:
    @classmethod
    def from_files(cls, route_path, map_path):
        return cls(Path(route_path).read_bytes(), Path(map_path).read_bytes())

    def __init__(self, route_bytes, map_bytes):
        document = json.loads(route_bytes)
        map_hash = hashlib.sha256(map_bytes).hexdigest()
        if document.get('accepted') is not True or document.get('map_sha256') != map_hash:
            raise ValueError('Published route lacks its accepted public OpenDRIVE identity')
        values = document['route']
        route = np.asarray([[p['x'], p['y'], p.get('z', 0.)] for p in values]
                           if values and isinstance(values[0], dict) else values, dtype=float)
        if route.ndim != 2 or route.shape[1] != 3 or len(route) < 2 or not np.isfinite(route).all():
            raise ValueError('Fixed route needs at least two finite world XYZ points')
        route = route[np.r_[True, np.linalg.norm(np.diff(route[:, :2], axis=0), axis=1) > 1e-6]]
        if len(route) < 2:
            raise ValueError('Degenerate published route')
        indices = np.arange(len(route))
        tangent = route[np.minimum(indices+1, len(route)-1), :2] - route[np.maximum(indices-1, 0), :2]
        norms = np.linalg.norm(tangent, axis=1)
        if np.any(norms <= 1e-9):
            raise ValueError('Degenerate published route tangent')
        tangent /= norms[:, None]
        roads = {}
        anchors = []
        for node in ET.fromstring(map_bytes).findall('road'):
            road = _Road(node)
            if road.id in roads:
                raise ValueError('Duplicate public road id')
            roads[road.id] = road
            for (rid, sec, lane), ids, s, t, z, yaw in road.intersections(route[:, :2]):
                for i, station, lateral, road_z, heading in zip(ids, s, t, z, yaw):
                    dot = float(tangent[i].dot([math.cos(heading), -math.sin(heading)]))
                    dz = abs(float(road_z - route[i, 2]))
                    if dot >= MIN_DIRECTION_DOT and dz <= MAX_HEIGHT_ERROR:
                        anchors.append(dict(route_index=int(i), road_id=rid, section_index=sec, lane_id=lane,
                            s_m=float(station), t_m=float(lateral), heading_dot=dot, z_error_m=dz, source='published_route'))
        if not anchors:
            raise ValueError('No direction- and height-compatible published route Driving anchors')
        anchors.sort(key=lambda a: (a['route_index'], a['road_id'], a['section_index'], a['lane_id']))
        intervals, edges = {}, []
        for index, anchor in enumerate(anchors):
            rid, sec, lane = (anchor[k] for k in ('road_id', 'section_index', 'lane_id'))
            section = roads[rid].sections[sec]
            targets = [(lane, 0)]
            for target in (lane-1, lane+1):
                if target * lane <= 0 or target not in section[2]:
                    continue
                edge = _lateral_edge(index, anchor, target, section)
                edges.append(edge)
                if edge['allowed']:
                    targets.append((target, 1))
            for target, hops in targets:
                item = intervals.setdefault((rid, sec, target), dict(road_id=rid, section_index=sec, lane_id=target,
                    s_low_m=section[0], s_high_m=section[1], minimum_lateral_hops=hops,
                    anchor_lane_ids=set(), source_anchor_indices=set()))
                item['minimum_lateral_hops'] = min(item['minimum_lateral_hops'], hops)
                item['anchor_lane_ids'].add(lane)
                item['source_anchor_indices'].add(index)
        for item in intervals.values():
            for name in ('anchor_lane_ids', 'source_anchor_indices'):
                item[name] = sorted(item[name])
        self.allowed = frozenset(intervals)
        self.roads = [roads[rid] for rid in sorted({key[0] for key in intervals})]
        topology = dict(route_points=len(route), terminal_points=0, minimum_direction_dot=MIN_DIRECTION_DOT,
            maximum_height_error_m=MAX_HEIGHT_ERROR, numeric_tolerance_m=TOLERANCE, lateral_hops_max=1,
            anchors=anchors, lateral_edges=edges, allowed_intervals=[intervals[k] for k in sorted(intervals)])
        self.context = dict(contract=CONTRACT, topology=topology, topology_sha256=_json_hash(topology),
            source=dict(published_route_file_sha256=hashlib.sha256(route_bytes).hexdigest(),
                        route_world_array_sha256=array_sha256(route), public_map_sha256=map_hash,
                        terminal_support_sha256=None))
        self._frame = None
        self._bodies = {}

    def covered(self, points, z):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all() or not math.isfinite(z):
            raise ValueError('Finite world XY and current own height required')
        result = np.zeros(len(points), dtype=bool)
        for road in self.roads:
            for key, ids, stations, _, heights, _ in road.intersections(points, self.allowed):
                grade = getattr(self,'_grade',None)
                expected = grade.checked_array(key,stations,points[ids],heights) if grade is not None else z
                result[ids[np.abs(heights-expected) <= MAX_HEIGHT_ERROR]] = True
        return result

    def _coverage(self, samples, planned, inputs, z):
        checks = []
        requests = hits = 0
        failure = None
        for index, (key, materialize) in enumerate(samples):
            if key in self._bodies:
                body = dict(self._bodies[key])
                body['query_cache_hits'] = body['query_requests']
            else:
                queries = materialize()
                if not len(queries):
                    raise ValueError('Empty corridor body grid')
                outside = np.flatnonzero(~self.covered(queries, z))
                stop = int(outside[0])+1 if len(outside) else len(queries)
                failure_point = None
                if len(outside):
                    point = queries[stop-1]
                    membership = [list(key) for road in self.roads for key, _, station, _, heights, _
                                  in road.intersections(point[None, :]) if abs(heights[0]-
                                  (self._grade.checked_array(key, station, point[None,:],heights)[0] if getattr(self,'_grade',None) is not None else z)) <= MAX_HEIGHT_ERROR]
                    failure_point = dict(query_index=stop-1, world_xy=point.tolist(),
                        membership=dict(inside=False, world_z=z, driving_lane_keys_on_route_roads=membership))
                body = dict(source_queries_sha256=array_sha256(queries), query_points=len(queries),
                    query_requests=stop, query_cache_hits=0, inside_queries=stop-int(bool(len(outside))),
                    ok=not len(outside), failure=failure_point)
                self._bodies[key] = body
            requests += body['query_requests']
            hits += body['query_cache_hits']
            checks.append(dict(body, index=index))
            if not body['ok']:
                failure = dict(body['failure'], pose_index=index)
                break
        if failure is None and len(checks) != planned:
            raise ValueError('Incomplete corridor body plan')
        return dict(ok=failure is None, reason='all_sampled_queries_inside' if failure is None else 'outside_fixed_route_corridor',
                    poses_planned=planned, poses_checked=len(checks), query_requests=requests, query_cache_hits=hits,
                    inside_queries=requests-int(failure is not None), body_checks=checks, failure=failure, input=inputs)

    def certify(self, manager, actor, driving_surface, execution_prefix):
        proof = dict(contract=CONTRACT, source=self.context['source'], topology_sha256=self.context['topology_sha256'],
                     scope='fixed published route, sampled two-second physical bodies and 41 actual command bank hulls',
                     ok=False, physical=None, prefix=None, reason='route_corridor_inputs_unavailable')
        try:
            from .execution_prefix import _transform
            physical = driving_surface['physical']
            own = execution_prefix['own_state']
            road = execution_prefix['road']
            model = execution_prefix['model']
            pose = actor.get_transform()
            p, r, f = pose.location, pose.get_right_vector(), pose.get_forward_vector()
            basis = [p.x, p.y, p.z, r.x, r.y, f.x, f.y]
            yaw = math.radians(pose.rotation.yaw)
            planar_basis = [[-math.sin(yaw), math.cos(yaw)], [math.cos(yaw), math.sin(yaw)]]
            extent = np.asarray(manager._ego_extent(), dtype=float)
            if (extent.shape != (2,) or not np.isfinite(extent).all() or np.any(extent <= 0)
                    or physical['checked_extent'] != extent.tolist() or road['physical_extent'] != extent.tolist()
                    or physical['own_pose_basis'] != basis or physical['timestamp'] != manager._current_timestamp
                    or _transform(pose) != own['actor_transform'] or own['timestamp'] != physical['timestamp']
                    or own['planar_basis_world_xy'] != planar_basis or own['actor_id'] != actor.id):
                raise ValueError('Corridor sampler needs the same current own pose, clock and physical body as both core samplers')
            frame = (actor.id, own['world_frame'], physical['timestamp'], tuple(basis), tuple(extent))
            from .road_grade import build_grade
            context = getattr(manager,'_road_validation_context',None)
            road_map = context[0] if context is not None else actor.get_world().get_map()
            self._grade = build_grade(manager,road_map,pose)
            frame += (self._grade,)
            if self._frame != frame:
                self._bodies.clear()
                self._frame = frame
            poses = np.asarray(physical['local_poses'], dtype=float)
            planned = physical['poses_planned']
            if (poses.shape != (planned, 3) or planned < 1 or not np.isfinite(poses).all()
                    or array_sha256(poses) != physical['local_poses_sha256'] or physical['horizon_s'] != 2.):
                raise ValueError('Incomplete physical corridor pose plan')
            physical_input = dict(kind='full_2s_physical_body', extent=extent.tolist(),
                local_poses_sha256=physical['local_poses_sha256'], geometry_sha256=physical['geometry_sha256'],
                own_pose_basis=physical['own_pose_basis'], timestamp=physical['timestamp'])
            prefix_input = dict(kind='actual_first_hold_bank_body_hulls', extent=extent.tolist(),
                model_sha256=_json_hash(model), world_hulls_sha256=road['world_hulls_sha256'], own_state_sha256=own['sha256'])
            physical_result = self._coverage(_physical_samples(manager, pose, poses, extent), planned, physical_input, p.z)
            prefix_result = self._coverage(_prefix_samples(model, road, own, extent), 41, prefix_input, p.z)
            ok = physical_result['ok'] and prefix_result['ok']
            proof.update(ok=ok, physical=physical_result, prefix=prefix_result, reason=(
                'all_sampled_body_support_inside_fixed_corridor' if ok else 'outside_fixed_route_corridor'))
        except (AttributeError, IndexError, KeyError, TypeError, ValueError, RuntimeError, OSError) as error:
            proof['detail'] = str(error)
        return proof


def _physical_samples(manager, transform, poses, extent):
    from .driving_surface import _body_grid
    r, f = transform.get_right_vector(), transform.get_forward_vector()
    basis = np.array([[r.x, r.y], [f.x, f.y]])
    centers = np.asarray(manager._local_to_world(poses[:, :2], transform), dtype=float)
    if centers.shape != (len(poses), 2):
        raise ValueError('Incomplete physical world centers')
    for center, angle in zip(centers, poses[:, 2]):
        heading = np.array([math.sin(angle), math.cos(angle)]).dot(basis)
        norm = np.linalg.norm(heading)
        if not np.isfinite(norm) or norm < .9:
            raise ValueError('Invalid physical world heading')
        heading /= norm
        yield ('physical', tuple(center), tuple(heading)), lambda: _body_grid(center, heading, extent)[1]


def _prefix_samples(model, road, own, extent):
    from .execution_prefix import _world, expected_branch_count, hull_grid
    branches = model['branches']
    times = np.arange(41)*.005
    poses = np.asarray([branch['local_poses'] for branch in branches], dtype=float)
    polygons = road['world_hulls']
    if (poses.shape != (expected_branch_count(model), 41, 3) or not np.isfinite(poses).all() or len(polygons) != 41
            or len(road['world_hulls_sha256']) != 41
            or any(not np.array_equal(branch['times_s'], times) for branch in branches)):
        raise ValueError('Incomplete first-hold bank or world hulls')
    for index, raw in enumerate(polygons):
        polygon = np.asarray(raw, dtype=float)
        if array_sha256(polygon) != road['world_hulls_sha256'][index]:
            raise ValueError('World bank hull differs from its actual command road sampler')
        states = poses[:, index, :]
        forward = np.column_stack((np.sin(states[:, 2]), np.cos(states[:, 2])))
        right = np.column_stack((forward[:, 1], -forward[:, 0]))
        corners = np.stack([states[:, :2]+a*extent[0]*forward+b*extent[1]*right
                            for a, b in ((-1,-1), (-1,1), (1,-1), (1,1))], axis=1).reshape(-1, 2)
        exact = _world(np.vstack((corners, states[:, :2])), own)
        yield ('prefix', road['world_hulls_sha256'][index], array_sha256(exact)), lambda: hull_grid(polygon, exact)[1]
