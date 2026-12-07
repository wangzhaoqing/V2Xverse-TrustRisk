"""Couple approach speed to measured visibility of crossing public lanes.

The map supplies possible crossing geometry, never actors. Actual ego/RSU
LiDAR rays supply current point support. Unknown approaches moderate speed
while retaining cautious progress; they are not another solid object. Actual
object forecasts and near-road returns remain in the collision field.
"""
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import cKDTree

from .visibility_evidence import calibrated_scan, VisibilityEvidence
from .command_conditioning import PROFILES
from .execution_control import DEFAULT_LIMITS
from .prediction_support import SPEED_BOUND_MPS

CONTRACT = 'crossing_visibility_cautious_progress_v2'


def nearby(session,actor):
    if actor is None:
        return False
    road = getattr(session,'_visibility_raw_map',None)
    if road is None:
        road = actor.get_world().get_map()
        session._visibility_raw_map = road
    wp = road.get_waypoint(actor.get_transform().location,project_to_road=False)
    if wp is None:
        return False
    return bool(wp.is_junction or any(w.is_junction for distance in range(2,21,2) for w in wp.next(float(distance))))


def _cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


class CrossingMap:
    def __init__(self,road):
        self.waypoints = road.generate_waypoints(2.)
        self.xyz = np.asarray([[w.transform.location.x,w.transform.location.y,w.transform.location.z] for w in self.waypoints])
        self.forward = np.asarray([[w.transform.get_forward_vector().x,w.transform.get_forward_vector().y] for w in self.waypoints])
        self.tree = cKDTree(self.xyz[:,:2])
        self.approaches = {}
        self.speeds = {}
        self.speed_cache = {}
        for node in ET.fromstring(road.to_opendrive()).findall('road'):
            records = []
            for kind in node.findall('type'):
                speed = kind.find('speed')
                if speed is None:
                    continue
                try:
                    value = float(speed.get('max'))
                except (TypeError,ValueError):
                    continue
                unit = speed.get('unit','m/s')
                value *= {'mph':.44704,'km/h':1./3.6,'m/s':1.}.get(unit,1.)
                if value>0.:
                    records.append((float(kind.get('s','0')),min(SPEED_BOUND_MPS,value)))
            if records:
                self.speeds[int(node.get('id'))] = sorted(records)

    def speed(self,wp):
        key = (wp.road_id,wp.lane_id)
        if key in self.speed_cache:
            return self.speed_cache[key]
        frontier,seen = [wp],set()
        for _ in range(12):
            found,following = [],[]
            for current in frontier:
                if current.id in seen:
                    continue
                seen.add(current.id)
                values = [v for s,v in self.speeds.get(current.road_id,[]) if s<=current.s+1e-6]
                if values:
                    found.append(values[-1])
                following.extend(current.previous(3.))
            if found:
                value = max(found)
                self.speed_cache[key] = value
                return value
            frontier = following
            if not frontier:
                break
        self.speed_cache[key] = SPEED_BOUND_MPS
        return SPEED_BOUND_MPS

    def conflicts(self,world,pose,extent,published):
        ids = sorted(set(i for group in self.tree.query_ball_point(world,2.2) for i in group))
        if not ids:
            return []
        delta = np.diff(world,axis=0)
        length = np.linalg.norm(delta,axis=1)
        valid = length>1e-5
        starts,delta,length = world[:-1][valid],delta[valid],length[valid]
        station = np.r_[0.,np.cumsum(length)]
        if not len(delta):
            return []
        own_forward = np.vstack(([pose.get_forward_vector().x,pose.get_forward_vector().y],delta/length[:,None]))
        own_right = np.c_[-own_forward[:,1],own_forward[:,0]]
        centers = np.vstack((starts[0],starts+delta))
        route = np.asarray([[r['x'],r['y'],r.get('z',0.)] for r in published])
        position = np.asarray([pose.location.x,pose.location.y,pose.location.z])
        nearest = int(np.argmin(np.linalg.norm(route-position,axis=1)))
        route = route[max(0,nearest-8):nearest+65]
        results = {}
        for index in ids:
            wp = self.waypoints[index]
            direction = self.forward[index]
            point = self.xyz[index,:2]
            segment = 2.5*direction
            q = point-.5*segment
            denominator = _cross(delta,segment)
            # Oncoming lanes remain relevant during a turn. Parallel separate
            # lanes still have no geometric centerline intersection below.
            nonparallel = np.einsum('ij,j->i',delta/length[:,None],direction)<.7
            good = nonparallel & (np.abs(denominator)>1e-8)
            t = np.divide(_cross(q-starts,segment),denominator,out=np.zeros(len(delta)),where=good)
            u = np.divide(_cross(q-starts,delta),denominator,out=np.zeros(len(delta)),where=good)
            valid = good&(t>=0.)&(t<=1.)&(u>=0.)&(u<=1.)
            if not valid.any():
                continue
            i = int(np.flatnonzero(valid)[0])
            crossing = starts[i]+t[i]*delta[i]
            route_point = route[np.argmin(np.linalg.norm(route[:,:2]-crossing,axis=1))]
            if abs(float(route_point[2])-self.xyz[index,2])>.5:
                continue
            s = float(station[i]+t[i]*length[i])
            # The first body/lane intersection follows this candidate's actual
            # heading progression. A future turn cannot pretend the current
            # body has already entered and bypass the visibility stop.
            normal = np.asarray([-direction[1],direction[0]])
            gap = (np.abs((centers-crossing)@normal)
                -extent[0]*np.abs(own_forward@normal)
                -extent[1]*np.abs(own_right@normal)-1.1)
            overlapping = np.flatnonzero(gap<=0.)
            if not len(overlapping):
                continue
            first,last = int(overlapping[0]),int(overlapping[-1])
            entry = float(station[first])
            if first:
                ratio = gap[first-1]/max(gap[first-1]-gap[first],1e-12)
                entry = float(station[first-1]+ratio*(station[first]-station[first-1]))
            exit = float(station[last])
            group = ('junction',int(wp.get_junction().id)) if wp.is_junction else ('crossing',int(round(s/8.)))
            key = (group,wp.road_id,wp.lane_id)
            if key not in results or s<results[key]['station']:
                results[key] = dict(group=group,station=s,entry=entry,
                    exit=exit,entered=bool(gap[0]<=0.),waypoint=wp,crossing=crossing)
        return list(results.values())

    def approach(self,wp,distance):
        key = (int(wp.id),float(distance))
        if key in self.approaches:
            return self.approaches[key]
        result = []
        frontier = [wp]
        seen = set()
        for _ in range(int(math.ceil(distance/2.))+1):
            following = []
            for current in frontier:
                if current.id in seen:
                    continue
                seen.add(current.id)
                p = current.transform.location
                result.append([p.x,p.y,p.z])
                following.extend(current.previous(2.))
            frontier = following
            if not frontier or len(result)>120:
                break
        points = np.asarray(result,dtype=float)
        self.approaches[key] = points
        return points


def measured_visibility(session,actor):
    ego,roadside,mount = session.lidar_packets
    pose = actor.get_transform()
    now = float(session.manager._current_timestamp)
    matrix = np.asarray(pose.get_matrix())@np.asarray(session.agent.lidar_pose.get_matrix())
    scans = [calibrated_scan('ego',session.streams.stamps['ego'],ego,matrix)]
    if roadside is not None:
        matrix = np.asarray(session.agent.rsu[0].lidar_pose.get_matrix())
        matrix[:3,3] = mount
        scans.append(calibrated_scan('rsu',session.streams.stamps['rsu'],roadside,matrix))
    return VisibilityEvidence(scans,now)


def _observe(session,actor,queries,field):
    now = session.manager._current_timestamp
    cache = getattr(session,'_visibility_frame',None)
    if cache is None or cache[0] != now:
        cache = (now,measured_visibility(session,actor),{})
        session._visibility_frame = cache
    evidence,observations = cache[1:]
    key = (id(field),queries.tobytes())
    if key in observations:
        return observations[key]
    observed = evidence.query(queries)
    lane_occupied = observed['occupied'].copy()
    for scan in evidence.scans:
        neighbors = scan['tree'].query_ball_point(queries[:,:2],1.25)
        for i,ids in enumerate(neighbors):
            height = scan['ends'][ids,2]-queries[i,2]
            if np.count_nonzero((height>.2)&(height<2.5))>=3:
                lane_occupied[i] = True
    represented = np.zeros(len(queries),dtype=bool)
    if field is not None:
        yaw = session.streams.yaw
        basis = np.asarray([[-math.sin(yaw),math.cos(yaw)],[math.cos(yaw),math.sin(yaw)]])
        local = (queries[:,:2]-session.streams.origin)@basis.T
        for track in field.tracks:
            if track.get('hits',0)<3 or track.get('age',1.)>.25 or track.get('source')=='low_lidar':
                continue
            delta = local-np.asarray(track['xy'][0])
            forward = np.asarray([math.sin(track['yaw']),math.cos(track['yaw'])])
            right = np.asarray([forward[1],-forward[0]])
            represented |= ((np.abs(delta@forward)<=track['extent'][0])
                &(np.abs(delta@right)<=track['extent'][1]))
    unmodeled = ~represented
    ratio = float(np.mean(observed['ray_supported'][unmodeled])) if unmodeled.any() else 1.
    occupied = int(np.count_nonzero(lane_occupied&unmodeled))
    result = dict(sampled_points=len(queries),ray_supported_fraction=ratio,occupied_points=occupied,
        tracked_occupancy_points=int(represented.sum()),occupied_lane_radius_m=1.25,
        sources=observed['sources'])
    observations[key] = result
    return result


def limit(session,actor,reference,cap,field=None):
    manager = session.manager
    pose = actor.get_transform()
    index = getattr(session,'_crossing_public_map',None)
    if index is None:
        index = CrossingMap(actor.get_world().get_map())
        session._crossing_public_map = index
    world = manager._local_to_world(np.vstack(([0.,0.],reference)),pose)
    conflicts = index.conflicts(world,pose,manager._ego_extent(),session._published_world_route)
    report = dict(contract=CONTRACT,conflicts=len(conflicts),groups=[],original_cap_mps=cap,
        cap_mps=cap,required=False,visibility_is_sampled_point_support=True)
    if not conflicts:
        return cap,report
    groups = {}
    for conflict in conflicts:
        wp = conflict['waypoint']
        # Visibility belongs to the lane that can reach this crossing. An
        # unseen later approach must not move its stop line to the first,
        # different lane in the entire junction.
        key = (conflict['group'], int(wp.road_id), int(wp.lane_id))
        groups.setdefault(key, []).append(conflict)
    for key,items in groups.items():
        group,road_id,lane_id = key
        road_speed = max(index.speed(c['waypoint']) for c in items)
        lookback = max(12.,2.*road_speed)
        entry = min(c['entry'] for c in items)
        exit = max(c['exit'] for c in items)
        if exit<0.:
            continue
        record = dict(region=list(group),approach=[road_id,lane_id],entry_m=entry,exit_m=exit,lookback_m=lookback,
            incoming_public_road_speed_mps=road_speed)
        if all(c['entered'] for c in items):
            record['state'] = 'inside_conflict_continue_clearing'
            report['groups'].append(record)
            continue
        queries = np.vstack([index.approach(c['waypoint'],lookback) for c in items])
        queries = np.unique(np.round(queries,3),axis=0)
        observation = _observe(session,actor,queries,field)
        uncertain = observation['occupied_points']>0 or observation['ray_supported_fraction']<.7
        record.update(state='unresolved_crossing_approach' if uncertain else 'currently_observed_approach',
            **observation)
        if uncertain:
            # Solve v*reaction + v^2/(2*a) <= available stopping distance.
            reaction = max(p[2] for p in PROFILES)
            applied_braking = (min(p[1] for p in PROFILES)*DEFAULT_LIMITS['maximum_deceleration_mps2']
                /DEFAULT_LIMITS['brake_deceleration_nominal_mps2'])
            braking = min(float(manager.comfortable_deceleration),applied_braking)
            available = max(0.,entry-.35)
            safe = max(0.,math.sqrt((braking*reaction)**2+2.*braking*available)-braking*reaction)
            # Uncertainty is an observation/planning condition, not a solid
            # vehicle occupying the entire approach. Maintain cautious motion
            # to obtain a new view; actual object and raw near-road footprints
            # still bind the unchanged contact sweep. Known crossings and
            # urgent threats may require an actual stop through that planner.
            crawl = .6 if observation['occupied_points'] else 2.
            cap = min(cap,max(safe,crawl))
            record['stopping_cap_mps'] = safe
            record['observation_progress_cap_mps'] = max(safe,crawl)
            record['unknown_alone_is_not_a_solid_obstacle'] = True
            if (entry<8. and getattr(session,'lidar_packets',None) is not None
                    and not getattr(session,'_visibility_sample_saved',False)):
                ego,roadside,mount = session.lidar_packets
                ego_matrix = np.asarray(pose.get_matrix())@np.asarray(session.agent.lidar_pose.get_matrix())
                rsu_matrix = np.eye(4)
                if roadside is not None:
                    rsu_matrix = np.asarray(session.agent.rsu[0].lidar_pose.get_matrix())
                    rsu_matrix[:3,3] = mount
                try:
                    np.savez(str(Path(os.environ['DIVERSITY_TRIAL'])/'visibility_sensor_sample.npz'),
                        ego=ego,rsu=roadside if roadside is not None else np.empty((0,3)),
                        ego_matrix=ego_matrix,rsu_matrix=rsu_matrix,queries=queries,
                        timestamp=manager._current_timestamp,step=session.agent.step)
                except OSError as error:
                    record['optional_capture_error'] = str(error)
                session._visibility_sample_saved = True
        report['groups'].append(record)
    report.update(cap_mps=cap,required=cap<report['original_cap_mps']-1e-6)
    return cap,report
