"""Keep directed public-route centers without duplicated pavement envelopes.

The extra body and tire-map grids are removed. Observed full-body contact
is handled by the common nominal collision pass, not a map padding model.
No actor other than the ego is queried.
"""
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from route_progress import RouteProgress

from .route_corridor import _Road, MAX_HEIGHT_ERROR

CONTRACT = 'public_route_center_observed_body_contact_v7'


def preserving_samples(points,spacing):
    """Keep actual held-control knots when adding the ordinary road grid.

    Uniform resampling alone can skip the last actual 0.2s control point
    before the path rejoins an ideal future curve. Every original knot must
    also satisfy the unchanged center/body road conditions.
    """
    p = np.asarray(points,dtype=float)
    arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    if arc[-1]<1e-5:
        return p[:1],np.zeros(1)
    valid = np.r_[True,np.diff(arc)>1e-6]
    stations = np.unique(np.r_[np.linspace(0.,arc[-1],int(math.ceil(arc[-1]/spacing))+1),arc[valid]])
    return np.column_stack([np.interp(stations,arc[valid],p[valid,i]) for i in (0,1)]),stations


class RoadSurface:
    def __init__(self,corridor,map_bytes,route):
        self.corridor = corridor
        self.route = np.asarray([[r['x'],r['y'],r.get('z',0.)] for r in route])
        self.route = self.route[np.r_[True,np.linalg.norm(np.diff(self.route[:,:2],axis=0),axis=1)>1e-6]]
        self.route_cursor = RouteProgress(self.route[:,:2])
        self.roads = [_Road(n) for n in ET.fromstring(map_bytes).findall('road')]
        self.junction_by_road = {int(n.attrib['id']):int(n.attrib.get('junction','-1')) for n in ET.fromstring(map_bytes).findall('road')}
        self.body_roads = []
        for road in self.roads:
            physical = _Road.__new__(_Road)
            physical.__dict__ = dict(road.__dict__)
            physical.sections = [(lo,hi,{lane:(('driving' if kind=='shoulder' else kind),widths,marks)
                for lane,(kind,widths,marks) in lanes.items()}) for lo,hi,lanes in road.sections]
            self.body_roads.append(physical)
        self.bounds = {}
        for road in self.roads:
            centers = []
            for g in road.geometries:
                s = np.linspace(0.,g.length,max(2,int(math.ceil(g.length))+1))
                if abs(g.curvature)<1e-14:
                    x,y = g.x+s*g.cos,g.y+s*g.sin
                else:
                    angle = g.heading+g.curvature*s
                    x = g.x+(np.sin(angle)-g.sin)/g.curvature
                    y = g.y-(np.cos(angle)-g.cos)/g.curvature
                centers.append(np.c_[x,-y])
            length = max(g.start+g.length for g in road.geometries)
            offset = max([sum(abs(c)*length**i for i,c in enumerate(cs)) for _,cs in road.offsets]+[0.])
            width = 0.
            for low,high,lanes in road.sections:
                total = 0.
                for _,polys,_ in lanes.values():
                    total += max(sum(abs(c)*(high-low)**i for i,c in enumerate(cs)) for _,cs in polys)
                width = max(width,total)
            centers = np.vstack(centers)
            # Any centerline point is <= .5m in arc length from this grid.
            pad = 1.+offset+width
            self.bounds[road.id] = centers.min(0)-pad,centers.max(0)+pad
        self.bounds_low = np.asarray([self.bounds[r.id][0] for r in self.roads])
        self.bounds_high = np.asarray([self.bounds[r.id][1] for r in self.roads])
        self.road_ids = np.asarray([r.id for r in self.roads])

    def coverage(self,points,z,allowed=None,heading=None,body=False):
        inside = np.zeros(len(points),dtype=bool)
        minimum,maximum = points.min(0),points.max(0)
        possible = np.all(self.bounds_low<=maximum,axis=1)&np.all(self.bounds_high>=minimum,axis=1)
        if allowed is not None:
            possible &= np.isin(self.road_ids, list({key[0] for key in allowed}))
        roads = self.body_roads if body else self.roads
        for road_index in np.flatnonzero(possible):
            road = roads[road_index]
            lo,hi = self.bounds[road.id]
            if lo[0]>maximum[0] or lo[1]>maximum[1] or hi[0]<minimum[0] or hi[1]<minimum[1]:
                continue
            indices = np.flatnonzero(np.all((points>=lo)&(points<=hi),axis=1)&~inside)
            if not len(indices):
                continue
            for key,ids,_,_,height,yaw in road.intersections(points[indices],allowed):
                actual = indices[ids]
                keep = np.abs(height-z[actual]) <= MAX_HEIGHT_ERROR
                if heading is not None:
                    lane = np.c_[np.cos(yaw),-np.sin(yaw)]
                    keep &= np.einsum('ij,ij->i',lane,heading[actual]) >= .25
                inside[actual[keep]] = True
        return inside

    def junction_lanes(self,allowed):
        """Driving surface of the public junctions on this ordered route visit.

        The connector centreline expresses navigation intent, not a physical
        wall through the intersection. Outside those junctions the original
        permitted lane set and directional admission remain unchanged.
        """
        junctions={self.junction_by_road.get(k[0],-1) for k in allowed}-{-1}
        return {(road.id,section,lane) for road in self.roads
                if self.junction_by_road.get(road.id,-1) in junctions
                for section,(_,_,lanes) in enumerate(road.sections)
                for lane,(kind,_,_) in lanes.items() if kind=='driving'}

    def check(self,manager,points,actor,reference,prefix_yaws=None,risk_active=False):
        from team_code.trustrisk.road_policy import sample_polyline
        pose = actor.get_transform()
        world = manager._local_to_world(np.vstack(([0.,0.],points)),pose)
        centers,stations = preserving_samples(world,spacing=.4)
        delta = np.diff(centers,axis=0,append=centers[-1:])
        heading = np.zeros_like(centers)
        heading[0] = [pose.get_forward_vector().x,pose.get_forward_vector().y]
        for i in range(1,len(centers)):
            vector = delta[i] if np.linalg.norm(delta[i])>.02 else centers[i]-centers[i-1]
            # World-coordinate float32 quantization at rest is not a turn.
            # Preserve the measured/predicted body heading through tiny steps.
            heading[i] = vector/np.linalg.norm(vector) if np.linalg.norm(vector)>.02 else heading[i-1]
        if prefix_yaws is not None:
            count = len(prefix_yaws)
            prefix = world[:count+1]
            arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(prefix,axis=0),axis=1))]
            valid = np.r_[True,np.diff(arc)>1e-8]
            use = stations<=arc[-1]+1e-8
            yaw = math.radians(pose.rotation.yaw)+np.interp(stations[use],arc[valid],np.r_[0.,prefix_yaws][valid])
            heading[use] = np.c_[np.cos(yaw),np.sin(yaw)]
        # Bind a local window of the published 3D route, including permitted
        # one-hop neighbors. This excludes a different visit to an overpass.
        position = np.asarray([pose.location.x,pose.location.y,pose.location.z])
        # Keep the published visit to this junction, even if a later visit
        # passes a few centimetres closer to the current physical position.
        match = getattr(manager,'_round_route_match',None)
        seed = None
        if match is not None:
            # GPS and world routes may discard different sub-millimetre
            # duplicate knots. Arc fraction preserves the ordered visit;
            # the own world pose still supplies the final local projection.
            total = match['station_m']+match['remaining_m']
            seed = float(self.route_cursor.arc[-1]*match['station_m']/total)
        association = self.route_cursor.observe(position[:2],heading[0],
            getattr(manager,'_current_timestamp',None),seed)
        nearest = association['segment_index']
        low,high = max(0,nearest-10),min(len(self.route),nearest+61)
        window = self.route[low:high]
        topology = self.corridor.context['topology']
        anchor_ids = set(i for i,a in enumerate(topology['anchors']) if low<=a['route_index']<high)
        allowed = set((a['road_id'],a['section_index'],a['lane_id']) for i,a in enumerate(topology['anchors']) if i in anchor_ids)
        allowed.update((e['road_id'],e['section_index'],e['to_lane_id']) for e in topology['lateral_edges'] if e['allowed'] and e['anchor_index'] in anchor_ids)
        segment = np.diff(window,axis=0)
        length2 = np.einsum('ij,ij->i',segment[:,:2],segment[:,:2])
        fractions = np.clip(np.sum((centers[:,None,:]-window[None,:-1,:2])*segment[None,:,:2],axis=-1)/np.maximum(length2,1e-10),0.,1.)
        projected = window[None,:-1,:2]+fractions[:,:,None]*segment[None,:,:2]
        chosen = np.argmin(np.linalg.norm(projected-centers[:,None,:],axis=-1),axis=1)
        z = window[chosen,2]+fractions[np.arange(len(centers)),chosen]*segment[chosen,2]
        z += position[2]-z[0]
        directed = self.coverage(centers,z,allowed,heading)
        junction_lanes=self.junction_lanes(allowed) if risk_active else set()
        junction_samples=0
        if junction_lanes:
            junction_cover=self.coverage(centers,z,junction_lanes)
            junction_samples=int(np.sum(junction_cover & ~directed))
            directed |= junction_cover

        if not directed[0] and directed[-1]:
            # A previous tracking error must not make every recovery path
            # impossible merely because they share the same initial pose.
            first=int(np.flatnonzero(directed)[0])
            if directed[first:].all() and self.coverage(centers[:first+1],z[:first+1]).all():
                return dict(ok=True,contract=CONTRACT,reason='recover_existing_center_deviation_on_driving_surface',
                    recovery_samples=first,samples=len(centers),
                    full_body_dynamic_and_lidar_collision_check='nominal_observed_obb_50ms')
        if not directed[0] and not directed[-1] and self.coverage(centers,z).all():
            distance=np.linalg.norm(projected-centers[:,None,:],axis=-1).min(axis=1)
            # Partial reentry is valid when every point stays on driving
            # pavement and route error decreases over the finite horizon.
            if distance[-1]<distance[0]-.15 and distance.max()<=distance[0]+.1:
                return dict(ok=True,contract=CONTRACT,reason='progressive_driving_surface_reentry',
                    initial_error=float(distance[0]),final_error=float(distance[-1]),samples=len(centers))
        if not directed.all():
            i = int(np.flatnonzero(~directed)[0])
            return dict(ok=False,contract=CONTRACT,reason='center_outside_directed_public_corridor',
                sample=i,world_xy=centers[i].tolist(),body_forward=heading[i].tolist(),
                height=float(z[i]),first_control_body_heading_used=prefix_yaws is not None)
        return dict(ok=True,contract=CONTRACT,body_reentry=None,
            reason=('public_same_junction_driving_space' if junction_samples else 'directed_public_route_center'),
            junction_space_samples=junction_samples,samples=len(centers),
            wheel_map_grid_removed=True,body_map_grid_removed=True,
            full_body_dynamic_and_lidar_collision_check='nominal_observed_obb_50ms',
            vehicle_support_model='directed_route_center_only; observed_body_contact_separate')


def surface_for(session):
    surface = getattr(session,'_round_road_surface',None)
    if surface is None:
        route_file = Path(os.environ['TRUSTRISK_NAV_ROUTE'])
        surface = RoadSurface(session.fixed_route_corridor(),route_file.with_name('Town05_geometry.xodr').read_bytes(),session._published_world_route)
        session._round_road_surface = surface
    return surface


def prime(session,actor):
    surface=surface_for(session)
    pose=actor.get_transform()
    match=getattr(session.manager,'_round_route_match',None)
    seed=None
    if match is not None:
        total=match['station_m']+match['remaining_m']
        seed=float(surface.route_cursor.arc[-1]*match['station_m']/total)
    surface.route_cursor.observe([pose.location.x,pose.location.y],
        [pose.get_forward_vector().x,pose.get_forward_vector().y],
        session.manager._current_timestamp,seed)
    return surface


def validate(session,points,actor,reference,prefix_yaws=None):
    return surface_for(session).check(session.manager,points,actor,reference,prefix_yaws,
        risk_active=bool(session.frame.get('riskfield_active',False)))
