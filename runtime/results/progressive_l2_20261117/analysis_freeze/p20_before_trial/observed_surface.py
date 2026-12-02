"""Post-run observed BEV body coverage, using the archived public map only.

Unlike the historical centre/four-corner check, this checks the side edges
and rectangle interior too. These are discrete observations of the recorded
BEV rectangle, not a continuous-road or three-dimensional collision proof.
"""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np


SPACING_M = .1
MAX_HEIGHT_ERROR_M = .5
ROOT = Path(__file__).resolve().parents[2]


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def body_points(body):
    """World lattice inside the actual BEV rectangle plus its exact boundary."""
    center=np.array([body['x'],body['y']],dtype=float)
    length,width=float(body['ex']),float(body['ey'])
    yaw=math.radians(float(body['yaw']))
    if not np.isfinite(np.r_[center,length,width,yaw]).all() or min(length,width)<=0.:
        raise ValueError('Invalid recorded physical BEV rectangle')
    forward=np.array([math.cos(yaw),math.sin(yaw)])
    right=np.array([-forward[1],forward[0]])
    boundary=[];seen=set()
    def add(point):
        key=tuple(point)
        if key not in seen:seen.add(key);boundary.append(point)
    for a,b in ((-1.,-1.),(-1.,1.),(1.,-1.),(1.,1.)):
        add(center+a*length*forward+b*width*right)
    add(center)
    for a in np.linspace(-length,length,int(math.ceil(2.*length/SPACING_M))+1):
        for b in (-width,width):add(center+a*forward+b*right)
    for b in np.linspace(-width,width,int(math.ceil(2.*width/SPACING_M))+1):
        for a in (-length,length):add(center+a*forward+b*right)
    corners=np.asarray(boundary[:4])
    lower=np.ceil(corners.min(0)/SPACING_M).astype(np.int64)
    upper=np.floor(corners.max(0)/SPACING_M).astype(np.int64)
    xs=np.arange(lower[0],upper[0]+1)*SPACING_M
    ys=np.arange(lower[1],upper[1]+1)*SPACING_M
    xx,yy=np.meshgrid(xs,ys,indexing='ij')
    grid=np.column_stack((xx.ravel(),yy.ravel()))
    relative=grid-center
    inside=(np.abs(relative.dot(forward))<=length)&(np.abs(relative.dot(right))<=width)
    for point in grid[inside]:add(point)
    return np.asarray(boundary,dtype=float)


class _CountMap:
    def __init__(self,road_map):self.road_map=road_map;self.calls=0
    def get_waypoint(self,*args,**kwargs):
        self.calls+=1
        return self.road_map.get_waypoint(*args,**kwargs)


def _resolver(folder,identity,road_map):
    name='l2_field/bypass.py';path=folder/name
    if identity.get('sha256',{}).get(name)!=_sha(path):
        raise ValueError('Observed body audit resolver source is not the staged source')
    spec=importlib.util.spec_from_file_location('observed_body_staged_lane_resolver',str(path))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    sys.path.insert(0,str(ROOT/'simulation/leaderboard'))
    try:
        from team_code.trustrisk.multilevel_decision import MultiLevelDecisionManager
    finally:
        sys.path.pop(0)
    manager=MultiLevelDecisionManager({'mode':'perception','max_speed':8.})
    counter=_CountMap(road_map)
    return manager,module.LaneFootprintMap(manager,counter),counter


def audit_observed_surface(folder,road_map):
    """Return complete sampled coverage for new prefix-guard policies only.

    No actor, simulator tick, policy selection or native result is changed.
    Missing historical evidence stays absent rather than becoming a pass.
    """
    folder=Path(folder)
    identity_path=folder/'development_identity.json'
    identity=json.loads(identity_path.read_text())
    names=identity.get('sha256',{})
    new={'l2_field/execution_prefix.py','l2_field/prefix_contact.py'}
    if not new.intersection(names):return None
    if not new.issubset(names):raise ValueError('Incomplete actual execution prefix policy')
    for name in new:
        if _sha(folder/name)!=names[name]:raise ValueError('Changed prefix source: '+name)
    scene_files=list(folder.glob('*_scene.jsonl'))
    if len(scene_files)!=1:raise ValueError('Expected one complete observed scene stream')
    scene_file=scene_files[0]
    scenes=[json.loads(s) for s in scene_file.read_text().splitlines() if s.strip()]
    if not scenes or any(b['frame']<=a['frame'] or b['t']<=a['t'] for a,b in zip(scenes,scenes[1:])):
        raise ValueError('Missing or unordered observed scene records')
    manager,resolver,counter=_resolver(folder,identity,road_map)
    import carla
    cache={};invalid=[];frames=[];total=hits=resolver_calls=0
    for scene in scenes:
        body=scene['ego'];points=body_points(body)
        z=float(body['transform']['z'])
        if not math.isfinite(z):raise ValueError('Invalid own actor road height')
        bad=[];bad_count=0;maximum_height_error=0.
        for xy in points:
            key=(float(xy[0]),float(xy[1]),z)
            total+=1
            if key in cache:
                state=cache[key];hits+=1
            else:
                wp=resolver.get_waypoint(carla.Location(x=key[0],y=key[1],z=z),project_to_road=False)
                resolver_calls+=1
                driving=wp is not None and manager._lane_type_is_driving(wp)
                height=None if wp is None else abs(float(wp.transform.location.z)-z)
                if height is not None and not math.isfinite(height):raise ValueError('Invalid road elevation')
                state=dict(driving=bool(driving),height_error_m=height)
                cache[key]=state
            if state['height_error_m'] is not None:
                maximum_height_error=max(maximum_height_error,state['height_error_m'])
            if not state['driving'] or state['height_error_m']>MAX_HEIGHT_ERROR_M:
                bad_count+=1
                if len(bad)<12:bad.append(dict(world_xy=list(key[:2]),**state))
        frame=dict(frame=scene['frame'],t=scene['t'],points_checked=len(points),bad_points=bad_count,
            points_sha256=hashlib.sha256(np.asarray(points,dtype='<f8').tobytes()).hexdigest(),
            maximum_height_error_m=maximum_height_error)
        frames.append(frame)
        if bad_count:
            invalid.append(dict(frame=scene['frame'],source='observed_bev_body_full_grid',
                bad_points=bad_count,first_points=bad))
    geometry=folder/'Town05_geometry.xodr'
    return dict(contract='observed_bev_body_driving_grid_v1',complete=True,ok=not invalid,
        frames_checked=len(frames),points_checked=total,exact_query_cache_hits=hits,
        resolver_calls=resolver_calls,actual_raw_map_queries=counter.calls,
        spacing_m=SPACING_M,maximum_height_error_m=MAX_HEIGHT_ERROR_M,
        invalid_frames=len(invalid),invalid=invalid,frames=frames,
        source_scene=dict(path=str(scene_file.resolve()),sha256=_sha(scene_file)),
        source_resolver_sha256=names['l2_field/bypass.py'],
        source_policy_identity_sha256=_sha(identity_path),map_sha256=_sha(geometry),
        scope='Recorded actual BEV rectangle centres, exact corners/edges and world-fixed interior lattice; all recorded ticks; not 3D or between-sample containment',
        map_queries_repeated_offline=True,query_counts_include_exact_cache_reuse=True)
