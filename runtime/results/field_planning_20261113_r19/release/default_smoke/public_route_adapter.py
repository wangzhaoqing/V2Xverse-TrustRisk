"""Publish the screened static route to both native criteria and navigation.

No actor state or target information enters this adapter. The original route
interpolator is retained for any route other than the one bound in the receipt.
"""
import json,math,os
from pathlib import Path


def install():
    import carla
    from agents.navigation.local_planner import RoadOption
    from leaderboard.utils import route_manipulation as native
    path=Path(os.environ['TRUSTRISK_NAV_ROUTE'])
    data=json.loads(path.read_text(encoding='utf8'))
    if not data.get('accepted') or not data.get('route'):
        raise RuntimeError('Screened public route receipt missing')
    import hashlib
    if hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()!=data['source_sha256']:
        raise RuntimeError('Native route source changed since batch screening')
    original=native.interpolate_trajectory
    endpoints=data['sparse_endpoints']
    def interpolate(world,trajectory,*args,**kwargs):
        if len(trajectory)<2 or any(math.hypot(q.x-p['x'],q.y-p['y'])>.01 for q,p in zip([trajectory[0],trajectory[-1]],endpoints)):
            return original(world,trajectory,*args,**kwargs)
        import hashlib
        if hashlib.sha256(world.get_map().to_opendrive().encode()).hexdigest()!=data['map_sha256']:
            raise RuntimeError('Published route/map mismatch')
        route=[]
        for r in data['route']:
            location=carla.Location(x=r['x'],y=r['y'],z=r['z'])
            rotation=carla.Rotation(yaw=r['yaw']) if 'yaw' in r else world.get_map().get_waypoint(location).transform.rotation
            route.append((carla.Transform(location,rotation),RoadOption(r['command'])))
        gps=[(dict(lat=r['lat'],lon=r['lon'],z=r.get('z',0.)),RoadOption(r['command'])) for r in data['gps_route']]
        (path.parent/'public_route_install.json').write_text(json.dumps(dict(version='SCREENED_PUBLIC_ROUTE_V1',route_origin=data['route_origin'],route_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),points=len(route),target_information_used=False,native_scores_rewritten=False)),encoding='utf8')
        return gps,route
    native.interpolate_trajectory=interpolate
