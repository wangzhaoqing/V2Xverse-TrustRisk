"""Static intended-route fallback, screened before launching any actors."""
import math,hashlib
from pathlib import Path
from motion import lengths,sample


def published(case,native,carla,world):
    path=case['ego_path'];arc=lengths(path)
    points=[sample(path,arc,min(i*.5,arc[-1])) for i in range(int(math.ceil(arc[-1]/.5))+1)]
    if len(points)<2:raise ValueError('Empty public route')
    from agents.navigation.local_planner import RoadOption
    route=[];raw=[];exact=[];corridor=None
    for p in points:
        location=carla.Location(x=p['x'],y=p['y'],z=p['z'])
        wp=world.get_map().get_waypoint(location,project_to_road=False,lane_type=carla.LaneType.Driving)
        raw.append(wp is not None)
        proof=None
        if wp is None and case.get('recovery_case') in ('R3A','R3B'):
            from opendrive_surface import Corridor
            if corridor is None:corridor=Corridor(world.get_map().to_opendrive())
            proof=corridor.locate(p['x'],p['y'],p['z'])
        exact.append(proof)
        if wp is None and proof is None:raise ValueError('Intended public route center is not Driving; no fallback projection')
        turn=case.get('turn_range_s');cmd=RoadOption.LANEFOLLOW
        # Fixed declared route direction only. Target positions/timing are unused.
        if wp is not None and wp.is_junction:
            delta=(points[-1]['yaw']-points[0]['yaw']+180)%360-180
            cmd=RoadOption.RIGHT if delta>20 else RoadOption.LEFT if delta < -20 else RoadOption.STRAIGHT
        route.append((carla.Transform(location,carla.Rotation(yaw=p['yaw'])),cmd))
    lat,lon=native._get_latlon_ref(world)
    gps=native.location_route_to_gps(route,lat,lon)
    records=[dict(x=t.location.x,y=t.location.y,z=t.location.z,yaw=t.rotation.yaw,command=int(c.value),path_error=0.,progress=min(i*.5,arc[-1]),driving=raw[i] or exact[i] is not None,raw_driving=raw[i],exact_same_direction_corridor=exact[i]) for i,(t,c) in enumerate(route)]
    return dict(gps_scope='native_interpolation_public_route',gps_route=[dict(lat=g['lat'],lon=g['lon'],z=g.get('z',0.),command=int(c.value)) for g,c in gps],accepted=True,invalid_indices=[],route=records,
        source_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),route_origin='PREDECLARED_INTENDED_PATH_AFTER_NATIVE_REJECTION',map_sha256=case['opendrive_sha256'],sparse_endpoints=[case['ego_route'][0],case['ego_route'][-1]],
        scope='Static public route adaptation shared by all methods and native criteria; not unmodified native route planning')
