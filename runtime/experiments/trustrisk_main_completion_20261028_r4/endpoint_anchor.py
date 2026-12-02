"""Exact declared OpenDRIVE anchor; no nearest-lane search or relocation."""
import hashlib,math,xml.etree.ElementTree as ET
from pathlib import Path
from suite_io import write
from opendrive_surface import MAP_SHA
HERE=Path(__file__).resolve().parent

def describe(wp):
    if wp is None:return None
    tf=wp.transform
    return dict(road_id=wp.road_id,lane_id=wp.lane_id,s=wp.s,lane_type=str(wp.lane_type),
        x=tf.location.x,y=tf.location.y,z=tf.location.z,yaw=tf.rotation.yaw)

def exact_point(station=195.):
    text=(HERE/'Town05_geometry.xodr').read_text(encoding='utf8')
    if hashlib.sha256(text.encode('utf8')).hexdigest()!=MAP_SHA:raise ValueError('Endpoint certificate map changed')
    road=ET.fromstring(text).find("road[@id='34']")
    if road is None or road.get('junction')!='-1':raise ValueError('Reserved road identity changed')
    for i in [-1,-2,-3]:
        lane=road.find("./lanes/laneSection/right/lane[@id='%s']"%i)
        widths=lane.findall('width') if lane is not None else []
        if lane is None or lane.get('type')!='driving' or not widths or any(abs(float(w.get('a'))-3.5)>1e-12 or any(abs(float(w.get(k,'0')))>1e-12 for k in ['b','c','d']) for w in widths):raise ValueError('Reserved native lane width identity changed')
    g=next(g for g in road.findall('planView/geometry') if float(g.get('s'))<=station<=float(g.get('s'))+float(g.get('length')))
    u=station-float(g.get('s'));h=float(g.get('hdg'));x=float(g.get('x'));y=float(g.get('y'));shape=list(g)[0]
    if shape.tag=='line':x+=u*math.cos(h);y+=u*math.sin(h)
    elif shape.tag=='arc':
        k=float(shape.get('curvature'));x+=(math.sin(h+k*u)-math.sin(h))/k;y-=(math.cos(h+k*u)-math.cos(h))/k;h+=k*u
    else:raise ValueError('Unsupported exact reserved geometry')
    return dict(x=x+8.75*math.sin(h),y=-(y-8.75*math.cos(h)),z=0.,yaw=math.degrees(-h))

def locate(world,carla,case,out):
    p=case['ego_path'][-1];m=world.get_map();raw=m.get_waypoint(carla.Location(x=p['x'],y=p['y'],z=p['z']),project_to_road=False,lane_type=carla.LaneType.Driving)
    proof=dict(raw_query=describe(raw),original_endpoint=p,nearest_lane_search=False,actors_relocated=False,map_sha256=MAP_SHA)
    valid=raw is not None and math.hypot(raw.transform.location.x-p['x'],raw.transform.location.y-p['y'])<=.25
    layout=case.get('source_layout_details')
    if layout:
        expected=dict(road=34,ego_lane=-3,road_station=150.,selection_rank=1)
        if any(layout.get(k)!=v for k,v in expected.items()):raise ValueError('This endpoint repair is restricted to the previously selected reserved layout')
        expected_point=exact_point()
        if math.hypot(p['x']-expected_point['x'],p['y']-expected_point['y'])>1e-4 or abs(p['z']-expected_point['z'])>.01:raise ValueError('Original reserved endpoint no longer matches exact road34/lane-3/s195')
        valid=valid and raw.road_id==34 and raw.lane_id==-3 and abs(raw.s-195.)<.02
        if not valid:
            wp=m.get_waypoint_xodr(34,-3,195.)
            proof.update(basis='EXACT_DECLARED_ROAD34_LANE_MINUS3_S195',expected_point=expected_point,exact_query=describe(wp))
            write(Path(out)/'REFERENCE_ENDPOINT_ANCHOR.json',proof)
            if wp is None or wp.road_id!=34 or wp.lane_id!=-3 or str(wp.lane_type)!='Driving' or wp.is_junction or abs(wp.s-195.)>.02 or math.hypot(wp.transform.location.x-p['x'],wp.transform.location.y-p['y'])>.25 or abs(wp.transform.location.z-p['z'])>.25 or abs((wp.transform.rotation.yaw-p['yaw']+180)%360-180)>2.:
                raise ValueError('Exact OpenDRIVE endpoint anchor mismatch; see REFERENCE_ENDPOINT_ANCHOR.json')
            return wp
    if not valid:
        write(Path(out)/'REFERENCE_ENDPOINT_ANCHOR.json',proof)
        raise ValueError('Reference endpoint is not on original native lane')
    proof['basis']='RAW_SAME_DECLARED_LANE';write(Path(out)/'REFERENCE_ENDPOINT_ANCHOR.json',proof)
    return raw
