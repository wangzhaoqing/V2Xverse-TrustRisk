"""Pinned-map certificates for identified raw query gaps; no boundary expansion."""
import hashlib,xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from opendrive_surface import Corridor,MAP_SHA,constant
from crosswalk_geometry import extract,inside


@lru_cache(maxsize=1)
def geometry():
    text=(Path(__file__).parent/'Town05_geometry.xodr').read_text(encoding='utf8')
    if hashlib.sha256(text.encode()).hexdigest()!=MAP_SHA:raise ValueError('Surface certificate map changed')
    root=ET.fromstring(text);shoulder=Corridor(text)
    for rid in ['12','34']:
        road=root.find("road[@id='%s']"%rid);right={int(q.get('id')):q for q in road.findall('./lanes/laneSection/right/lane')}
        lane=right[-4]
        if lane.get('type')!='shoulder' or abs(constant(lane.findall('width'),'sOffset')-3.5)>1e-12:raise ValueError('Declared shoulder identity changed')
        for p in shoulder.pieces:
            if p['road_id']==rid:p['low']=-14.;p['high']=-10.5
    return shoulder,extract(text)


def shoulder(point):
    hit=geometry()[0].locate(point['x'],point['y'],point['z'])
    return dict(accepted=bool(hit),basis='EXACT_ROAD12_34_LANE_MINUS4_SHOULDER' if hit else None,
        exact=hit,map_sha256=MAP_SHA,boundary_padding_m=0.)


def crossing(point):
    mapped=geometry()[1]
    ok=inside(point,mapped['polygon']) and abs(point['z']-mapped['polygon'][0]['z'])<=.15
    return dict(accepted=bool(ok),basis='EXACT_ROAD627_OBJECT2847_CROSSWALK' if ok else None,
        map_sha256=MAP_SHA,boundary_padding_m=0.,scope='Mapped crosswalk footprint support, not universal cycling priority/permission or collision-mesh proof')


def target(case,body):
    if case['family']!='RTV':return dict(accepted=body['all_samples_driving'],certificates=[])
    certificates=[];accepted=bool(body['ground_samples'])
    for point in body['ground_samples']:
        lane=point.get('lane') or {}
        raw=bool(point.get('driving_union') or lane.get('type') in ['Shoulder','Sidewalk'] and abs(point['z']-lane['road_z'])<=.5)
        if not raw:
            proof=crossing(point);certificates.append(dict(point=dict(point),proof=proof));accepted=accepted and proof['accepted']
    return dict(accepted=accepted,certificates=certificates,raw_observations_modified=False)
