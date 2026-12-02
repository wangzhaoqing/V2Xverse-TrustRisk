"""Exact line/arc road coordinates for the frozen R3 same-direction corridor.

Fail closed outside roads 12/34, lanes -2/-3. No nearest-lane projection,
lane-width padding, shoulder allowance, or method/control changes.
"""
import hashlib
import math
import xml.etree.ElementTree as ET

MAP_SHA='7edc53b0be840e177598da7a4ed9571146d7b2595ce280d154c90f92e8a48851'
VERSION='R3_EXACT_OPENDRIVE_CORRIDOR_V1'


def constant(nodes, offset_name):
    values=[]
    for n in nodes:
        if any(abs(float(n.get(k,'0')))>1e-12 for k in ['b','c','d']):
            raise ValueError('Nonconstant polynomial is unsupported')
        values.append(float(n.get('a','0')))
    if not values or max(values)-min(values)>1e-12:
        raise ValueError('Missing or changing polynomial')
    return values[0]


class Corridor:
    def __init__(self, text):
        if hashlib.sha256(text.encode('utf8')).hexdigest()!=MAP_SHA:
            raise ValueError('Town05 OpenDRIVE identity mismatch')
        root=ET.fromstring(text);self.pieces=[];self.rules=[]
        for rid in ['12','34']:
            road=next(r for r in root.findall('road') if r.get('id')==rid)
            if road.get('junction')!='-1':raise ValueError('Unexpected junction road')
            elevation=constant(road.findall('./elevationProfile/elevation'),'s')
            if constant(road.findall('./lateralProfile/superelevation'),'s')!=0:
                raise ValueError('Banked corridor unsupported')
            if constant(road.findall('./lanes/laneOffset'),'s')!=0:
                raise ValueError('Offset corridor unsupported')
            sections=road.findall('./lanes/laneSection')
            if len(sections)!=1 or float(sections[0].get('s'))!=0:
                raise ValueError('Multiple lane sections unsupported')
            right={int(l.get('id')):l for l in sections[0].findall('./right/lane')}
            widths={i:constant(right[i].findall('width'),'sOffset') for i in [-1,-2,-3]}
            if any(right[i].get('type')!='driving' for i in [-1,-2,-3]):
                raise ValueError('Expected Driving corridor')
            # The shared -2/-3 boundary is the outer marking of lane -2.
            # Outer solid marking of lane -3 is retained as the corridor limit.
            markings=right[-2].findall('roadMark')
            if not markings or any(m.get('type')!='broken' or m.get('laneChange')!='both' for m in markings):
                raise ValueError('Bypass boundary no longer permits crossing')
            low=-sum(widths.values());high=-widths[-1]
            self.rules.append(dict(road_id=rid,lanes=[-2,-3],t_range=[low,high],crossed_boundary='lane -2 outer broken/both',outer_boundary='lane -3 outer solid'))
            for geometry in road.findall('./planView/geometry'):
                child=list(geometry)
                if len(child)!=1 or child[0].tag not in ('line','arc'):
                    raise ValueError('Unsupported OpenDRIVE geometry')
                self.pieces.append(dict(road_id=rid,x=float(geometry.get('x')),y=float(geometry.get('y')),
                    heading=float(geometry.get('hdg')),length=float(geometry.get('length')),
                    kind=child[0].tag,k=float(child[0].get('curvature','0')),low=low,high=high,z=elevation))

    def locate(self,x,y,z=0):
        # CARLA's Y axis has the opposite sign to the stored OpenDRIVE Y axis.
        y=-y;matches=[]
        for p in self.pieces:
            h=p['heading'];k=p['k']
            if p['kind']=='line':
                dx=x-p['x'];dy=y-p['y'];u=dx*math.cos(h)+dy*math.sin(h)
                t=-dx*math.sin(h)+dy*math.cos(h)
            else:
                cx=p['x']-math.sin(h)/k;cy=p['y']+math.cos(h)/k
                dx=x-cx;dy=y-cy
                angle=math.atan2(k*dx,-k*dy)
                delta=(angle-h+math.pi)%(2*math.pi)-math.pi
                u=delta/k;t=1/k-math.copysign(math.hypot(dx,dy),k)
            # 1e-8 handles floating arithmetic only; no centimetre tolerance.
            if -1e-8<=u<=p['length']+1e-8 and p['low']-1e-8<=t<=p['high']+1e-8 and abs(z-p['z'])<=.5:
                matches.append(dict(road_id=p['road_id'],u=u,t=t,
                    outer_margin_m=t-p['low'],inner_margin_m=p['high']-t))
        return max(matches,key=lambda m:min(m['outer_margin_m'],m['inner_margin_m'])) if matches else None


def body_points(e, step=.25):
    # Same composed upright OBB used by the existing sampled geometry protocol.
    nx=int(math.ceil(2*e['ex']/step));ny=int(math.ceil(2*e['ey']/step))
    c=math.cos(math.radians(e['yaw']));s=math.sin(math.radians(e['yaw']))
    for i in range(nx+1):
        u=-e['ex']+2*e['ex']*i/nx
        for j in range(ny+1):
            v=-e['ey']+2*e['ey']*j/ny
            yield e['x']+u*c-v*s,e['y']+u*s+v*c


def audit_rows(corridor, rows):
    misses=[];raw=[];samples=0;minimum=None
    for r in rows:
        e=r['ego'];z=e['transform']['z']
        for x,y in body_points(e):
            samples+=1;hit=corridor.locate(x,y,z)
            if hit is None:
                if len(misses)<20:misses.append(dict(frame=r['frame'],x=x,y=y,z=z))
            else:
                margin=min(hit['inner_margin_m'],hit['outer_margin_m'])
                minimum=margin if minimum is None else min(minimum,margin)
        for point in r.get('surface_detail') or []:
            if not point['raw_driving']:
                p=point['point'];hit=corridor.locate(p['x'],p['y'],p['z'])
                raw.append(dict(frame=r['frame'],point=p,raw_projection=point['projected'],exact_corridor=hit))
    return dict(version=VERSION,frames=len(rows),sample_points=samples,body_grid_step_m=.25,
        corridor_rules=corridor.rules,outside_examples=misses,minimum_outer_or_inner_margin_m=minimum,
        raw_negative_points=raw,all_raw_negative_points_inside=bool(raw) and all(r['exact_corridor'] for r in raw),
        sampled_body_inside=bool(rows) and not misses,
        raw_reports_rewritten=False,formal_qualified=False,
        scope='Recorded upright OBB grid in exact OpenDRIVE same-direction corridor; sampled geometry, not continuous collision or universal legal proof')
