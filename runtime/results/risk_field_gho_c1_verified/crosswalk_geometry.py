"""Extract a specific OpenDRIVE crosswalk outline; CARLA uses reflected Y."""
import math,xml.etree.ElementTree as ET

def extract(xml,road_id='627',object_id='2847'):
 r=ET.fromstring(xml);road=next(q for q in r.findall('road') if q.get('id')==road_id);obj=next(q for q in road.findall('./objects/object') if q.get('id')==object_id)
 assert obj.get('type')=='crosswalk'
 s=float(obj.get('s'));g=[q for q in road.findall('./planView/geometry') if float(q.get('s'))<=s][-1]
 ds=s-float(g.get('s'));h=float(g.get('hdg'));x=float(g.get('x'));y=float(g.get('y'))
 if g.find('line') is not None:x+=ds*math.cos(h);y+=ds*math.sin(h)
 elif g.find('arc') is not None:
  k=float(g.find('arc').get('curvature'));x+=(math.sin(h+k*ds)-math.sin(h))/k;y-=(math.cos(h+k*ds)-math.cos(h))/k;h+=k*ds
 else:raise ValueError('Unsupported reference geometry')
 offset=float(obj.get('t'));x-=math.sin(h)*offset;y+=math.cos(h)*offset
 angle=h+float(obj.get('hdg'));e=[q for q in road.findall('./elevationProfile/elevation') if float(q.get('s'))<=s][-1];v=s-float(e.get('s'));z=sum(float(e.get(k))*v**i for i,k in enumerate(['a','b','c','d']))+float(obj.get('zOffset','0'))
 def point(u,v,zoff=0):return dict(x=x+u*math.cos(angle)-v*math.sin(angle),y=-(y+u*math.sin(angle)+v*math.cos(angle)),z=z+zoff)
 polygon=[point(float(q.get('u')),float(q.get('v')),float(q.get('z','0'))) for q in obj.findall('./outline/cornerLocal')]
 path=[point(7.3-14.6*i/30.,0) for i in range(31)]
 for a,b in zip(path,path[1:]):a['yaw']=math.degrees(math.atan2(b['y']-a['y'],b['x']-a['x']))
 path[-1]['yaw']=path[-2]['yaw']
 return dict(road_id=road_id,object_id=object_id,name=obj.get('name'),polygon=polygon,target_path=path,scope='Mapped crosswalk centre path; body clearance and bicycle permission pending')

def inside(p,polygon):
 value=False
 for a,b in zip(polygon,polygon[1:]+polygon[:1]):
  if (a['y']>p['y'])!=(b['y']>p['y']) and p['x']<(b['x']-a['x'])*(p['y']-a['y'])/(b['y']-a['y'])+a['x']:value=not value
 return value
