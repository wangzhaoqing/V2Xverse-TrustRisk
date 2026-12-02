import math
from motion import lengths,sample

def dense(path,step=.5):
 arc=lengths(path)
 return [sample(path,arc,min(i*step,arc[-1])) for i in range(int(arc[-1]/step)+1)]+[sample(path,arc,arc[-1])]

def crossing_case(source,kind):
 ep=dense(source['ego_path']);tp=dense(source['target_path'])
 d,i,j=min((math.hypot(e['x']-t['x'],e['y']-t['y']),i,j) for i,e in enumerate(ep) for j,t in enumerate(tp))
 if d>1.5 or i*.5<20 or j>=len(tp)-4:raise ValueError('Crossing geometry cannot support initial occupancy')
 return dict(kind=kind,ego_path=ep,target_path=tp[j:],conflict_s=lengths(ep)[i],ego_blueprint=source['ego_blueprint'],target_blueprint=source['target_blueprint'],target_speed_mps=1.4 if kind=='R1' else 2.,map_sha256=source['opendrive_sha256'],source_case_id=source['case_id'],initial_target='already occupying conflict; NOT original moving encounter')

def pose(w):
 t=w.transform
 return dict(x=t.location.x,y=t.location.y,z=t.location.z,yaw=t.rotation.yaw)

def angle(a,b):return abs((a-b+180)%360-180)

def discover_bypass(m,carla):
 # Deterministic search; no map load, actor creation or traffic change here.
 rejected={};scanned=0
 for start in sorted(m.generate_waypoints(10.),key=lambda w:(w.road_id,w.lane_id,w.s)):
  if start.is_junction or start.lane_width<3.:continue
  for side in ('Left','Right'):
   scanned+=1
   try:
    base=[];adj=[];w=start;observations=[]
    for k in range(91):
     a=w.get_left_lane() if side=='Left' else w.get_right_lane()
     if w.is_junction or a is None or a.is_junction or a.lane_type!=carla.LaneType.Driving or a.lane_width<3.:raise ValueError('not_two_driving_lanes')
     if angle(w.transform.rotation.yaw,a.transform.rotation.yaw)>10 or angle(start.transform.rotation.yaw,w.transform.rotation.yaw)>5:raise ValueError('direction_or_curve')
     if 15<=k<=30 and not (int(w.lane_change)&int(getattr(carla.LaneChange,side))):raise ValueError('outbound_marking_forbids')
     back='Right' if side=='Left' else 'Left'
     if 55<=k<=70 and not (int(a.lane_change)&int(getattr(carla.LaneChange,back))):raise ValueError('return_marking_forbids')
     base.append(pose(w));adj.append(pose(a));observations.append(dict(s=k,road=w.road_id,lane=w.lane_id,adjacent_lane=a.lane_id,lane_change=str(w.lane_change),adjacent_lane_change=str(a.lane_change)))
     if k<90:
      nxt=w.next(1.)
      if len(nxt)!=1:raise ValueError('ambiguous_continuation')
      w=nxt[0]
    route=[]
    for k,(b,a) in enumerate(zip(base,adj)):
     u=max(0.,min(1.,(k-15)/15.)) if k<=55 else max(0.,min(1.,(70-k)/15.))
     f=10*u**3-15*u**4+6*u**5
     route.append({axis:b[axis]*(1-f)+a[axis]*f for axis in ['x','y','z']})
    for a,b in zip(route,route[1:]):a['yaw']=math.degrees(math.atan2(b['y']-a['y'],b['x']-a['x']))
    route[-1]['yaw']=route[-2]['yaw']
    return dict(kind='R3',ego_path=dense(route),hold_path=dense(base),target_path=[base[40],base[41]],blocker_pose=adj[40],conflict_s=40.,ego_blueprint='vehicle.lincoln.mkz2017',target_blueprint='vehicle.audi.a2',target_speed_mps=0.,map_marking_evidence=observations,legal_status='MAP_MARKING_CANDIDATE_NOT_FULL_LEGAL_APPROVAL'),dict(scanned=scanned,rejected=rejected)
   except ValueError as e:rejected[str(e)]=rejected.get(str(e),0)+1
 raise ValueError('No map-supported bypass candidate: '+str(dict(scanned=scanned,rejected=rejected)))
