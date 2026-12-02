"""Diagnostics only: retain raw query; no tolerances or automatic legality pass."""
import math
from scene_core import corners

def point(m,carla,p):
 loc=carla.Location(x=p['x'],y=p['y'],z=p['z'])
 raw=m.get_waypoint(loc,project_to_road=False,lane_type=carla.LaneType.Driving)
 wp=m.get_waypoint(loc,project_to_road=True,lane_type=carla.LaneType.Driving)
 projected=None
 if wp is not None:
  tf=wp.transform;yaw=math.radians(tf.rotation.yaw);dx=p['x']-tf.location.x;dy=p['y']-tf.location.y
  lateral=-dx*math.sin(yaw)+dy*math.cos(yaw)
  projected=dict(road_id=wp.road_id,lane_id=wp.lane_id,section_id=wp.section_id,s=wp.s,lane_width=wp.lane_width,lateral_m=lateral,half_width_margin_m=wp.lane_width/2-abs(lateral),longitudinal_offset_m=dx*math.cos(yaw)+dy*math.sin(yaw),height_difference_m=p['z']-tf.location.z,is_junction=wp.is_junction)
 return dict(point=p,raw_driving=raw is not None,projected=projected,interpretation='DIAGNOSTIC_ONLY_NO_LANE_UNION_OR_LEGAL_PASS')

def frame(m,carla,e):
 return [point(m,carla,dict(x=x,y=y,z=e['transform']['z'],index=i)) for i,(x,y) in enumerate([(e['x'],e['y'])]+corners(e))]
