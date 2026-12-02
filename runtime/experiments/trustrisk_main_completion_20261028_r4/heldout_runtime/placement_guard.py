"""New-layout occluder screen on queried shoulder/sidewalk, not old coordinates."""
from scene_core import corners,local_xy
import math
_world=None

def configure(world):
 global _world
 _world=world

def check(occluder,target,origin):
 import carla
 footprint=[dict(x=x,y=y,z=occluder['transform']['z']) for x,y in corners(occluder)]
 samples=[]
 for p in footprint:
  w=_world.get_map().get_waypoint(carla.Location(**p),project_to_road=False,lane_type=carla.LaneType.Any)
  from map_support import shoulder
  certificate=shoulder(p)
  samples.append(dict(point=p,lane_type=None if w is None else str(w.lane_type),exact_shoulder_certificate=certificate,
   same_height=bool(w and abs(w.transform.location.z-p['z'])<=.5)))
 local=[local_xy(p,origin) for p in footprint]
 gap=local_xy(target,origin)[0]-math.hypot(target['ex'],target['ey'])-max(s for s,l in local)
 ok=all(q['lane_type'] in ['Shoulder','Sidewalk'] and q['same_height'] or q['exact_shoulder_certificate']['accepted'] for q in samples) and gap>=.1
 return dict(revision='NEW_LAYOUT_PINNED_SHOULDER_REVIEW_V2',samples=samples,
  conservative_target_path_gap_m=gap,placement_screen=ok,legal_parking_review='PENDING',
  scope='Queried footprint surface and initial target gap only; no continuous mesh/curb or legal permission proof')
