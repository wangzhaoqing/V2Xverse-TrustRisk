"""Read-only driving-surface samples. Not continuous swept-body proof."""
import json
from scene_core import corners

def record(scene,e,frame,progress,error):
 import carla
 if not hasattr(scene,'_occupancy_map'):scene._occupancy_map=scene.world.get_map()
 m=scene._occupancy_map;points=[(e['x'],e['y'])]+corners(e);samples=[]
 for x,y in points:
  wp=m.get_waypoint(carla.Location(x=x,y=y,z=e['transform']['z']),project_to_road=False,lane_type=carla.LaneType.Driving)
  sample=dict(x=x,y=y,driving=wp is not None and abs(wp.transform.location.z-e['transform']['z'])<.5)
  if wp is not None:sample.update(road=wp.road_id,lane=wp.lane_id,junction=wp.is_junction,road_z=wp.transform.location.z)
  samples.append(sample)
 row=dict(frame=frame,ego_s=progress,path_error_m=error,center=samples[0],corners=samples[1:],all_sampled_points_driving=all(q['driving'] for q in samples))
 with (scene.folder/(scene.prefix+'_road_occupancy.jsonl')).open('a') as f:f.write(json.dumps(row)+'\n')

def summary(rows,mechanism,events):
 outside=[r['frame'] for r in rows if not r['all_sampled_points_driving']]
 static=[e for e in events if e.get('other_type','').startswith('static.')]
 moving=mechanism.get('target_first_moving') is not None
 both=mechanism.get('ego_conflict_crossing') is not None and mechanism.get('target_conflict_crossing') is not None
 status='STATIC_CONTACT' if static else ('ROAD_TRACKING_REVIEW' if outside else ('ROAD_AND_CROSSING_EVIDENCE_COLLECTED' if rows and moving and both and mechanism.get('post_turn_gate_reached') else 'INCOMPLETE_JOINT_EVENT'))
 return dict(status=status,records=len(rows),outside_driving_sample_frames=outside,static_contacts=static,post_turn_gate_reached=mechanism.get('post_turn_gate_reached',False),cyclist_moved=moving,both_crossings_recorded=both,full_joint_review_required=True,automatic_pass=False,note='Both road tracking and cyclist interaction must be reviewed. Driving centre/corners are sampled union-of-lanes checks, not continuous containment or priority approval.')
