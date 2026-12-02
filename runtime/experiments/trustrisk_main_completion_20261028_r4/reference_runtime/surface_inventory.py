"""Read-only map inventory across all five families; no legal PASS assignment."""
import hashlib
import json
import math


def inventory(world,carla,cases):
    m=world.get_map();groups={};errors=[]
    def query(p):
        loc=carla.Location(x=p['x'],y=p['y'],z=p['z'])
        wp=m.get_waypoint(loc,project_to_road=False,lane_type=carla.LaneType.Any)
        if wp is None:return dict(point=p,lane=None)
        return dict(point=p,lane=dict(road_id=wp.road_id,section_id=wp.section_id,lane_id=wp.lane_id,s=wp.s,
            lane_type=str(wp.lane_type),lane_width=wp.lane_width,is_junction=wp.is_junction,
            left_marking=str(wp.left_lane_marking.type),right_marking=str(wp.right_lane_marking.type)))
    used=[]
    for case in cases:
        identity=hashlib.sha256(json.dumps({k:case.get(k) for k in ['family','ego_path','target_path','occluder']},sort_keys=True).encode()).hexdigest()
        if identity in groups:groups[identity]['candidate_ids'].append(case['candidate_id']);continue
        used.extend(case['ego_path']);used.extend(case['target_path'])
        groups[identity]=dict(family=case['family'],candidate_ids=[case['candidate_id']],
            ego=[query(p) for p in case['ego_path']],target=[query(p) for p in case['target_path']],
            traffic_light_policy=case.get('traffic_light_policy','SCENE_DEFAULT_ALL_GREEN_ISOLATED'),
            legal_approval=False,target_body_surface_approval=False)
    # A geographically separated junction is only a survey lead, never a scenario.
    junctions={}
    for wp in m.generate_waypoints(5.):
        if not wp.is_junction:continue
        try:
            junction=wp.get_junction();loc=wp.transform.location
            junctions.setdefault(str(junction.id),[]).append(dict(x=loc.x,y=loc.y,z=loc.z,road_id=wp.road_id,lane_id=wp.lane_id))
        except Exception as exc:
            errors.append('junction_inventory:'+repr(exc));break
    holdouts=[]
    for jid,points in sorted(junctions.items()):
        gap=min(math.hypot(p['x']-q['x'],p['y']-q['y']) for p in points for q in used)
        if gap>=50.:
            holdouts.append(dict(junction_id=jid,minimum_distance_to_used_paths_m=gap,sampled_driving_points=points,
                status='GEOGRAPHIC_SURVEY_LEAD_ONLY',unseen_layout_certified=False,
                pending=['check earlier project use','turn/connectivity and target corridor design','physical calibration','priority and visibility']))
    lights=[]
    for actor in world.get_actors().filter('traffic.traffic_light'):
        tf=actor.get_transform();lights.append(dict(id=actor.id,x=tf.location.x,y=tf.location.y,z=tf.location.z,state=str(actor.get_state()),frozen=actor.is_frozen()))
    return dict(layouts=list(groups.values()),geographic_holdout_leads=holdouts,traffic_lights_snapshot=lights,errors=errors,
        no_actors_spawned=True,no_map_reload=True,formal_layouts_added=0,
        scope='Path-centre map lane inventory and unused-nearby-path junction survey. No full-body/curb validation, bicycle permission, priority or new-layout approval.')
